from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Protocol, Sequence

import torch
import torch.nn.functional as F

from lopt.data import TrajectorySample, save_trajectory
from lopt.losses import get_loss_fn, ssd_loss
from lopt.registration.state import RegistrationState
from lopt.transforms import compose_displacements, warp_tensor


@dataclass
class IterationRecord:
    scale: int
    iteration: int
    loss: float
    gradient_norm: float
    update_norm: float


@dataclass
class RegistrationResult:
    displacement: torch.Tensor
    moved: torch.Tensor
    records: List[IterationRecord]
    trajectory: List[TrajectorySample]


class UpdateRule(Protocol):
    def __call__(
        self,
        *,
        fixed: torch.Tensor,
        moved: torch.Tensor,
        transform: torch.Tensor,
        gradient: torch.Tensor,
        scale: int,
        iteration: int,
    ) -> torch.Tensor: ...


def compose_update_power(update: torch.Tensor, power: int) -> torch.Tensor:
    """Compose the same local update field with itself multiple times."""

    if power < 1:
        raise ValueError("power must be at least 1")
    composed = update
    for _ in range(power - 1):
        composed = compose_displacements(composed, update)
    return composed


def compose_update_recursive(update: torch.Tensor, steps: int) -> torch.Tensor:
    """Recursively self-compose a local update as in the adam-net prototype.

    This mirrors the current lab direction where a learned local update is
    amplified by recursive composition before it is composed into the running
    warp. For `steps == 1`, this returns the original update. For larger values
    it repeatedly squares the current near-identity update.
    """

    if steps < 1:
        raise ValueError("steps must be at least 1")
    if steps == 1:
        return update
    previous = compose_update_recursive(update, steps - 1)
    return compose_displacements(previous, previous)


def build_learned_update_inputs(
    *,
    fixed: torch.Tensor,
    moved: torch.Tensor,
    transform: torch.Tensor,
    gradient: torch.Tensor,
    scale: int,
    iteration: int,
) -> torch.Tensor:
    spatial_shape = transform.shape[1:-1]
    scale_channel = torch.full(
        (fixed.shape[0], 1, *spatial_shape),
        float(scale),
        device=fixed.device,
        dtype=fixed.dtype,
    )
    iteration_channel = torch.full(
        (fixed.shape[0], 1, *spatial_shape),
        float(iteration),
        device=fixed.device,
        dtype=fixed.dtype,
    )
    return torch.cat(
        [
            fixed,
            moved,
            transform.permute(0, 3, 1, 2),
            gradient.permute(0, 3, 1, 2),
            scale_channel,
            iteration_channel,
        ],
        dim=1,
    )


def _downsample_image(image: torch.Tensor, scale: int) -> torch.Tensor:
    if scale == 1:
        return image
    size = tuple(max(2, dim // scale) for dim in image.shape[2:])
    return F.interpolate(image, size=size, mode="bilinear", align_corners=True)


def _resize_displacement(displacement: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    if tuple(displacement.shape[1:-1]) == tuple(size):
        return displacement
    dims = displacement.shape[-1]
    if dims == 2:
        field = displacement.permute(0, 3, 1, 2)
        resized = F.interpolate(field, size=size, mode="bilinear", align_corners=True)
        return resized.permute(0, 2, 3, 1)
    if dims == 3:
        field = displacement.permute(0, 4, 1, 2, 3)
        resized = F.interpolate(field, size=size, mode="trilinear", align_corners=True)
        return resized.permute(0, 2, 3, 4, 1)
    raise ValueError(f"Unsupported displacement dimensionality {dims}")


def gradient_descent_update(gradient: torch.Tensor, step_size: float) -> torch.Tensor:
    """Handcrafted direct local update used as the initial teacher."""

    return -step_size * gradient


def make_handcrafted_update_rule(step_size: float) -> UpdateRule:
    def rule(
        *,
        fixed: torch.Tensor,
        moved: torch.Tensor,
        transform: torch.Tensor,
        gradient: torch.Tensor,
        scale: int,
        iteration: int,
    ) -> torch.Tensor:
        del fixed, moved, transform, scale, iteration
        return gradient_descent_update(gradient, step_size)

    return rule


def make_learned_update_rule(model: torch.nn.Module) -> UpdateRule:
    def rule(
        *,
        fixed: torch.Tensor,
        moved: torch.Tensor,
        transform: torch.Tensor,
        gradient: torch.Tensor,
        scale: int,
        iteration: int,
        ) -> torch.Tensor:
        model_inputs = build_learned_update_inputs(
            fixed=fixed,
            moved=moved,
            transform=transform,
            gradient=gradient,
            scale=scale,
            iteration=iteration,
        )
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = model_inputs.device
        model_was_training = model.training
        model.eval()
        with torch.no_grad():
            prediction = model(model_inputs.to(model_device))
        if model_was_training:
            model.train()
        return prediction.permute(0, 2, 3, 1).to(transform.device)

    return rule


def run_powered_learned_registration(
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    model: torch.nn.Module,
    scales: Sequence[int] = (1,),
    iterations_per_scale: Sequence[int] = (6,),
    update_power: int = 16,
    update_composition: str = "recursive",
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = ssd_loss,
) -> RegistrationResult:
    """Canonical learned registration path using powered compositive updates.

    This is the main N-track deployment rule:
    `phi_{t+1} = phi_t o (Id + g_t)^K`
    where the network predicts `g_t` from the current registration state.
    """

    return run_classical_registration(
        fixed,
        moving,
        scales=scales,
        iterations_per_scale=iterations_per_scale,
        update_rule=make_learned_update_rule(model),
        update_power=update_power,
        update_composition=update_composition,
        loss_fn=loss_fn,
    )


def run_classical_registration(
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    scales: Sequence[int] = (1,),
    iterations_per_scale: Sequence[int] = (25,),
    step_size: float = 0.5,
    integrator_steps: int = 4,
    update_power: int = 1,
    update_composition: str = "power",
    loss_fn: str | Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = ssd_loss,
    update_rule: Optional[UpdateRule] = None,
    log_trajectory: bool = False,
    trajectory_path: Optional[str | Path] = None,
) -> RegistrationResult:
    """Run a minimal compositive registration loop from identity."""

    if fixed.shape != moving.shape:
        raise ValueError(f"Expected matching shapes, got {tuple(fixed.shape)} and {tuple(moving.shape)}")
    if len(scales) != len(iterations_per_scale):
        raise ValueError("Expected one iteration count per scale")
    del integrator_steps
    if update_composition not in {"power", "recursive"}:
        raise ValueError("update_composition must be one of {'power', 'recursive'}")
    if isinstance(loss_fn, str):
        loss_fn = get_loss_fn(loss_fn)

    spatial_shape = fixed.shape[2:]
    displacement = torch.zeros(
        fixed.shape[0], *spatial_shape, len(spatial_shape), device=fixed.device, dtype=fixed.dtype
    )
    records: List[IterationRecord] = []
    trajectory: List[TrajectorySample] = []
    if update_rule is None:
        update_rule = make_handcrafted_update_rule(step_size)

    for scale, num_iterations in zip(scales, iterations_per_scale):
        fixed_scale = _downsample_image(fixed, scale)
        moving_scale = _downsample_image(moving, scale)
        displacement = _resize_displacement(displacement, fixed_scale.shape[2:])

        for iteration in range(num_iterations):
            displacement = displacement.detach().requires_grad_(True)
            moved = warp_tensor(moving_scale, displacement)
            loss = loss_fn(fixed_scale, moved)
            gradient = torch.autograd.grad(loss, displacement)[0]
            update = update_rule(
                fixed=fixed_scale.detach(),
                moved=moved.detach(),
                transform=displacement.detach(),
                gradient=gradient.detach(),
                scale=scale,
                iteration=iteration,
            )
            if log_trajectory:
                trajectory.append(
                    TrajectorySample(
                        scale=scale,
                        iteration=iteration,
                        fixed=fixed_scale.detach().cpu(),
                        moved=moved.detach().cpu(),
                        transform=displacement.detach().cpu(),
                        gradient=gradient.detach().cpu(),
                        update=update.detach().cpu(),
                        loss=float(loss.detach().item()),
                    )
                )
            if update_composition == "power":
                powered_update = compose_update_power(update.detach(), update_power)
            else:
                powered_update = compose_update_recursive(update.detach(), update_power)
            displacement = compose_displacements(displacement.detach(), powered_update)

            records.append(
                IterationRecord(
                    scale=scale,
                    iteration=iteration,
                    loss=float(loss.detach().item()),
                    gradient_norm=float(torch.linalg.vector_norm(gradient.detach()).item()),
                    update_norm=float(torch.linalg.vector_norm(powered_update.detach()).item()),
                )
            )

    displacement = _resize_displacement(displacement, spatial_shape)
    moved = warp_tensor(moving, displacement)
    if trajectory_path is not None:
        save_trajectory(trajectory, trajectory_path)
    return RegistrationResult(displacement=displacement, moved=moved, records=records, trajectory=trajectory)


def run_unrolled_learned_registration(
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    model: torch.nn.Module,
    scales: Sequence[int] = (1,),
    iterations_per_scale: Sequence[int] = (6,),
    integrator_steps: int = 3,
    update_power: int = 1,
    update_composition: str = "power",
    loss_fn: str | Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = ssd_loss,
) -> tuple[torch.Tensor, RegistrationResult]:
    """Run a differentiable learned-update compositive rollout for fine-tuning."""

    if fixed.shape != moving.shape:
        raise ValueError(f"Expected matching shapes, got {tuple(fixed.shape)} and {tuple(moving.shape)}")
    if len(scales) != len(iterations_per_scale):
        raise ValueError("Expected one iteration count per scale")
    del integrator_steps
    if update_composition not in {"power", "recursive"}:
        raise ValueError("update_composition must be one of {'power', 'recursive'}")
    if isinstance(loss_fn, str):
        loss_fn = get_loss_fn(loss_fn)

    spatial_shape = fixed.shape[2:]
    displacement = torch.zeros(
        fixed.shape[0], *spatial_shape, len(spatial_shape), device=fixed.device, dtype=fixed.dtype
    )
    records: List[IterationRecord] = []

    for scale, num_iterations in zip(scales, iterations_per_scale):
        fixed_scale = _downsample_image(fixed, scale)
        moving_scale = _downsample_image(moving, scale)
        displacement = _resize_displacement(displacement, fixed_scale.shape[2:])

        for iteration in range(num_iterations):
            displacement = displacement.requires_grad_(True)
            moved = warp_tensor(moving_scale, displacement)
            step_loss = loss_fn(fixed_scale, moved)
            gradient = torch.autograd.grad(
                step_loss,
                displacement,
                create_graph=False,
                retain_graph=True,
            )[0].detach()
            model_inputs = build_learned_update_inputs(
                fixed=fixed_scale,
                moved=moved,
                transform=displacement,
                gradient=gradient,
                scale=scale,
                iteration=iteration,
            )
            update = model(model_inputs).permute(0, 2, 3, 1)
            if update_composition == "power":
                powered_update = compose_update_power(update, update_power)
            else:
                powered_update = compose_update_recursive(update, update_power)
            displacement = compose_displacements(displacement, powered_update)

            records.append(
                IterationRecord(
                    scale=scale,
                    iteration=iteration,
                    loss=float(step_loss.detach().item()),
                    gradient_norm=float(torch.linalg.vector_norm(gradient.detach()).item()),
                    update_norm=float(torch.linalg.vector_norm(powered_update.detach()).item()),
                )
            )

    displacement = _resize_displacement(displacement, spatial_shape)
    moved = warp_tensor(moving, displacement)
    final_loss = loss_fn(fixed, moved)
    result = RegistrationResult(displacement=displacement, moved=moved, records=records, trajectory=[])
    return final_loss, result


def learned_update_step(state: RegistrationState) -> RegistrationState:
    """Boundary where the handcrafted update rule will be replaced later."""

    return state
