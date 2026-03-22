from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import vector_to_parameters

from lopt.models import AdamNetLikeUpdateNet
from lopt.trainers import train_nes_with_vector_eval


DEFAULT_ROOT = Path("/mnt/rohit_data2/neurite-OASIS")
DEFAULT_FIREANTS_REPO = Path("/data/vedant/FireANTs-latest")


def _import_fireants(fireants_repo: Path):
    repo_str = str(fireants_repo)
    if repo_str in sys.path:
        sys.path.remove(repo_str)
    sys.path.insert(0, repo_str)
    # If an installed `fireants` package was imported earlier in this process,
    # drop it so the repo checkout takes precedence.
    stale_modules = [name for name in sys.modules if name == "fireants" or name.startswith("fireants.")]
    for name in stale_modules:
        del sys.modules[name]
    from fireants.io.image import BatchedImages, Image
    from fireants.registration.greedy import GreedyRegistration
    import inspect

    sig = inspect.signature(GreedyRegistration.__init__)
    if "learned_update_rule" not in sig.parameters:
        raise RuntimeError(
            f"FireANTs checkout at {fireants_repo} does not support `learned_update_rule`. "
            "Use a checkout which threads `learned_update_rule` through GreedyRegistration and CompositiveWarp."
        )

    return BatchedImages, Image, GreedyRegistration


def dice_score(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 2.0 * (p * q).mean() / (p.mean() + q.mean())


class GradientScaleNet(nn.Module):
    def __init__(self, initial_scale: float = -0.05) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x[:, 4:6]


def build_model(
    model_type: str,
    hidden_channels: int,
    initial_scale: float,
) -> nn.Module:
    if model_type == "gradient_scale":
        return GradientScaleNet(initial_scale=initial_scale)
    if model_type == "adam_net":
        return AdamNetLikeUpdateNet(
            hidden_channels=hidden_channels,
            out_channels=2,
            spatial_dims=2,
        )
    raise ValueError(f"Unsupported model type '{model_type}'")


def _trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _scaling_and_squaring(update: torch.Tensor, steps: int) -> torch.Tensor:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if steps == 1:
        return update
    from fireants.interpolator import fireants_interpolator

    composed = update
    for _ in range(steps - 1):
        composed = composed + fireants_interpolator.warp_composer(composed, v=composed, align_corners=True)
    return composed


def make_fireants_learned_rule(model: nn.Module, *, squaring_steps: int):
    def rule(
        *,
        fixed: torch.Tensor,
        moved: torch.Tensor,
        transform: torch.Tensor,
        gradient: torch.Tensor,
        scale: int,
        iteration: int,
    ) -> torch.Tensor:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = gradient.device
        gradient_channels = gradient.permute(0, 3, 1, 2)
        update = model(
            gradient_channels.to(model_device),
            fixed.to(model_device),
            moved.to(model_device),
        )
        update = update.permute(0, 2, 3, 1).to(transform.device)
        return _scaling_and_squaring(update, squaring_steps)

    return rule


def _load_oasis_assets(
    *,
    root: Path,
    fixed_id: str,
    moving_id: str,
    device: str,
    fireants_repo: Path,
):
    BatchedImages, Image, GreedyRegistration = _import_fireants(fireants_repo)
    fixed_path = root / fixed_id / "slice_norm_2d.nii.gz"
    moving_path = root / moving_id / "slice_norm_2d.nii.gz"
    fixed_seg_path = root / fixed_id / "slice_seg4_2d.nii.gz"
    moving_seg_path = root / moving_id / "slice_seg4_2d.nii.gz"

    fixed_image = BatchedImages(Image.load_file(str(fixed_path), device=device))
    moving_image = BatchedImages(Image.load_file(str(moving_path), device=device))
    fixed_seg = Image.load_file(str(fixed_seg_path), device=device)
    moving_seg = Image.load_file(str(moving_seg_path), device=device)
    return GreedyRegistration, fixed_image, moving_image, fixed_seg, moving_seg


@dataclass
class FireantsVectorEvaluator:
    root: Path
    fireants_repo: Path
    fixed_id: str
    moving_id: str
    model_type: str
    hidden_channels: int
    initial_scale: float
    device: str
    scales: tuple[int, ...]
    iterations: tuple[int, ...]
    optimizer_lr: float
    cc_kernel_size: int
    smooth_grad_sigma: float
    smooth_warp_sigma: float
    squaring_steps: int
    _state: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __call__(self, vector: torch.Tensor, epoch: int | None = None) -> torch.Tensor:
        del epoch
        eval_device = "cuda" if torch.cuda.is_available() and str(self.device).startswith("cuda") else str(self.device)
        if "model" not in self._state:
            model = build_model(
                self.model_type,
                self.hidden_channels,
                self.initial_scale,
            ).to(eval_device)
            params = _trainable_parameters(model)
            GreedyRegistration, fixed_image, moving_image, fixed_seg, moving_seg = _load_oasis_assets(
                root=self.root,
                fixed_id=self.fixed_id,
                moving_id=self.moving_id,
                device=eval_device,
                fireants_repo=self.fireants_repo,
            )
            self._state["model"] = model
            self._state["params"] = params
            self._state["GreedyRegistration"] = GreedyRegistration
            self._state["fixed_image"] = fixed_image
            self._state["moving_image"] = moving_image
            self._state["fixed_seg"] = fixed_seg
            self._state["moving_seg"] = moving_seg
        model = self._state["model"]
        vector_to_parameters(torch.as_tensor(vector, device=next(model.parameters()).device), self._state["params"])
        metrics = _evaluate_fireants_model(
            model,
            GreedyRegistration=self._state["GreedyRegistration"],
            fixed_image=self._state["fixed_image"],
            moving_image=self._state["moving_image"],
            fixed_seg=self._state["fixed_seg"],
            moving_seg=self._state["moving_seg"],
            scales=list(self.scales),
            iterations=list(self.iterations),
            optimizer_lr=self.optimizer_lr,
            cc_kernel_size=self.cc_kernel_size,
            smooth_grad_sigma=self.smooth_grad_sigma,
            smooth_warp_sigma=self.smooth_warp_sigma,
            show_progress=False,
            squaring_steps=self.squaring_steps,
        )
        return torch.tensor(metrics["ncc_per_voxel"], dtype=torch.float32, device="cpu")

    def reset_cache(self) -> None:
        self._state.clear()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_state"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._state = {}


def _make_fireants_vector_evaluator(
    *,
    root: Path,
    fireants_repo: Path,
    fixed_id: str,
    moving_id: str,
    model_type: str,
    hidden_channels: int,
    initial_scale: float,
    device: str,
    scales: tuple[int, ...],
    iterations: tuple[int, ...],
    optimizer_lr: float,
    cc_kernel_size: int,
    smooth_grad_sigma: float,
    smooth_warp_sigma: float,
    squaring_steps: int,
):
    return FireantsVectorEvaluator(
        root=root,
        fireants_repo=fireants_repo,
        fixed_id=fixed_id,
        moving_id=moving_id,
        model_type=model_type,
        hidden_channels=hidden_channels,
        initial_scale=initial_scale,
        device=device,
        scales=scales,
        iterations=iterations,
        optimizer_lr=optimizer_lr,
        cc_kernel_size=cc_kernel_size,
        smooth_grad_sigma=smooth_grad_sigma,
        smooth_warp_sigma=smooth_warp_sigma,
        squaring_steps=squaring_steps,
    )


def _evaluate_fireants_model(
    model: nn.Module,
    *,
    GreedyRegistration,
    fixed_image,
    moving_image,
    fixed_seg,
    moving_seg,
    scales: list[int],
    iterations: list[int],
    optimizer_lr: float,
    cc_kernel_size: int,
    smooth_grad_sigma: float,
    smooth_warp_sigma: float,
    show_progress: bool,
    squaring_steps: int,
) -> dict[str, float | list[float]]:
    registration = GreedyRegistration(
        scales=scales,
        iterations=iterations,
        fixed_images=fixed_image,
        moving_images=moving_image,
        deformation_type="compositive",
        optimizer="adam",
        optimizer_lr=optimizer_lr,
        cc_kernel_size=cc_kernel_size,
        smooth_grad_sigma=smooth_grad_sigma,
        smooth_warp_sigma=smooth_warp_sigma,
        progress_bar=show_progress,
        learned_update_rule=make_fireants_learned_rule(model, squaring_steps=squaring_steps),
    )
    registration.optimize()

    warp = registration.get_warped_coordinates(fixed_image, moving_image)
    moved = registration.evaluate(fixed_image, moving_image)
    fixed_arr = fixed_image()
    mse = float(torch.mean((fixed_arr - moved) ** 2).item())
    ncc_per_voxel = float((-registration.loss_fn(fixed_arr, moved)).item() / fixed_arr.numel())

    fixed_data = fixed_seg.array
    moving_data = moving_seg.array
    common_labels = sorted(set(torch.unique(fixed_data).tolist()).union(set(torch.unique(moving_data).tolist())))
    dice_per_label: list[float] = []
    for label in common_labels:
        if label == 0:
            continue
        moving_label = (moving_data == label).float()
        fixed_label = (fixed_data == label).float()
        moved_label = (F.grid_sample(moving_label, warp, mode="bilinear", align_corners=True) >= 0.5).float()
        dice_per_label.append(float(dice_score(moved_label, fixed_label).item()))

    return {
        "mse": mse,
        "ncc_per_voxel": ncc_per_voxel,
        "dice_mean": float(np.mean(dice_per_label)),
        "dice_per_label": dice_per_label,
    }


def run_fireants_nes_experiment(
    *,
    root: str | Path = DEFAULT_ROOT,
    fireants_repo: str | Path = DEFAULT_FIREANTS_REPO,
    fixed_id: str,
    moving_id: str,
    model_type: str = "adam_net",
    hidden_channels: int = 4,
    initial_scale: float = -0.05,
    epochs: int = 10,
    population_size: int = 8,
    sigma: float = 0.001,
    learning_rate: float = 0.1,
    device: str = "cuda",
    num_actors: int | None = None,
    num_gpus_per_actor: float | int | None = None,
    preserve_incumbent: bool = True,
    record_trajectory: bool = False,
    show_progress: bool = False,
    scales: tuple[int, ...] = (4, 2, 1),
    iterations: tuple[int, ...] = (20, 20, 10),
    optimizer_lr: float = 0.5,
    cc_kernel_size: int = 7,
    smooth_grad_sigma: float = 1.0,
    smooth_warp_sigma: float = 0.5,
    squaring_steps: int = 16,
) -> dict[str, Any]:
    root = Path(root)
    fireants_repo = Path(fireants_repo)
    GreedyRegistration, fixed_image, moving_image, fixed_seg, moving_seg = _load_oasis_assets(
        root=root,
        fixed_id=fixed_id,
        moving_id=moving_id,
        device=device,
        fireants_repo=fireants_repo,
    )
    model = build_model(
        model_type,
        hidden_channels,
        initial_scale,
    ).to(device)

    identity_fixed = fixed_image()
    identity_moving = moving_image()
    identity_mse = float(torch.mean((identity_fixed - identity_moving) ** 2).item())

    pre_metrics = _evaluate_fireants_model(
        model,
        GreedyRegistration=GreedyRegistration,
        fixed_image=fixed_image,
        moving_image=moving_image,
        fixed_seg=fixed_seg,
        moving_seg=moving_seg,
        scales=list(scales),
        iterations=list(iterations),
        optimizer_lr=optimizer_lr,
        cc_kernel_size=cc_kernel_size,
        smooth_grad_sigma=smooth_grad_sigma,
        smooth_warp_sigma=smooth_warp_sigma,
        show_progress=False,
        squaring_steps=squaring_steps,
    )

    evaluate_vector = _make_fireants_vector_evaluator(
        root=root,
        fireants_repo=fireants_repo,
        fixed_id=fixed_id,
        moving_id=moving_id,
        model_type=model_type,
        hidden_channels=hidden_channels,
        initial_scale=initial_scale,
        device=device,
        scales=scales,
        iterations=iterations,
        optimizer_lr=optimizer_lr,
        cc_kernel_size=cc_kernel_size,
        smooth_grad_sigma=smooth_grad_sigma,
        smooth_warp_sigma=smooth_warp_sigma,
        squaring_steps=squaring_steps,
    )

    history = train_nes_with_vector_eval(
        model,
        evaluate_vector=evaluate_vector,
        epochs=epochs,
        population_size=population_size,
        sigma=sigma,
        learning_rate=learning_rate,
        num_actors=num_actors,
        num_gpus_per_actor=num_gpus_per_actor,
        preserve_incumbent=preserve_incumbent,
        record_trajectory=record_trajectory,
        show_progress=show_progress,
        use_cuda_eval=str(device).startswith("cuda"),
    )

    post_metrics = _evaluate_fireants_model(
        model,
        GreedyRegistration=GreedyRegistration,
        fixed_image=fixed_image,
        moving_image=moving_image,
        fixed_seg=fixed_seg,
        moving_seg=moving_seg,
        scales=list(scales),
        iterations=list(iterations),
        optimizer_lr=optimizer_lr,
        cc_kernel_size=cc_kernel_size,
        smooth_grad_sigma=smooth_grad_sigma,
        smooth_warp_sigma=smooth_warp_sigma,
        show_progress=show_progress,
        squaring_steps=squaring_steps,
    )

    summary: dict[str, Any] = {
        "fixed_id": fixed_id,
        "moving_id": moving_id,
        "fireants_repo": str(fireants_repo),
        "device": device,
        "model_type": model_type,
        "hidden_channels": hidden_channels if model_type == "adam_net" else None,
        "initial_scale": initial_scale,
        "epochs": epochs,
        "population_size": population_size,
        "sigma": sigma,
        "learning_rate": learning_rate,
        "num_actors": num_actors,
        "num_gpus_per_actor": num_gpus_per_actor,
        "preserve_incumbent": preserve_incumbent,
        "optimizer_lr": optimizer_lr,
        "cc_kernel_size": cc_kernel_size,
        "smooth_grad_sigma": smooth_grad_sigma,
        "smooth_warp_sigma": smooth_warp_sigma,
        "squaring_steps": squaring_steps,
        "scales": list(scales),
        "iterations": list(iterations),
        "identity_mse": identity_mse,
        "pre_mse": pre_metrics["mse"],
        "post_mse": post_metrics["mse"],
        "pre_ncc_per_voxel": pre_metrics["ncc_per_voxel"],
        "post_ncc_per_voxel": post_metrics["ncc_per_voxel"],
        "pre_dice": pre_metrics["dice_mean"],
        "post_dice": post_metrics["dice_mean"],
        "reward_means": [round(record.reward_mean, 8) for record in history],
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if model_type == "gradient_scale":
        summary["learned_scale"] = float(model.scale.item())
    if record_trajectory:
        epoch_trace = []
        for record in history:
            if record.selected_vector is None:
                continue
            epoch_model = build_model(
                model_type,
                hidden_channels,
                initial_scale,
            ).to(device)
            vector_to_parameters(record.selected_vector.to(device), _trainable_parameters(epoch_model))
            metrics = _evaluate_fireants_model(
                epoch_model,
                GreedyRegistration=GreedyRegistration,
                fixed_image=fixed_image,
                moving_image=moving_image,
                fixed_seg=fixed_seg,
                moving_seg=moving_seg,
                scales=list(scales),
                iterations=list(iterations),
                optimizer_lr=optimizer_lr,
                cc_kernel_size=cc_kernel_size,
                smooth_grad_sigma=smooth_grad_sigma,
                smooth_warp_sigma=smooth_warp_sigma,
                show_progress=False,
                squaring_steps=squaring_steps,
            )
            entry = {
                "epoch": record.epoch,
                "reward_mean": record.reward_mean,
                "reward_std": record.reward_std,
                "best_reward": record.best_reward,
                "selected_reward": record.selected_reward,
                "mse": metrics["mse"],
                "ncc_per_voxel": metrics["ncc_per_voxel"],
                "dice": metrics["dice_mean"],
            }
            if hasattr(epoch_model, "scale"):
                entry["scale"] = float(epoch_model.scale.item())
            epoch_trace.append(entry)
        summary["epoch_trace"] = epoch_trace

    return summary
