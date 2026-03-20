from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import torch
from torch import nn
from torch.nn.utils import vector_to_parameters

from lopt.losses import ssd_loss
from lopt.models import ResidualUpdateNet, ScaleOnlyResidualNet, UpdateNet
from lopt.registration import run_powered_learned_registration
from lopt.trainers import train_nes
from lopt.transforms import warp_tensor


DEFAULT_ROOT = Path("/mnt/rohit_data2/neurite-OASIS")


def load_oasis_slice(root: Path, case_id: str, filename: str) -> torch.Tensor:
    array = nib.load(str(root / case_id / filename)).get_fdata().astype("float32")
    return torch.from_numpy(array)[None, None]


def compute_dice_coefficient_onehot(mask_gt: torch.Tensor, mask_pred: torch.Tensor, labelmax: int) -> list[float]:
    mask_gt_f = mask_gt.flatten(2)
    mask_pred_f = mask_pred.flatten(2)
    intersection = 2 * (mask_gt_f * mask_pred_f).sum(2)
    union = (mask_gt_f + mask_pred_f).sum(2)
    return (intersection / union).mean(0).tolist()


def mean_foreground_dice(fixed_seg: torch.Tensor, moved_seg: torch.Tensor, labelmax: int = 4) -> float:
    onehot_fixed = torch.stack([(fixed_seg == label).float().squeeze(1) for label in range(1, labelmax + 1)], dim=1)
    onehot_moved = torch.stack([(moved_seg == label).float().squeeze(1) for label in range(1, labelmax + 1)], dim=1)
    return float(sum(compute_dice_coefficient_onehot(onehot_fixed, onehot_moved, labelmax)) / labelmax)


class GradientScaleNet(nn.Module):
    def __init__(self, initial_scale: float = 0.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x[:, 4:6]


def build_model(model_type: str, hidden_channels: int, initial_scale: float) -> nn.Module:
    if model_type == "gradient_scale":
        return GradientScaleNet(initial_scale)
    if model_type == "conv":
        return UpdateNet(in_channels=8, hidden_channels=hidden_channels, out_channels=2, spatial_dims=2)
    if model_type == "gradient_residual_conv":
        return ResidualUpdateNet(
            in_channels=8,
            hidden_channels=hidden_channels,
            out_channels=2,
            spatial_dims=2,
            initial_scale=initial_scale,
        )
    if model_type == "gradient_residual_scale_only":
        return ScaleOnlyResidualNet(initial_scale=initial_scale)
    raise ValueError(f"Unsupported model type '{model_type}'")


def _trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _evaluate_model_on_pair(
    model: nn.Module,
    *,
    fixed: torch.Tensor,
    moving: torch.Tensor,
    fixed_seg: torch.Tensor,
    moving_seg: torch.Tensor,
    loss: str,
    outer_iterations: int,
    update_power: int,
    update_composition: str,
) -> dict[str, float]:
    result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(outer_iterations,),
        update_power=update_power,
        update_composition=update_composition,
        loss_fn=loss,
    )
    moved_loss = float(ssd_loss(fixed, result.moved).item())
    moved_seg = warp_tensor(moving_seg, result.displacement, mode="nearest").round()
    moved_dice = mean_foreground_dice(fixed_seg, moved_seg)
    return {"loss": moved_loss, "dice": moved_dice}


def run_nes_oasis_experiment(
    *,
    root: str | Path = DEFAULT_ROOT,
    fixed_id: str,
    moving_id: str,
    model_type: str = "gradient_scale",
    hidden_channels: int = 16,
    initial_scale: float = -0.05,
    loss: str = "mse",
    epochs: int = 6,
    population_size: int = 8,
    sigma: float = 0.05,
    learning_rate: float = 0.1,
    outer_iterations: int = 2,
    update_power: int = 16,
    update_composition: str = "recursive",
    num_actors: int | None = None,
    num_gpus_per_actor: float | None = None,
    preserve_incumbent: bool = True,
    record_trajectory: bool = False,
) -> dict[str, Any]:
    root = Path(root)
    fixed = load_oasis_slice(root, fixed_id, "slice_norm_2d.nii.gz")
    moving = load_oasis_slice(root, moving_id, "slice_norm_2d.nii.gz")
    fixed_seg = load_oasis_slice(root, fixed_id, "slice_seg4_2d.nii.gz")
    moving_seg = load_oasis_slice(root, moving_id, "slice_seg4_2d.nii.gz")

    model = build_model(model_type, hidden_channels, initial_scale)

    identity_loss = float(ssd_loss(fixed, moving).item())
    identity_dice = mean_foreground_dice(fixed_seg, moving_seg)

    pre_metrics = _evaluate_model_on_pair(
        model,
        fixed=fixed,
        moving=moving,
        fixed_seg=fixed_seg,
        moving_seg=moving_seg,
        loss=loss,
        outer_iterations=outer_iterations,
        update_power=update_power,
        update_composition=update_composition,
    )
    pre_loss = pre_metrics["loss"]
    pre_dice = pre_metrics["dice"]

    history = train_nes(
        model,
        fixed,
        moving,
        epochs=epochs,
        population_size=population_size,
        sigma=sigma,
        learning_rate=learning_rate,
        scales=(1,),
        iterations_per_scale=(outer_iterations,),
        update_power=update_power,
        update_composition=update_composition,
        loss_fn=loss,
        num_actors=num_actors,
        num_gpus_per_actor=num_gpus_per_actor,
        preserve_incumbent=preserve_incumbent,
        record_trajectory=record_trajectory,
    )

    post_metrics = _evaluate_model_on_pair(
        model,
        fixed=fixed,
        moving=moving,
        fixed_seg=fixed_seg,
        moving_seg=moving_seg,
        loss=loss,
        outer_iterations=outer_iterations,
        update_power=update_power,
        update_composition=update_composition,
    )
    post_loss = post_metrics["loss"]
    post_dice = post_metrics["dice"]

    summary: dict[str, Any] = {
        "fixed_id": fixed_id,
        "moving_id": moving_id,
        "model_type": model_type,
        "loss": loss,
        "hidden_channels": hidden_channels if model_type in {"conv", "gradient_residual_conv"} else None,
        "initial_scale": initial_scale,
        "epochs": epochs,
        "population_size": population_size,
        "sigma": sigma,
        "learning_rate": learning_rate,
        "outer_iterations": outer_iterations,
        "update_power": update_power,
        "update_composition": update_composition,
        "num_actors": num_actors,
        "num_gpus_per_actor": num_gpus_per_actor,
        "preserve_incumbent": preserve_incumbent,
        "identity_loss": identity_loss,
        "pre_loss": pre_loss,
        "post_loss": post_loss,
        "identity_dice": identity_dice,
        "pre_dice": pre_dice,
        "post_dice": post_dice,
        "reward_means": [round(record.reward_mean, 6) for record in history],
    }
    if model_type == "gradient_scale":
        summary["learned_scale"] = float(model.scale.item())
    if model_type in {"gradient_residual_conv", "gradient_residual_scale_only"}:
        summary["learned_base_scale"] = float(model.base_scale.item())
    if record_trajectory:
        epoch_trace = []
        for record in history:
            if record.selected_vector is None:
                continue
            epoch_model = build_model(model_type, hidden_channels, initial_scale)
            vector_to_parameters(record.selected_vector, _trainable_parameters(epoch_model))
            metrics = _evaluate_model_on_pair(
                epoch_model,
                fixed=fixed,
                moving=moving,
                fixed_seg=fixed_seg,
                moving_seg=moving_seg,
                loss=loss,
                outer_iterations=outer_iterations,
                update_power=update_power,
                update_composition=update_composition,
            )
            epoch_entry = {
                "epoch": record.epoch,
                "reward_mean": record.reward_mean,
                "reward_std": record.reward_std,
                "best_reward": record.best_reward,
                "selected_reward": record.selected_reward,
                "loss": metrics["loss"],
                "dice": metrics["dice"],
            }
            if hasattr(epoch_model, "base_scale"):
                epoch_entry["base_scale"] = float(epoch_model.base_scale.item())
            if hasattr(epoch_model, "scale"):
                epoch_entry["scale"] = float(epoch_model.scale.item())
            epoch_trace.append(epoch_entry)
        summary["epoch_trace"] = epoch_trace
    return summary
