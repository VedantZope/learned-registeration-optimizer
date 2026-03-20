#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import torch
from torch import nn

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


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.root)
    fixed = load_oasis_slice(root, args.fixed_id, "slice_norm_2d.nii.gz")
    moving = load_oasis_slice(root, args.moving_id, "slice_norm_2d.nii.gz")
    fixed_seg = load_oasis_slice(root, args.fixed_id, "slice_seg4_2d.nii.gz")
    moving_seg = load_oasis_slice(root, args.moving_id, "slice_seg4_2d.nii.gz")

    model = build_model(args.model_type, args.hidden_channels, args.initial_scale)

    identity_loss = float(ssd_loss(fixed, moving).item())
    identity_dice = mean_foreground_dice(fixed_seg, moving_seg)

    pre = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(args.outer_iterations,),
        update_power=args.update_power,
        update_composition=args.update_composition,
        loss_fn=args.loss,
    )
    pre_loss = float(ssd_loss(fixed, pre.moved).item())
    pre_seg = warp_tensor(moving_seg, pre.displacement, mode="nearest").round()
    pre_dice = mean_foreground_dice(fixed_seg, pre_seg)

    history = train_nes(
        model,
        fixed,
        moving,
        epochs=args.epochs,
        population_size=args.population_size,
        sigma=args.sigma,
        learning_rate=args.learning_rate,
        scales=(1,),
        iterations_per_scale=(args.outer_iterations,),
        update_power=args.update_power,
        update_composition=args.update_composition,
        loss_fn=args.loss,
        num_actors=args.num_actors,
        num_gpus_per_actor=args.num_gpus_per_actor,
    )

    post = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(args.outer_iterations,),
        update_power=args.update_power,
        update_composition=args.update_composition,
        loss_fn=args.loss,
    )
    post_loss = float(ssd_loss(fixed, post.moved).item())
    post_seg = warp_tensor(moving_seg, post.displacement, mode="nearest").round()
    post_dice = mean_foreground_dice(fixed_seg, post_seg)

    summary: dict[str, Any] = {
        "fixed_id": args.fixed_id,
        "moving_id": args.moving_id,
        "model_type": args.model_type,
        "loss": args.loss,
        "hidden_channels": args.hidden_channels if args.model_type in {"conv", "gradient_residual_conv"} else None,
        "initial_scale": args.initial_scale,
        "outer_iterations": args.outer_iterations,
        "update_power": args.update_power,
        "update_composition": args.update_composition,
        "num_actors": args.num_actors,
        "num_gpus_per_actor": args.num_gpus_per_actor,
        "identity_loss": identity_loss,
        "pre_loss": pre_loss,
        "post_loss": post_loss,
        "identity_dice": identity_dice,
        "pre_dice": pre_dice,
        "post_dice": post_dice,
        "reward_means": [round(record.reward_mean, 6) for record in history],
    }
    if args.model_type == "gradient_scale":
        summary["learned_scale"] = float(model.scale.item())
    if args.model_type in {"gradient_residual_conv", "gradient_residual_scale_only"}:
        summary["learned_base_scale"] = float(model.base_scale.item())
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run canonical NES training on 2D OASIS slices.")
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default="OASIS_OAS1_0002_MR1")
    parser.add_argument(
        "--model-type",
        choices=["gradient_scale", "conv", "gradient_residual_conv", "gradient_residual_scale_only"],
        default="gradient_scale",
    )
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--initial-scale", type=float, default=-0.05)
    parser.add_argument("--loss", choices=["ssd", "mse", "ncc"], default="mse")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--outer-iterations", type=int, default=2)
    parser.add_argument("--update-power", type=int, default=16)
    parser.add_argument("--update-composition", choices=["power", "recursive"], default="recursive")
    parser.add_argument("--num-actors", type=int, default=None)
    parser.add_argument("--num-gpus-per-actor", type=float, default=None)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_experiment(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output is not None:
        Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
