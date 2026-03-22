#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lopt.models import AdamNetLikeUpdateNet


DEFAULT_ROOT = Path("/mnt/rohit_data2/neurite-OASIS")
DEFAULT_FIREANTS_REPO = Path("/data/vedant/FireANTs-latest")


def _import_fireants(fireants_repo: Path):
    if str(fireants_repo) not in sys.path:
        sys.path.insert(0, str(fireants_repo))
    from fireants.io.image import BatchedImages, Image
    from fireants.registration.greedy import GreedyRegistration

    return BatchedImages, Image, GreedyRegistration


def dice_score(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 2.0 * (p * q).mean() / (p.mean() + q.mean())


class GradientScaleNet(nn.Module):
    def __init__(self, initial_scale: float = -0.05) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x[:, 4:6]


def build_model(model_type: str, hidden_channels: int, initial_scale: float) -> nn.Module:
    if model_type == "gradient_scale":
        return GradientScaleNet(initial_scale=initial_scale)
    if model_type == "adam_net":
        return AdamNetLikeUpdateNet(
            hidden_channels=hidden_channels,
            out_channels=2,
            spatial_dims=2,
        )
    raise ValueError(f"Unsupported model type '{model_type}'")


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
        was_training = model.training
        model.eval()
        with torch.no_grad():
            gradient_channels = gradient.permute(0, 3, 1, 2)
            prediction = model(
                gradient_channels.to(model_device),
                fixed.to(model_device),
                moved.to(model_device),
            )
        if was_training:
            model.train()
        update = prediction.permute(0, 2, 3, 1).to(transform.device)
        return _scaling_and_squaring(update, squaring_steps)

    return rule


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    BatchedImages, Image, GreedyRegistration = _import_fireants(Path(args.fireants_repo))

    root = Path(args.root)
    fixed_path = root / args.fixed_id / "slice_norm_2d.nii.gz"
    moving_path = root / args.moving_id / "slice_norm_2d.nii.gz"
    fixed_seg_path = root / args.fixed_id / "slice_seg4_2d.nii.gz"
    moving_seg_path = root / args.moving_id / "slice_seg4_2d.nii.gz"

    fixed_image = BatchedImages(Image.load_file(str(fixed_path), device=args.device))
    moving_image = BatchedImages(Image.load_file(str(moving_path), device=args.device))

    registration_kwargs: dict[str, Any] = dict(
        scales=args.scales,
        iterations=args.iterations,
        fixed_images=fixed_image,
        moving_images=moving_image,
        deformation_type="compositive",
        optimizer="adam",
        optimizer_lr=args.optimizer_lr,
        cc_kernel_size=args.cc_kernel_size,
        smooth_grad_sigma=args.smooth_grad_sigma,
        smooth_warp_sigma=args.smooth_warp_sigma,
        progress_bar=args.show_progress,
    )

    model = None
    if args.mode == "learned":
        model = build_model(args.model_type, args.hidden_channels, args.initial_scale).to(args.device)
        if args.checkpoint is not None:
            checkpoint = torch.load(args.checkpoint, map_location=args.device)
            state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
            model.load_state_dict(state_dict)
        registration_kwargs["learned_update_rule"] = make_fireants_learned_rule(model, squaring_steps=args.squaring_steps)

    registration = GreedyRegistration(**registration_kwargs)
    registration.optimize()

    warp = registration.get_warped_coordinates(fixed_image, moving_image)
    moved = registration.evaluate(fixed_image, moving_image)
    fixed_arr = fixed_image()
    mse = float(torch.mean((fixed_arr - moved) ** 2).item())
    ncc_per_voxel = float((-registration.loss_fn(fixed_arr, moved)).item() / fixed_arr.numel())

    fixed_seg = Image.load_file(str(fixed_seg_path), device=args.device)
    moving_seg = Image.load_file(str(moving_seg_path), device=args.device)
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

    summary: dict[str, Any] = {
        "fixed_id": args.fixed_id,
        "moving_id": args.moving_id,
        "device": args.device,
        "fireants_repo": str(args.fireants_repo),
        "mode": args.mode,
        "deformation_type": "compositive",
        "optimizer": "adam" if args.mode == "adam" else "learned_rule",
        "optimizer_lr": args.optimizer_lr,
        "scales": args.scales,
        "iterations": args.iterations,
        "cc_kernel_size": args.cc_kernel_size,
        "smooth_grad_sigma": args.smooth_grad_sigma,
        "smooth_warp_sigma": args.smooth_warp_sigma,
        "mse": mse,
        "ncc_per_voxel": ncc_per_voxel,
        "dice_mean": float(np.mean(dice_per_label)),
        "dice_per_label": dice_per_label,
    }
    if model is not None:
        summary["model_type"] = args.model_type
        summary["hidden_channels"] = args.hidden_channels if args.model_type == "adam_net" else None
        summary["initial_scale"] = args.initial_scale
        summary["checkpoint"] = args.checkpoint
        if hasattr(model, "scale"):
            summary["learned_scale"] = float(model.scale.item())
        summary["squaring_steps"] = args.squaring_steps
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FireANTs 2D OASIS with Adam or an lopt learned update rule.")
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--fireants-repo", type=str, default=str(DEFAULT_FIREANTS_REPO))
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default="OASIS_OAS1_0002_MR1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mode", choices=["adam", "learned"], default="adam")
    parser.add_argument("--model-type", choices=["gradient_scale", "adam_net"], default="adam_net")
    parser.add_argument("--hidden-channels", type=int, default=4)
    parser.add_argument("--initial-scale", type=float, default=-0.05)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--squaring-steps", type=int, default=16)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[20, 20, 10])
    parser.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for FireANTs execution, but torch.cuda.is_available() is False. "
            "Use --device cpu if you intentionally want a CPU run."
        )
    summary = run_experiment(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output is not None:
        Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
