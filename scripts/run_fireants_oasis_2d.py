#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from fireants.io.image import BatchedImages, Image
from fireants.registration.greedy import GreedyRegistration


DEFAULT_ROOT = Path("/mnt/rohit_data2/neurite-OASIS")


def dice_score(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 2.0 * (p * q).mean() / (p.mean() + q.mean())


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.root)
    fixed_path = root / args.fixed_id / "slice_norm_2d.nii.gz"
    moving_path = root / args.moving_id / "slice_norm_2d.nii.gz"
    fixed_seg_path = root / args.fixed_id / "slice_seg4_2d.nii.gz"
    moving_seg_path = root / args.moving_id / "slice_seg4_2d.nii.gz"

    fixed_image = BatchedImages(Image.load_file(str(fixed_path), device=args.device))
    moving_image = BatchedImages(Image.load_file(str(moving_path), device=args.device))

    registration = GreedyRegistration(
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
    )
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

    return {
        "fixed_id": args.fixed_id,
        "moving_id": args.moving_id,
        "device": args.device,
        "deformation_type": "compositive",
        "optimizer": "adam",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a FireANTs baseline on 2D OASIS slices.")
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default="OASIS_OAS1_0002_MR1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[20, 20, 10])
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for the FireANTs baseline, but torch.cuda.is_available() is False. "
            "Use --device cpu if you intentionally want a CPU baseline."
        )
    summary = run_experiment(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output is not None:
        Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
