#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fireants.io.image import BatchedImages, Image
from fireants.registration.greedy import GreedyRegistration
from lopt.experiments.fireants_nes import _scaling_and_squaring, dice_score


DEFAULT_ROOT = Path("/mnt/rohit_data2/neurite-OASIS")


def list_cases(root: Path) -> list[str]:
    cases: list[str] = []
    for case_dir in sorted(root.glob("OASIS_*")):
        if not case_dir.is_dir():
            continue
        if (case_dir / "slice_norm_2d.nii.gz").exists() and (case_dir / "slice_seg4_2d.nii.gz").exists():
            cases.append(case_dir.name)
    return cases


def evaluate_registration(
    *,
    root: Path,
    fixed_id: str,
    moving_id: str,
    device: str,
    scales: list[int],
    iterations: list[int],
    optimizer_lr: float,
    cc_kernel_size: int,
    smooth_grad_sigma: float,
    smooth_warp_sigma: float,
    learned_update_rule=None,
) -> dict[str, float]:
    fixed_image = BatchedImages(Image.load_file(str(root / fixed_id / "slice_norm_2d.nii.gz"), device=device))
    moving_image = BatchedImages(Image.load_file(str(root / moving_id / "slice_norm_2d.nii.gz"), device=device))
    fixed_seg = Image.load_file(str(root / fixed_id / "slice_seg4_2d.nii.gz"), device=device)
    moving_seg = Image.load_file(str(root / moving_id / "slice_seg4_2d.nii.gz"), device=device)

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
        progress_bar=False,
        learned_update_rule=learned_update_rule,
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
        "dice_mean": float(np.mean(dice_per_label)),
        "mse": mse,
        "ncc_per_voxel": ncc_per_voxel,
    }


def make_neg_grad_rule(squaring_steps: int):
    def rule(*, fixed, moved, transform, gradient, scale, iteration):
        del fixed, moved, scale, iteration
        update = -gradient
        if squaring_steps > 1:
            update = _scaling_and_squaring(update, squaring_steps)
        return update.to(transform.device)

    return rule


def build_pair_list(args: argparse.Namespace, cases: list[str]) -> list[tuple[str, str]]:
    if args.pair_mode == "fixed_to_all":
        if args.fixed_id not in cases:
            raise ValueError(f"Fixed case {args.fixed_id} not found under {args.root}")
        return [(args.fixed_id, moving_id) for moving_id in cases if moving_id != args.fixed_id]
    if args.pair_mode == "adjacent":
        return list(zip(cases[:-1], cases[1:]))
    if args.pair_mode == "explicit":
        if args.fixed_id is None or args.moving_id is None:
            raise ValueError("--fixed-id and --moving-id are required for pair_mode=explicit")
        return [(args.fixed_id, args.moving_id)]
    raise ValueError(f"Unsupported pair_mode {args.pair_mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FireANTs Adam and fixed -grad baselines across OASIS 2D cases.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--pair-mode", choices=["fixed_to_all", "adjacent", "explicit"], default="fixed_to_all")
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default=None)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[200, 100, 50])
    parser.add_argument("--squaring-steps", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.scales) != len(args.iterations):
        raise ValueError("--scales and --iterations must have the same length")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for FireANTs baseline evaluation, but torch.cuda.is_available() is False. "
            "Use --device cpu if you intentionally want a CPU run."
        )

    cases = list_cases(args.root)
    pairs = build_pair_list(args, cases)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "results.jsonl"
    csv_path = args.output_dir / "results.csv"

    rows: list[dict[str, Any]] = []
    for fixed_id, moving_id in pairs:
        started = time.time()
        pair_result: dict[str, Any] = {
            "fixed_id": fixed_id,
            "moving_id": moving_id,
            "elapsed_seconds": round(time.time() - started, 4),
        }
        adam_metrics = evaluate_registration(
            root=args.root,
            fixed_id=fixed_id,
            moving_id=moving_id,
            device=args.device,
            scales=args.scales,
            iterations=args.iterations,
            optimizer_lr=args.optimizer_lr,
            cc_kernel_size=args.cc_kernel_size,
            smooth_grad_sigma=args.smooth_grad_sigma,
            smooth_warp_sigma=args.smooth_warp_sigma,
            learned_update_rule=None,
        )
        pair_result.update({f"adam_{k}": v for k, v in adam_metrics.items()})
        for squaring_steps in args.squaring_steps:
            metrics = evaluate_registration(
                root=args.root,
                fixed_id=fixed_id,
                moving_id=moving_id,
                device=args.device,
                scales=args.scales,
                iterations=args.iterations,
                optimizer_lr=args.optimizer_lr,
                cc_kernel_size=args.cc_kernel_size,
                smooth_grad_sigma=args.smooth_grad_sigma,
                smooth_warp_sigma=args.smooth_warp_sigma,
                learned_update_rule=make_neg_grad_rule(squaring_steps),
            )
            pair_result.update({f"neggrad_s{squaring_steps}_{k}": v for k, v in metrics.items()})
        pair_result["elapsed_seconds"] = round(time.time() - started, 4)
        rows.append(pair_result)
        print(json.dumps(pair_result, sort_keys=True))

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    headers = [
        "fixed_id",
        "moving_id",
        "adam_dice_mean",
        "adam_mse",
        "adam_ncc_per_voxel",
    ]
    for squaring_steps in args.squaring_steps:
        headers.extend(
            [
                f"neggrad_s{squaring_steps}_dice_mean",
                f"neggrad_s{squaring_steps}_mse",
                f"neggrad_s{squaring_steps}_ncc_per_voxel",
            ]
        )
    headers.append("elapsed_seconds")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in headers})

    summary = {
        "num_pairs": len(rows),
        "output_dir": str(args.output_dir),
        "pair_mode": args.pair_mode,
        "fixed_id": args.fixed_id if args.pair_mode == "fixed_to_all" else None,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
