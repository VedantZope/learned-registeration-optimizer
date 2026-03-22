#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-lopt")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lopt.experiments.fireants_nes import DEFAULT_FIREANTS_REPO, DEFAULT_ROOT, _import_fireants, dice_score, run_fireants_nes_experiment
from scripts.eval_fireants_oasis_2d_baselines import build_pair_list, list_cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare FireANTs Adam on one schedule against learned -grad s4 + residual on another schedule."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fireants-repo", type=Path, default=DEFAULT_FIREANTS_REPO)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--pair-mode", choices=["fixed_to_all", "adjacent", "explicit"], default="fixed_to_all")
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--hidden-channels", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--population-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--adam-iterations", type=int, nargs="+", default=[200, 100, 50])
    parser.add_argument("--residual-iterations", type=int, nargs="+", default=[50, 25, 15])
    parser.add_argument("--squaring-steps", type=int, default=4)
    parser.add_argument("--num-actors", type=int, default=None)
    parser.add_argument("--num-gpus-per-actor", type=float, default=None)
    parser.add_argument("--preserve-incumbent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def evaluate_adam_registration(
    *,
    root: Path,
    fireants_repo: Path,
    fixed_id: str,
    moving_id: str,
    device: str,
    scales: list[int],
    iterations: list[int],
    optimizer_lr: float,
    cc_kernel_size: int,
    smooth_grad_sigma: float,
    smooth_warp_sigma: float,
) -> dict[str, float]:
    BatchedImages, Image, GreedyRegistration = _import_fireants(fireants_repo)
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


def plot_results(rows: list[dict[str, Any]], output_dir: Path) -> None:
    adam_dice = np.array([row["adam_dice"] for row in rows], dtype=float)
    learned_pre_dice = np.array([row["learned_pre_dice"] for row in rows], dtype=float)
    learned_post_dice = np.array([row["learned_post_dice"] for row in rows], dtype=float)
    adam_mse = np.array([row["adam_mse"] for row in rows], dtype=float)
    learned_pre_mse = np.array([row["learned_pre_mse"] for row in rows], dtype=float)
    learned_post_mse = np.array([row["learned_post_mse"] for row in rows], dtype=float)
    adam_time = np.array([row["adam_elapsed_seconds"] for row in rows], dtype=float)
    learned_time = np.array([row["learned_elapsed_seconds"] for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    x = np.arange(3)
    axes[0].bar(x, [adam_dice.mean(), learned_pre_dice.mean(), learned_post_dice.mean()], color=["#111827", "#2563eb", "#059669"])
    axes[0].set_xticks(x, ["adam", "-grad s4 pre", "learned post"])
    axes[0].set_ylabel("Mean Dice")
    axes[0].set_title("Mean Dice")

    axes[1].bar(x, [adam_mse.mean(), learned_pre_mse.mean(), learned_post_mse.mean()], color=["#7c3aed", "#a855f7", "#16a34a"])
    axes[1].set_xticks(x, ["adam", "-grad s4 pre", "learned post"])
    axes[1].set_ylabel("Mean MSE")
    axes[1].set_title("Mean MSE")

    axes[2].bar([0, 1], [adam_time.mean(), learned_time.mean()], color=["#0f766e", "#b45309"])
    axes[2].set_xticks([0, 1], ["adam", "learned"])
    axes[2].set_ylabel("Mean pair runtime (s)")
    axes[2].set_title("Mean Runtime")

    fig.tight_layout()
    fig.savefig(output_dir / "aggregate.png", dpi=180)
    plt.close(fig)


def write_summary(rows: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace) -> None:
    def mean(key: str) -> float:
        return float(np.mean([row[key] for row in rows]))

    adam_better_dice = sum(row["adam_dice"] >= row["learned_post_dice"] for row in rows)
    learned_better_dice = sum(row["learned_post_dice"] > row["adam_dice"] for row in rows)
    adam_better_mse = sum(row["adam_mse"] <= row["learned_post_mse"] for row in rows)
    learned_better_mse = sum(row["learned_post_mse"] < row["adam_mse"] for row in rows)

    lines = [
        "# Adam vs Learned Residual Schedule Ablation",
        "",
        f"- pairs: `{len(rows)}`",
        f"- scales: `{args.scales}`",
        f"- Adam iterations: `{args.adam_iterations}`",
        f"- learned iterations: `{args.residual_iterations}`",
        f"- learned updater: `-grad s{args.squaring_steps} + residual`",
        "",
        f"- mean Adam Dice: `{mean('adam_dice'):.6f}`",
        f"- mean learned pre Dice: `{mean('learned_pre_dice'):.6f}`",
        f"- mean learned post Dice: `{mean('learned_post_dice'):.6f}`",
        f"- mean Adam MSE: `{mean('adam_mse'):.6f}`",
        f"- mean learned pre MSE: `{mean('learned_pre_mse'):.6f}`",
        f"- mean learned post MSE: `{mean('learned_post_mse'):.6f}`",
        "",
        f"- mean Adam time per pair: `{mean('adam_elapsed_seconds'):.3f}s`",
        f"- mean learned time per pair: `{mean('learned_elapsed_seconds'):.3f}s`",
        f"- total Adam time: `{sum(row['adam_elapsed_seconds'] for row in rows):.3f}s`",
        f"- total learned time: `{sum(row['learned_elapsed_seconds'] for row in rows):.3f}s`",
        "",
        f"- Dice wins: Adam `{adam_better_dice}`, learned `{learned_better_dice}`",
        f"- MSE wins: Adam `{adam_better_mse}`, learned `{learned_better_mse}`",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if len(args.scales) != len(args.adam_iterations):
        raise ValueError("--scales and --adam-iterations must have the same length")
    if len(args.scales) != len(args.residual_iterations):
        raise ValueError("--scales and --residual-iterations must have the same length")

    cases = list_cases(args.root)
    pairs = build_pair_list(args, cases)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for fixed_id, moving_id in pairs:
        adam_started = time.time()
        adam = evaluate_adam_registration(
            root=args.root,
            fireants_repo=args.fireants_repo,
            fixed_id=fixed_id,
            moving_id=moving_id,
            device=args.device,
            scales=args.scales,
            iterations=args.adam_iterations,
            optimizer_lr=args.optimizer_lr,
            cc_kernel_size=args.cc_kernel_size,
            smooth_grad_sigma=args.smooth_grad_sigma,
            smooth_warp_sigma=args.smooth_warp_sigma,
        )
        adam_elapsed = round(time.time() - adam_started, 4)

        learned_started = time.time()
        learned = run_fireants_nes_experiment(
            root=args.root,
            fireants_repo=args.fireants_repo,
            fixed_id=fixed_id,
            moving_id=moving_id,
            model_type="adam_net",
            hidden_channels=args.hidden_channels,
            epochs=args.epochs,
            population_size=args.population_size,
            sigma=args.sigma,
            learning_rate=args.learning_rate,
            device=args.device,
            num_actors=args.num_actors,
            num_gpus_per_actor=args.num_gpus_per_actor,
            preserve_incumbent=args.preserve_incumbent,
            record_trajectory=False,
            show_progress=False,
            scales=tuple(args.scales),
            iterations=tuple(args.residual_iterations),
            optimizer_lr=args.optimizer_lr,
            cc_kernel_size=args.cc_kernel_size,
            smooth_grad_sigma=args.smooth_grad_sigma,
            smooth_warp_sigma=args.smooth_warp_sigma,
            squaring_steps=args.squaring_steps,
        )
        learned_elapsed = round(time.time() - learned_started, 4)

        row = {
            "fixed_id": fixed_id,
            "moving_id": moving_id,
            "adam_dice": adam["dice_mean"],
            "adam_mse": adam["mse"],
            "adam_ncc_per_voxel": adam["ncc_per_voxel"],
            "adam_elapsed_seconds": adam_elapsed,
            "learned_pre_dice": learned["pre_dice"],
            "learned_pre_mse": learned["pre_mse"],
            "learned_pre_ncc_per_voxel": learned["pre_ncc_per_voxel"],
            "learned_post_dice": learned["post_dice"],
            "learned_post_mse": learned["post_mse"],
            "learned_post_ncc_per_voxel": learned["post_ncc_per_voxel"],
            "learned_elapsed_seconds": learned_elapsed,
            "delta_dice_vs_adam": learned["post_dice"] - adam["dice_mean"],
            "delta_mse_vs_adam": learned["post_mse"] - adam["mse"],
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True))

    jsonl_path = args.output_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    csv_path = args.output_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    plot_results(rows, args.output_dir)
    write_summary(rows, args.output_dir, args)
    print(json.dumps({"num_pairs": len(rows), "output_dir": str(args.output_dir)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
