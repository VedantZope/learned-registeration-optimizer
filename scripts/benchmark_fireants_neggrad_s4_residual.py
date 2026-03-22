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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lopt.experiments.fireants_nes import DEFAULT_FIREANTS_REPO, DEFAULT_ROOT, run_fireants_nes_experiment
from scripts.eval_fireants_oasis_2d_baselines import build_pair_list, list_cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark plain -grad s4 against -grad s4 + residual on OASIS 2D.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fireants-repo", type=Path, default=DEFAULT_FIREANTS_REPO)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--pair-mode", choices=["fixed_to_all", "adjacent", "explicit"], default="fixed_to_all")
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-type", choices=["adam_net"], default="adam_net")
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--population-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[200, 100, 50])
    parser.add_argument("--squaring-steps", type=int, default=4)
    parser.add_argument("--num-actors", type=int, default=None)
    parser.add_argument("--num-gpus-per-actor", type=float, default=None)
    parser.add_argument("--preserve-incumbent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def plot_results(rows: list[dict[str, Any]], output_dir: Path) -> None:
    baseline_dice = np.array([row["baseline_dice"] for row in rows], dtype=float)
    pre_dice = np.array([row["residual_pre_dice"] for row in rows], dtype=float)
    post_dice = np.array([row["residual_post_dice"] for row in rows], dtype=float)
    baseline_mse = np.array([row["baseline_mse"] for row in rows], dtype=float)
    pre_mse = np.array([row["residual_pre_mse"] for row in rows], dtype=float)
    post_mse = np.array([row["residual_post_mse"] for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(3)
    axes[0].bar(x, [baseline_dice.mean(), pre_dice.mean(), post_dice.mean()], color=["#111827", "#2563eb", "#059669"])
    axes[0].set_xticks(x, ["-grad s4", "residual pre", "residual post"])
    axes[0].set_ylabel("Mean Dice")
    axes[0].set_title("Mean Dice Across Pairs")

    axes[1].bar(x, [baseline_mse.mean(), pre_mse.mean(), post_mse.mean()], color=["#7c3aed", "#a855f7", "#16a34a"])
    axes[1].set_xticks(x, ["-grad s4", "residual pre", "residual post"])
    axes[1].set_ylabel("Mean MSE")
    axes[1].set_title("Mean MSE Across Pairs")
    fig.tight_layout()
    fig.savefig(output_dir / "aggregate.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(baseline_dice, post_dice, s=12, alpha=0.7, color="#2563eb")
    lo = min(baseline_dice.min(), post_dice.min())
    hi = max(baseline_dice.max(), post_dice.max())
    axes[0].plot([lo, hi], [lo, hi], "--", color="black", linewidth=1)
    axes[0].set_xlabel("-grad s4 Dice")
    axes[0].set_ylabel("residual post Dice")
    axes[0].set_title("Dice: baseline vs trained residual")

    axes[1].scatter(baseline_mse, post_mse, s=12, alpha=0.7, color="#dc2626")
    lo = min(baseline_mse.min(), post_mse.min())
    hi = max(baseline_mse.max(), post_mse.max())
    axes[1].plot([lo, hi], [lo, hi], "--", color="black", linewidth=1)
    axes[1].set_xlabel("-grad s4 MSE")
    axes[1].set_ylabel("residual post MSE")
    axes[1].set_title("MSE: baseline vs trained residual")
    fig.tight_layout()
    fig.savefig(output_dir / "baseline_vs_residual.png", dpi=180)
    plt.close(fig)


def write_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    def mean(key: str) -> float:
        return float(np.mean([row[key] for row in rows]))

    baseline_better_dice = sum(row["baseline_dice"] >= row["residual_post_dice"] for row in rows)
    residual_better_dice = sum(row["residual_post_dice"] > row["baseline_dice"] for row in rows)
    baseline_better_mse = sum(row["baseline_mse"] <= row["residual_post_mse"] for row in rows)
    residual_better_mse = sum(row["residual_post_mse"] < row["baseline_mse"] for row in rows)

    lines = [
        "# -grad s4 vs residual benchmark",
        "",
        f"- pairs: `{len(rows)}`",
        f"- mean baseline Dice: `{mean('baseline_dice'):.6f}`",
        f"- mean residual pre Dice: `{mean('residual_pre_dice'):.6f}`",
        f"- mean residual post Dice: `{mean('residual_post_dice'):.6f}`",
        f"- mean baseline MSE: `{mean('baseline_mse'):.6f}`",
        f"- mean residual pre MSE: `{mean('residual_pre_mse'):.6f}`",
        f"- mean residual post MSE: `{mean('residual_post_mse'):.6f}`",
        "",
        f"- Dice wins: baseline `{baseline_better_dice}`, residual post `{residual_better_dice}`",
        f"- MSE wins: baseline `{baseline_better_mse}`, residual post `{residual_better_mse}`",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if len(args.scales) != len(args.iterations):
        raise ValueError("--scales and --iterations must have the same length")

    cases = list_cases(args.root)
    pairs = build_pair_list(args, cases)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for fixed_id, moving_id in pairs:
        started = time.time()
        residual = run_fireants_nes_experiment(
            root=args.root,
            fireants_repo=args.fireants_repo,
            fixed_id=fixed_id,
            moving_id=moving_id,
            model_type=args.model_type,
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
            iterations=tuple(args.iterations),
            optimizer_lr=args.optimizer_lr,
            cc_kernel_size=args.cc_kernel_size,
            smooth_grad_sigma=args.smooth_grad_sigma,
            smooth_warp_sigma=args.smooth_warp_sigma,
            squaring_steps=args.squaring_steps,
        )
        row = {
            "fixed_id": fixed_id,
            "moving_id": moving_id,
            # For AdamNetLikeUpdateNet, the zero-initialized residual head means the
            # pre-training model is exactly the plain `-grad` baseline at the chosen
            # squaring factor.
            "baseline_dice": residual["pre_dice"],
            "baseline_mse": residual["pre_mse"],
            "baseline_ncc_per_voxel": residual["pre_ncc_per_voxel"],
            "residual_pre_dice": residual["pre_dice"],
            "residual_pre_mse": residual["pre_mse"],
            "residual_pre_ncc_per_voxel": residual["pre_ncc_per_voxel"],
            "residual_post_dice": residual["post_dice"],
            "residual_post_mse": residual["post_mse"],
            "residual_post_ncc_per_voxel": residual["post_ncc_per_voxel"],
            "delta_dice_vs_baseline": residual["post_dice"] - residual["pre_dice"],
            "delta_mse_vs_baseline": residual["post_mse"] - residual["pre_mse"],
            "elapsed_seconds": round(time.time() - started, 4),
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True))

    jsonl_path = args.output_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    headers = list(rows[0].keys()) if rows else []
    csv_path = args.output_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    plot_results(rows, args.output_dir)
    write_summary(rows, args.output_dir)
    print(json.dumps({"num_pairs": len(rows), "output_dir": str(args.output_dir)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
