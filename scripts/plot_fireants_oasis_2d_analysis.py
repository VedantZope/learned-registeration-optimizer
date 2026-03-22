#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-lopt")

import matplotlib.pyplot as plt
import numpy as np


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def method_arrays(rows: list[dict[str, str]], method: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dice = np.array([float(row[f"{method}_dice_mean"]) for row in rows], dtype=float)
    mse = np.array([float(row[f"{method}_mse"]) for row in rows], dtype=float)
    ncc = np.array([float(row[f"{method}_ncc_per_voxel"]) for row in rows], dtype=float)
    return dice, mse, ncc


def summarize_methods(rows: list[dict[str, str]], methods: list[str]) -> list[dict[str, float | int | str]]:
    summary: list[dict[str, float | int | str]] = []
    for method in methods:
        dice, mse, ncc = method_arrays(rows, method)
        summary.append(
            {
                "method": method,
                "dice_mean": float(dice.mean()),
                "dice_std": float(dice.std()),
                "mse_mean": float(mse.mean()),
                "mse_std": float(mse.std()),
                "ncc_mean": float(ncc.mean()),
                "ncc_std": float(ncc.std()),
                "dice_wins": sum(
                    1
                    for row in rows
                    if all(float(row[f"{method}_dice_mean"]) >= float(row[f"{other}_dice_mean"]) for other in methods)
                ),
                "mse_wins": sum(
                    1
                    for row in rows
                    if all(float(row[f"{method}_mse"]) <= float(row[f"{other}_mse"]) for other in methods)
                ),
            }
        )
    return summary


def plot_aggregate(rows: list[dict[str, str]], methods: list[str], output_path: Path) -> None:
    labels = ["adam", "-grad s1", "-grad s2", "-grad s4"]
    dice_means = []
    mse_means = []
    for method in methods:
        dice, mse, _ = method_arrays(rows, method)
        dice_means.append(float(dice.mean()))
        mse_means.append(float(mse.mean()))

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(x, dice_means, color=["#374151", "#6b7280", "#4b5563", "#111827"])
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("Mean Dice")
    axes[0].set_title("OASIS 2D Mean Dice")
    axes[0].set_ylim(0.72, max(dice_means) + 0.02)

    axes[1].bar(x, mse_means, color=["#7c3aed", "#a855f7", "#8b5cf6", "#6d28d9"])
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel("Mean MSE")
    axes[1].set_title("OASIS 2D Mean MSE")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_pairwise(rows: list[dict[str, str]], output_path: Path) -> None:
    pairs = [("adam", "neggrad_s1", "Adam vs -grad s1"), ("adam", "neggrad_s2", "Adam vs -grad s2"), ("adam", "neggrad_s4", "Adam vs -grad s4")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for col, (left, right, title) in enumerate(pairs):
        left_dice, left_mse, _ = method_arrays(rows, left)
        right_dice, right_mse, _ = method_arrays(rows, right)

        ax = axes[0, col]
        ax.scatter(left_dice, right_dice, s=10, alpha=0.65, color="#2563eb")
        lo = min(left_dice.min(), right_dice.min())
        hi = max(left_dice.max(), right_dice.max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1)
        ax.set_xlabel(f"{left} Dice")
        ax.set_ylabel(f"{right} Dice")
        ax.set_title(title)

        ax = axes[1, col]
        ax.scatter(left_mse, right_mse, s=10, alpha=0.65, color="#dc2626")
        lo = min(left_mse.min(), right_mse.min())
        hi = max(left_mse.max(), right_mse.max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1)
        ax.set_xlabel(f"{left} MSE")
        ax.set_ylabel(f"{right} MSE")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_epoch_traces(report_dir: Path, output_path: Path) -> None:
    configs = [
        ("fireants_nes_oasis_adamnet_residual_s1_p16.json", "adam_net s1 p16", "#111827"),
        ("fireants_nes_oasis_neggrad_residual_h16_p64_e20_sigma1e2_8gpu.json", "-grad s1 p64", "#1d4ed8"),
        ("fireants_nes_oasis_neggrad_residual_s2_h16_p64_e20.json", "-grad s2 p64", "#059669"),
        ("fireants_nes_oasis_neggrad_residual_s4_h4_p64_e20.json", "-grad s4 p64", "#dc2626"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for filename, label, color in configs:
        path = report_dir / filename
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        trace = payload.get("epoch_trace", [])
        if not trace:
            continue
        epochs = [entry["epoch"] for entry in trace]
        dice = [entry["dice"] for entry in trace]
        mse = [entry["mse"] for entry in trace]
        axes[0].plot(epochs, dice, label=label, color=color, linewidth=2)
        axes[1].plot(epochs, mse, label=label, color=color, linewidth=2)

    axes[0].set_title("FireANTs NES Dice by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Dice")
    axes[1].set_title("FireANTs NES MSE by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_summary(summary: list[dict[str, float | int | str]], output_path: Path, baseline_csv: Path) -> None:
    lines = [
        "# FireANTs OASIS 2D Baseline Summary",
        "",
        f"Source: `{baseline_csv}`",
        "",
        "| method | mean_dice | std_dice | mean_mse | std_mse | mean_ncc_per_voxel | dice_wins | mse_wins |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| {row['method']} | {row['dice_mean']:.6f} | {row['dice_std']:.6f} | "
            f"{row['mse_mean']:.6f} | {row['mse_std']:.6f} | {row['ncc_mean']:.8f} | "
            f"{row['dice_wins']} | {row['mse_wins']} |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- `neggrad_s4` is the strongest baseline on both mean Dice and mean MSE.",
            "- `adam` is better than `-grad s1`, but clearly behind `-grad s4` on this fixed-to-all sweep.",
            "- `-grad s2` is already close to `adam`; the gain mostly comes from stronger composition/squaring.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot FireANTs OASIS 2D baseline and NES comparisons.")
    parser.add_argument(
        "--baseline-csv",
        type=Path,
        default=Path("/data/vedant/learned-registration-optimizer/reports/oasis_2d_fixed0001_baselines/results.csv"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("/data/vedant/learned-registration-optimizer/reports"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/vedant/learned-registration-optimizer/reports/fireants_oasis_analysis"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.baseline_csv)
    methods = ["adam", "neggrad_s1", "neggrad_s2", "neggrad_s4"]
    summary = summarize_methods(rows, methods)

    plot_aggregate(rows, methods, args.output_dir / "aggregate_metrics.png")
    plot_pairwise(rows, args.output_dir / "pairwise_scatter.png")
    plot_epoch_traces(args.report_dir, args.output_dir / "nes_epoch_traces.png")
    write_summary(summary, args.output_dir / "summary.md", args.baseline_csv)

    print(json.dumps({"output_dir": str(args.output_dir), "num_pairs": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
