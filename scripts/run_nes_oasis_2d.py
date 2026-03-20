#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from lopt.experiments import DEFAULT_ROOT, run_nes_oasis_experiment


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
    parser.add_argument("--preserve-incumbent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record-trajectory", action="store_true")
    parser.add_argument("--plot-path", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def write_trajectory_plot(summary: dict, plot_path: Path) -> None:
    epoch_trace = summary.get("epoch_trace", [])
    if not epoch_trace:
        raise ValueError("No epoch trace found. Run with --record-trajectory to generate a plot.")
    epochs = [entry["epoch"] for entry in epoch_trace]
    losses = [entry["loss"] for entry in epoch_trace]
    dices = [entry["dice"] for entry in epoch_trace]

    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(epochs, losses, marker="o")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("NES Trajectory")
    axes[1].plot(epochs, dices, marker="o")
    axes[1].set_ylabel("Dice")
    axes[1].set_xlabel("Epoch")
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    summary = run_nes_oasis_experiment(
        root=Path(args.root),
        fixed_id=args.fixed_id,
        moving_id=args.moving_id,
        model_type=args.model_type,
        hidden_channels=args.hidden_channels,
        initial_scale=args.initial_scale,
        loss=args.loss,
        epochs=args.epochs,
        population_size=args.population_size,
        sigma=args.sigma,
        learning_rate=args.learning_rate,
        outer_iterations=args.outer_iterations,
        update_power=args.update_power,
        update_composition=args.update_composition,
        num_actors=args.num_actors,
        num_gpus_per_actor=args.num_gpus_per_actor,
        preserve_incumbent=args.preserve_incumbent,
        record_trajectory=args.record_trajectory,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output is not None:
        Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.plot_path is not None:
        write_trajectory_plot(summary, Path(args.plot_path))


if __name__ == "__main__":
    main()
