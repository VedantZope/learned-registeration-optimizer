#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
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
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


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
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output is not None:
        Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
