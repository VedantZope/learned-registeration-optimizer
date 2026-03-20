#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path
from typing import Any

import ray

from lopt.experiments import DEFAULT_ROOT, run_nes_oasis_experiment


def build_trial_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for sigma, population_size, epochs in itertools.product(args.sigma_values, args.population_values, args.epoch_values):
        config = {
            "fixed_id": args.fixed_id,
            "moving_id": args.moving_id,
            "model_type": args.model_type,
            "hidden_channels": args.hidden_channels,
            "initial_scale": args.initial_scale,
            "loss": args.loss,
            "epochs": epochs,
            "population_size": population_size,
            "sigma": sigma,
            "learning_rate": args.learning_rate,
            "outer_iterations": args.outer_iterations,
            "update_power": args.update_power,
            "update_composition": args.update_composition,
            "root": str(args.root),
            # Avoid nested Ray/EvoTorch actor pools inside each sweep trial.
            "num_actors": None,
            "num_gpus_per_actor": None,
        }
        configs.append(config)
    return configs


def augment_summary(summary: dict[str, Any], *, trial_id: str, elapsed_seconds: float) -> dict[str, Any]:
    summary = dict(summary)
    summary["trial_id"] = trial_id
    summary["elapsed_seconds"] = round(elapsed_seconds, 4)
    summary["delta_loss"] = summary["post_loss"] - summary["pre_loss"]
    summary["delta_dice"] = summary["post_dice"] - summary["pre_dice"]
    return summary


def results_to_markdown(results: list[dict[str, Any]]) -> str:
    headers = [
        "trial_id",
        "sigma",
        "population_size",
        "epochs",
        "pre_loss",
        "post_loss",
        "delta_loss",
        "pre_dice",
        "post_dice",
        "delta_dice",
        "learned_base_scale",
        "elapsed_seconds",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for result in results:
        row = []
        for header in headers:
            value = result.get(header)
            if isinstance(value, float):
                row.append(f"{value:.6f}")
            else:
                row.append(str(value))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_results(output_dir: Path, results: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, sort_keys=True) + "\n")

    csv_path = output_dir / "results.csv"
    headers = [
        "trial_id",
        "fixed_id",
        "moving_id",
        "model_type",
        "hidden_channels",
        "initial_scale",
        "loss",
        "sigma",
        "population_size",
        "epochs",
        "learning_rate",
        "outer_iterations",
        "update_power",
        "update_composition",
        "pre_loss",
        "post_loss",
        "delta_loss",
        "pre_dice",
        "post_dice",
        "delta_dice",
        "learned_base_scale",
        "elapsed_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in headers})

    markdown_path = output_dir / "summary.md"
    markdown_path.write_text(results_to_markdown(results), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Ray-backed hyperparameter sweep for 2D OASIS NES experiments.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default="OASIS_OAS1_0002_MR1")
    parser.add_argument("--model-type", choices=["gradient_residual_conv"], default="gradient_residual_conv")
    parser.add_argument("--hidden-channels", type=int, default=4)
    parser.add_argument("--initial-scale", type=float, default=-0.05)
    parser.add_argument("--loss", choices=["ssd", "mse", "ncc"], default="mse")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--outer-iterations", type=int, default=2)
    parser.add_argument("--update-power", type=int, default=16)
    parser.add_argument("--update-composition", choices=["power", "recursive"], default="recursive")
    parser.add_argument("--sigma-values", type=float, nargs="+", default=[0.001, 0.002, 0.005])
    parser.add_argument("--population-values", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--epoch-values", type=int, nargs="+", default=[6, 12])
    parser.add_argument("--trial-gpus", type=float, default=1.0)
    parser.add_argument("--trial-cpus", type=float, default=1.0)
    parser.add_argument("--address", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/sweeps/nes_oasis_2d"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trial_configs = build_trial_configs(args)
    ray.init(address=args.address, ignore_reinit_error=True)

    @ray.remote(num_gpus=args.trial_gpus, num_cpus=args.trial_cpus)
    def run_trial(config: dict[str, Any], trial_id: str) -> dict[str, Any]:
        started = time.time()
        summary = run_nes_oasis_experiment(**config)
        return augment_summary(summary, trial_id=trial_id, elapsed_seconds=time.time() - started)

    futures = [run_trial.remote(config, f"trial_{index:02d}") for index, config in enumerate(trial_configs)]
    results = ray.get(futures)
    ray.shutdown()

    results.sort(key=lambda item: (item["post_loss"], -item["post_dice"], item["elapsed_seconds"]))
    write_results(args.output_dir, results)

    print(json.dumps({"num_trials": len(results), "output_dir": str(args.output_dir)}, indent=2))
    print(results_to_markdown(results))


if __name__ == "__main__":
    main()
