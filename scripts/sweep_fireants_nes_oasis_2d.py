#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lopt.experiments.fireants_nes import DEFAULT_FIREANTS_REPO, DEFAULT_ROOT, run_fireants_nes_experiment


def _parse_num_actors(value: str | None) -> int | str | None:
    if value is None:
        return None
    if value == "num_gpus":
        return value
    return int(value)


def build_trial_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for sigma, population_size, epochs, squaring_steps in itertools.product(
        args.sigma_values,
        args.population_values,
        args.epoch_values,
        args.squaring_step_values,
    ):
        configs.append(
            {
                "root": str(args.root),
                "fireants_repo": str(args.fireants_repo),
                "fixed_id": args.fixed_id,
                "moving_id": args.moving_id,
                "model_type": args.model_type,
                "hidden_channels": args.hidden_channels,
                "initial_scale": args.initial_scale,
                "epochs": epochs,
                "population_size": population_size,
                "sigma": sigma,
                "learning_rate": args.learning_rate,
                "device": args.device,
                "preserve_incumbent": args.preserve_incumbent,
                "record_trajectory": args.record_trajectory,
                "show_progress": False,
                "scales": tuple(args.scales),
                "iterations": tuple(args.iterations),
                "optimizer_lr": args.optimizer_lr,
                "cc_kernel_size": args.cc_kernel_size,
                "smooth_grad_sigma": args.smooth_grad_sigma,
                "smooth_warp_sigma": args.smooth_warp_sigma,
                "squaring_steps": squaring_steps,
                "num_actors": args.num_actors,
                "num_gpus_per_actor": args.num_gpus_per_actor,
            }
        )
    return configs


def augment_summary(summary: dict[str, Any], *, trial_id: str, elapsed_seconds: float) -> dict[str, Any]:
    result = dict(summary)
    result["trial_id"] = trial_id
    result["elapsed_seconds"] = round(elapsed_seconds, 4)
    result["delta_dice"] = result["post_dice"] - result["pre_dice"]
    result["delta_mse"] = result["post_mse"] - result["pre_mse"]
    result["delta_ncc"] = result["post_ncc_per_voxel"] - result["pre_ncc_per_voxel"]
    return result


def write_results(output_dir: Path, results: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, sort_keys=True) + "\n")

    headers = [
        "trial_id",
        "squaring_steps",
        "sigma",
        "population_size",
        "epochs",
        "pre_dice",
        "post_dice",
        "delta_dice",
        "pre_mse",
        "post_mse",
        "delta_mse",
        "pre_ncc_per_voxel",
        "post_ncc_per_voxel",
        "delta_ncc",
        "elapsed_seconds",
    ]
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in headers})

    summary_md = output_dir / "summary.md"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for result in results:
        row: list[str] = []
        for key in headers:
            value = result.get(key)
            if isinstance(value, float):
                row.append(f"{value:.6f}")
            else:
                row.append(str(value))
        lines.append("| " + " | ".join(row) + " |")
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep FireANTs-hosted NES configs for OASIS 2D.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fireants-repo", type=Path, default=DEFAULT_FIREANTS_REPO)
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default="OASIS_OAS1_0002_MR1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-type", choices=["adam_net"], default="adam_net")
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--initial-scale", type=float, default=-0.05)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--squaring-step-values", type=int, nargs="+", default=[1])
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[200, 100, 50])
    parser.add_argument("--sigma-values", type=float, nargs="+", required=True)
    parser.add_argument("--population-values", type=int, nargs="+", default=[64])
    parser.add_argument("--epoch-values", type=int, nargs="+", default=[20])
    parser.add_argument("--num-actors", type=_parse_num_actors, default=None)
    parser.add_argument("--num-gpus-per-actor", type=float, default=None)
    parser.add_argument("--preserve-incumbent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record-trajectory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.scales) != len(args.iterations):
        raise ValueError("--scales and --iterations must have the same length")

    trial_configs = build_trial_configs(args)
    results: list[dict[str, Any]] = []
    for index, config in enumerate(trial_configs):
        trial_id = f"trial_{index:02d}"
        started = time.time()
        summary = run_fireants_nes_experiment(**config)
        results.append(augment_summary(summary, trial_id=trial_id, elapsed_seconds=time.time() - started))

    results.sort(key=lambda item: (-item["post_dice"], item["post_mse"], -item["post_ncc_per_voxel"]))
    write_results(args.output_dir, results)
    print(json.dumps({"num_trials": len(results), "output_dir": str(args.output_dir)}, indent=2))
    print(json.dumps(results[0], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
