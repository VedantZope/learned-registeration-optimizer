#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an lopt model with SNES using FireANTs NCC as the outer objective.")
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--fireants-repo", type=str, default=str(DEFAULT_FIREANTS_REPO))
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default="OASIS_OAS1_0002_MR1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-type", choices=["gradient_scale", "adam_net"], default="adam_net")
    parser.add_argument("--hidden-channels", type=int, default=4)
    parser.add_argument("--initial-scale", type=float, default=-0.05)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.001)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--num-actors", type=_parse_num_actors, default=None)
    parser.add_argument("--num-gpus-per-actor", type=float, default=None)
    parser.add_argument("--preserve-incumbent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record-trajectory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-out", type=str, default=None)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--squaring-steps", type=int, default=16)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[20, 20, 10])
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.scales) != len(args.iterations):
        raise ValueError("--scales and --iterations must have the same length")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for FireANTs NES, but torch.cuda.is_available() is False. "
            "Use --device cpu if you intentionally want a CPU run."
        )

    summary = run_fireants_nes_experiment(
        root=args.root,
        fireants_repo=args.fireants_repo,
        fixed_id=args.fixed_id,
        moving_id=args.moving_id,
        model_type=args.model_type,
        hidden_channels=args.hidden_channels,
        initial_scale=args.initial_scale,
        epochs=args.epochs,
        population_size=args.population_size,
        sigma=args.sigma,
        learning_rate=args.learning_rate,
        device=args.device,
        num_actors=args.num_actors,
        num_gpus_per_actor=args.num_gpus_per_actor,
        preserve_incumbent=args.preserve_incumbent,
        record_trajectory=args.record_trajectory,
        show_progress=args.show_progress,
        scales=tuple(args.scales),
        iterations=tuple(args.iterations),
        optimizer_lr=args.optimizer_lr,
        cc_kernel_size=args.cc_kernel_size,
        smooth_grad_sigma=args.smooth_grad_sigma,
        smooth_warp_sigma=args.smooth_warp_sigma,
        squaring_steps=args.squaring_steps,
    )
    checkpoint_state = summary.pop("model_state_dict", None)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output is not None:
        Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.checkpoint_out is not None and checkpoint_state is not None:
        torch.save(checkpoint_state, args.checkpoint_out)


if __name__ == "__main__":
    main()
