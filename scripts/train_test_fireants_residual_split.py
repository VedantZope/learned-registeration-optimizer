#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-lopt")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lopt.experiments.fireants_nes import (
    DEFAULT_FIREANTS_REPO,
    DEFAULT_ROOT,
    _evaluate_fireants_model,
    _import_fireants,
    _load_oasis_assets,
    _trainable_parameters,
    build_model,
    make_fireants_learned_rule,
)
from lopt.trainers import train_nes_with_vector_eval
from scripts.eval_fireants_oasis_2d_baselines import list_cases


def _ordered_pairs(cases: list[str]) -> list[tuple[str, str]]:
    return [(fixed_id, moving_id) for fixed_id in cases for moving_id in cases if moving_id != fixed_id]


@dataclass
class FireantsMultiPairVectorEvaluator:
    root: Path
    fireants_repo: Path
    pairs: list[tuple[str, str]]
    model_type: str
    hidden_channels: int
    initial_scale: float
    device: str
    scales: tuple[int, ...]
    iterations: tuple[int, ...]
    optimizer_lr: float
    cc_kernel_size: int
    smooth_grad_sigma: float
    smooth_warp_sigma: float
    squaring_steps: int
    _state: dict[tuple[str, str], Any] = field(default_factory=dict, init=False, repr=False)
    _model: torch.nn.Module | None = field(default=None, init=False, repr=False)
    _params: list[torch.nn.Parameter] = field(default_factory=list, init=False, repr=False)

    def _ensure_model(self, eval_device: str) -> None:
        if self._model is None:
            self._model = build_model(self.model_type, self.hidden_channels, self.initial_scale).to(eval_device)
            self._params = _trainable_parameters(self._model)

    def _ensure_pair_assets(self, fixed_id: str, moving_id: str, eval_device: str) -> Any:
        key = (fixed_id, moving_id)
        if key not in self._state:
            self._state[key] = _load_oasis_assets(
                root=self.root,
                fixed_id=fixed_id,
                moving_id=moving_id,
                device=eval_device,
                fireants_repo=self.fireants_repo,
            )
        return self._state[key]

    def __call__(self, vector: torch.Tensor, epoch: int | None = None) -> torch.Tensor:
        del epoch
        eval_device = "cuda" if torch.cuda.is_available() and str(self.device).startswith("cuda") else str(self.device)
        self._ensure_model(eval_device)
        assert self._model is not None
        vector_to_parameters(torch.as_tensor(vector, device=next(self._model.parameters()).device), self._params)

        rewards: list[float] = []
        for fixed_id, moving_id in self.pairs:
            GreedyRegistration, fixed_image, moving_image, fixed_seg, moving_seg = self._ensure_pair_assets(
                fixed_id, moving_id, eval_device
            )
            metrics = _evaluate_fireants_model(
                self._model,
                GreedyRegistration=GreedyRegistration,
                fixed_image=fixed_image,
                moving_image=moving_image,
                fixed_seg=fixed_seg,
                moving_seg=moving_seg,
                scales=list(self.scales),
                iterations=list(self.iterations),
                optimizer_lr=self.optimizer_lr,
                cc_kernel_size=self.cc_kernel_size,
                smooth_grad_sigma=self.smooth_grad_sigma,
                smooth_warp_sigma=self.smooth_warp_sigma,
                show_progress=False,
                squaring_steps=self.squaring_steps,
            )
            rewards.append(float(metrics["ncc_per_voxel"]))
        return torch.tensor(float(np.mean(rewards)), dtype=torch.float32, device="cpu")

    def reset_cache(self) -> None:
        self._state.clear()
        self._model = None
        self._params = []

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_state"] = {}
        state["_model"] = None
        state["_params"] = []
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._state = {}
        self._model = None
        self._params = []


def evaluate_adam_pair(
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
    GreedyRegistration, fixed_image, moving_image, fixed_seg, moving_seg = _load_oasis_assets(
        root=root,
        fixed_id=fixed_id,
        moving_id=moving_id,
        device=device,
        fireants_repo=fireants_repo,
    )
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
        moved_label = (torch.nn.functional.grid_sample(moving_label, warp, mode="bilinear", align_corners=True) >= 0.5).float()
        dice_per_label.append(float((2.0 * (moved_label * fixed_label).mean() / (moved_label.mean() + fixed_label.mean())).item()))

    return {
        "dice_mean": float(np.mean(dice_per_label)),
        "mse": mse,
        "ncc_per_voxel": ncc_per_voxel,
    }


def evaluate_learned_pair(
    *,
    model: torch.nn.Module,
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
    squaring_steps: int,
) -> dict[str, float]:
    GreedyRegistration, fixed_image, moving_image, fixed_seg, moving_seg = _load_oasis_assets(
        root=root,
        fixed_id=fixed_id,
        moving_id=moving_id,
        device=device,
        fireants_repo=fireants_repo,
    )
    return _evaluate_fireants_model(
        model,
        GreedyRegistration=GreedyRegistration,
        fixed_image=fixed_image,
        moving_image=moving_image,
        fixed_seg=fixed_seg,
        moving_seg=moving_seg,
        scales=scales,
        iterations=iterations,
        optimizer_lr=optimizer_lr,
        cc_kernel_size=cc_kernel_size,
        smooth_grad_sigma=smooth_grad_sigma,
        smooth_warp_sigma=smooth_warp_sigma,
        show_progress=False,
        squaring_steps=squaring_steps,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a shared FireANTs residual model on train pairs and compare it to Adam on unseen test pairs.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fireants-repo", type=Path, default=DEFAULT_FIREANTS_REPO)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--train-case-count", type=int, default=10)
    parser.add_argument("--test-case-count", type=int, default=5)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--hidden-channels", type=int, default=4)
    parser.add_argument("--initial-scale", type=float, default=-0.05)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--population-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--train-iterations", type=int, nargs="+", default=[50, 25, 15])
    parser.add_argument("--adam-test-iterations", type=int, nargs="+", default=[200, 100, 50])
    parser.add_argument("--learned-test-iterations", type=int, nargs="+", default=[50, 25, 15])
    parser.add_argument("--squaring-steps", type=int, default=4)
    parser.add_argument("--num-actors", type=int, default=None)
    parser.add_argument("--num-gpus-per-actor", type=float, default=None)
    parser.add_argument("--preserve-incumbent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.scales) != len(args.train_iterations):
        raise ValueError("--scales and --train-iterations must have the same length")
    if len(args.scales) != len(args.adam_test_iterations):
        raise ValueError("--scales and --adam-test-iterations must have the same length")
    if len(args.scales) != len(args.learned_test_iterations):
        raise ValueError("--scales and --learned-test-iterations must have the same length")

    all_cases = list_cases(args.root)
    train_start = args.start_index
    train_end = train_start + args.train_case_count
    test_end = train_end + args.test_case_count
    if test_end > len(all_cases):
        raise ValueError("Requested split exceeds available OASIS cases")

    train_cases = all_cases[train_start:train_end]
    test_cases = all_cases[train_end:test_end]
    train_pairs = _ordered_pairs(train_cases)
    test_pairs = _ordered_pairs(test_cases)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model("adam_net", args.hidden_channels, args.initial_scale).to(args.device)
    evaluator = FireantsMultiPairVectorEvaluator(
        root=args.root,
        fireants_repo=args.fireants_repo,
        pairs=train_pairs,
        model_type="adam_net",
        hidden_channels=args.hidden_channels,
        initial_scale=args.initial_scale,
        device=args.device,
        scales=tuple(args.scales),
        iterations=tuple(args.train_iterations),
        optimizer_lr=args.optimizer_lr,
        cc_kernel_size=args.cc_kernel_size,
        smooth_grad_sigma=args.smooth_grad_sigma,
        smooth_warp_sigma=args.smooth_warp_sigma,
        squaring_steps=args.squaring_steps,
    )

    train_started = time.time()
    history = train_nes_with_vector_eval(
        model,
        evaluate_vector=evaluator,
        epochs=args.epochs,
        population_size=args.population_size,
        sigma=args.sigma,
        learning_rate=args.learning_rate,
        num_actors=args.num_actors,
        num_gpus_per_actor=args.num_gpus_per_actor,
        preserve_incumbent=args.preserve_incumbent,
        record_trajectory=False,
        show_progress=True,
        use_cuda_eval=str(args.device).startswith("cuda"),
    )
    training_elapsed = round(time.time() - train_started, 4)

    checkpoint_path = args.output_dir / "learned_residual_checkpoint.pt"
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint_path)

    rows: list[dict[str, Any]] = []
    for fixed_id, moving_id in test_pairs:
        adam_started = time.time()
        adam_metrics = evaluate_adam_pair(
            root=args.root,
            fireants_repo=args.fireants_repo,
            fixed_id=fixed_id,
            moving_id=moving_id,
            device=args.device,
            scales=list(args.scales),
            iterations=list(args.adam_test_iterations),
            optimizer_lr=args.optimizer_lr,
            cc_kernel_size=args.cc_kernel_size,
            smooth_grad_sigma=args.smooth_grad_sigma,
            smooth_warp_sigma=args.smooth_warp_sigma,
        )
        adam_elapsed = round(time.time() - adam_started, 4)

        learned_started = time.time()
        learned_metrics = evaluate_learned_pair(
            model=model,
            root=args.root,
            fireants_repo=args.fireants_repo,
            fixed_id=fixed_id,
            moving_id=moving_id,
            device=args.device,
            scales=list(args.scales),
            iterations=list(args.learned_test_iterations),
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
            "adam_dice": adam_metrics["dice_mean"],
            "adam_mse": adam_metrics["mse"],
            "adam_ncc_per_voxel": adam_metrics["ncc_per_voxel"],
            "adam_elapsed_seconds": adam_elapsed,
            "learned_dice": learned_metrics["dice_mean"],
            "learned_mse": learned_metrics["mse"],
            "learned_ncc_per_voxel": learned_metrics["ncc_per_voxel"],
            "learned_elapsed_seconds": learned_elapsed,
            "delta_dice_vs_adam": learned_metrics["dice_mean"] - adam_metrics["dice_mean"],
            "delta_mse_vs_adam": learned_metrics["mse"] - adam_metrics["mse"],
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True))

    results_csv = args.output_dir / "test_results.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    results_jsonl = args.output_dir / "test_results.jsonl"
    with results_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    split_info = {
        "train_cases": train_cases,
        "test_cases": test_cases,
        "train_pairs": train_pairs,
        "test_pairs": test_pairs,
        "training_elapsed_seconds": training_elapsed,
        "epochs": args.epochs,
        "population_size": args.population_size,
        "sigma": args.sigma,
        "hidden_channels": args.hidden_channels,
        "train_iterations": list(args.train_iterations),
        "adam_test_iterations": list(args.adam_test_iterations),
        "learned_test_iterations": list(args.learned_test_iterations),
        "squaring_steps": args.squaring_steps,
        "checkpoint": str(checkpoint_path),
        "reward_means": [round(record.reward_mean, 8) for record in history],
    }
    (args.output_dir / "split.json").write_text(json.dumps(split_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    adam_dice = np.array([row["adam_dice"] for row in rows], dtype=float)
    learned_dice = np.array([row["learned_dice"] for row in rows], dtype=float)
    adam_mse = np.array([row["adam_mse"] for row in rows], dtype=float)
    learned_mse = np.array([row["learned_mse"] for row in rows], dtype=float)
    adam_time = np.array([row["adam_elapsed_seconds"] for row in rows], dtype=float)
    learned_time = np.array([row["learned_elapsed_seconds"] for row in rows], dtype=float)

    axes[0].bar([0, 1], [adam_dice.mean(), learned_dice.mean()], color=["#111827", "#059669"])
    axes[0].set_xticks([0, 1], ["adam", "learned"])
    axes[0].set_ylabel("Mean Dice")
    axes[0].set_title("Test Dice")

    axes[1].bar([0, 1], [adam_mse.mean(), learned_mse.mean()], color=["#7c3aed", "#16a34a"])
    axes[1].set_xticks([0, 1], ["adam", "learned"])
    axes[1].set_ylabel("Mean MSE")
    axes[1].set_title("Test MSE")

    axes[2].bar([0, 1], [adam_time.mean(), learned_time.mean()], color=["#0f766e", "#b45309"])
    axes[2].set_xticks([0, 1], ["adam", "learned"])
    axes[2].set_ylabel("Mean inference time (s)")
    axes[2].set_title("Test Runtime")
    fig.tight_layout()
    fig.savefig(args.output_dir / "test_aggregate.png", dpi=180)
    plt.close(fig)

    summary_lines = [
        "# Train/Test FireANTs Residual Split",
        "",
        f"- train cases: `{len(train_cases)}`",
        f"- test cases: `{len(test_cases)}`",
        f"- train ordered pairs: `{len(train_pairs)}`",
        f"- test ordered pairs: `{len(test_pairs)}`",
        f"- hidden channels: `{args.hidden_channels}`",
        f"- training time: `{training_elapsed:.3f}s`",
        f"- mean Adam Dice on test: `{adam_dice.mean():.6f}`",
        f"- mean learned Dice on test: `{learned_dice.mean():.6f}`",
        f"- mean Adam MSE on test: `{adam_mse.mean():.6f}`",
        f"- mean learned MSE on test: `{learned_mse.mean():.6f}`",
        f"- mean Adam inference time: `{adam_time.mean():.3f}s`",
        f"- mean learned inference time: `{learned_time.mean():.3f}s`",
        f"- Dice wins on test: Adam `{sum(row['adam_dice'] >= row['learned_dice'] for row in rows)}`, learned `{sum(row['learned_dice'] > row['adam_dice'] for row in rows)}`",
        f"- MSE wins on test: Adam `{sum(row['adam_mse'] <= row['learned_mse'] for row in rows)}`, learned `{sum(row['learned_mse'] < row['adam_mse'] for row in rows)}`",
    ]
    (args.output_dir / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "train_pairs": len(train_pairs), "test_pairs": len(test_pairs)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
