from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch


@dataclass
class TrajectorySample:
    scale: int
    iteration: int
    fixed: torch.Tensor
    moved: torch.Tensor
    transform: torch.Tensor
    gradient: torch.Tensor
    velocity: torch.Tensor
    loss: float


def save_trajectory(samples: List[TrajectorySample], path: str | Path) -> None:
    payload = {
        "samples": [
            {
                "scale": sample.scale,
                "iteration": sample.iteration,
                "fixed": sample.fixed,
                "moved": sample.moved,
                "transform": sample.transform,
                "gradient": sample.gradient,
                "velocity": sample.velocity,
                "loss": sample.loss,
            }
            for sample in samples
        ]
    }
    torch.save(payload, Path(path))
