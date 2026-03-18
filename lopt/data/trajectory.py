from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import torch
from torch.utils.data import Dataset


@dataclass
class TrajectorySample:
    scale: int
    iteration: int
    fixed: torch.Tensor
    moved: torch.Tensor
    transform: torch.Tensor
    gradient: torch.Tensor
    update: torch.Tensor
    loss: float

    @property
    def velocity(self) -> torch.Tensor:
        """Backward-compatible alias from the earlier SVF-style prototype."""

        return self.update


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
                "update": sample.update,
                "loss": sample.loss,
            }
            for sample in samples
        ]
    }
    torch.save(payload, Path(path))


def load_trajectory(path: str | Path) -> List[TrajectorySample]:
    payload = torch.load(Path(path))
    return [
        TrajectorySample(
            scale=sample["scale"],
            iteration=sample["iteration"],
            fixed=sample["fixed"],
            moved=sample["moved"],
            transform=sample["transform"],
            gradient=sample["gradient"],
            update=sample.get("update", sample["velocity"]),
            loss=sample["loss"],
        )
        for sample in payload["samples"]
    ]


class TrajectoryDataset(Dataset[dict[str, torch.Tensor]]):
    """Dataset wrapper that converts logged teacher states into imitation samples."""

    def __init__(self, samples: List[TrajectorySample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        spatial_shape = sample.transform.shape[1:-1]
        scale_channel = torch.full((1, *spatial_shape), float(sample.scale), dtype=sample.fixed.dtype)
        iteration_channel = torch.full((1, *spatial_shape), float(sample.iteration), dtype=sample.fixed.dtype)

        transform = sample.transform.permute(0, 3, 1, 2)
        gradient = sample.gradient.permute(0, 3, 1, 2)
        update = sample.update.permute(0, 3, 1, 2)

        inputs = torch.cat(
            [
                sample.fixed,
                sample.moved,
                transform,
                gradient,
                scale_channel.unsqueeze(0),
                iteration_channel.unsqueeze(0),
            ],
            dim=1,
        )
        return {
            "inputs": inputs.squeeze(0),
            "target": update.squeeze(0),
            "scale": torch.tensor(sample.scale, dtype=torch.int64),
            "iteration": torch.tensor(sample.iteration, dtype=torch.int64),
        }
