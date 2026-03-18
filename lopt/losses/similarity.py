from __future__ import annotations

import torch


def ssd_loss(fixed: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
    """Mean squared difference between fixed and moved images."""

    if fixed.shape != moved.shape:
        raise ValueError(f"Expected matching shapes, got {tuple(fixed.shape)} and {tuple(moved.shape)}")
    return torch.mean((fixed - moved) ** 2)
