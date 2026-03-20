from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F


LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _check_matching_shapes(fixed: torch.Tensor, moved: torch.Tensor) -> None:
    if fixed.shape != moved.shape:
        raise ValueError(f"Expected matching shapes, got {tuple(fixed.shape)} and {tuple(moved.shape)}")


def ssd_loss(fixed: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
    """Mean squared difference between fixed and moved images."""

    _check_matching_shapes(fixed, moved)
    return torch.mean((fixed - moved) ** 2)


def mse_loss(fixed: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
    """Alias for mean squared error to match FireANTs naming."""

    return ssd_loss(fixed, moved)


def local_ncc_loss(
    fixed: torch.Tensor,
    moved: torch.Tensor,
    *,
    window_size: int = 5,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Local normalized cross-correlation loss.

    This follows the compact LNCC formulation used in FireANTs tests:
    compute local sums over a fixed window, then minimize the negative mean NCC.
    """

    _check_matching_shapes(fixed, moved)
    ndims = fixed.ndim - 2
    if ndims not in (1, 2, 3):
        raise ValueError(f"Only 1D, 2D, and 3D inputs are supported, got {ndims}D")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    win = [window_size] * ndims
    groups = fixed.shape[1]
    pad_no = math.floor(window_size / 2)
    conv_fn = getattr(F, f"conv{ndims}d")
    stride = (1,) * ndims
    padding = (pad_no,) * ndims

    # Ported in simplified form from FireANTs' LNCC helpers.
    sum_filt = torch.ones((groups, 1, *win), device=fixed.device, dtype=fixed.dtype)
    fixed2 = fixed * fixed
    moved2 = moved * moved
    fixed_moved = fixed * moved

    fixed_sum = conv_fn(fixed, sum_filt, stride=stride, padding=padding, groups=groups)
    moved_sum = conv_fn(moved, sum_filt, stride=stride, padding=padding, groups=groups)
    fixed2_sum = conv_fn(fixed2, sum_filt, stride=stride, padding=padding, groups=groups)
    moved2_sum = conv_fn(moved2, sum_filt, stride=stride, padding=padding, groups=groups)
    fixed_moved_sum = conv_fn(fixed_moved, sum_filt, stride=stride, padding=padding, groups=groups)

    win_size = float(math.prod(win))
    cross = fixed_moved_sum - moved_sum * fixed_sum / win_size
    fixed_var = fixed2_sum - fixed_sum * fixed_sum / win_size
    moved_var = moved2_sum - moved_sum * moved_sum / win_size
    ncc = (cross * cross) / (fixed_var * moved_var + eps)
    return -torch.mean(ncc)


def soft_dice_score(
    fixed: torch.Tensor,
    moved: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Soft Dice score for probabilistic or binary masks."""

    _check_matching_shapes(fixed, moved)
    reduce_dims = tuple(range(2, fixed.ndim))
    intersection = 2.0 * (fixed * moved).sum(dim=reduce_dims)
    union = fixed.sum(dim=reduce_dims) + moved.sum(dim=reduce_dims)
    return ((intersection + eps) / (union + eps)).mean()


def dice_loss(
    fixed: torch.Tensor,
    moved: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Dice loss suitable for minimization."""

    return 1.0 - soft_dice_score(fixed, moved, eps=eps)


def get_loss_fn(name: str, **kwargs: object) -> LossFn:
    """Resolve a registration loss by name."""

    normalized = name.lower()
    if normalized in {"ssd", "mse"}:
        return mse_loss
    if normalized in {"ncc", "lncc"}:
        return lambda fixed, moved: local_ncc_loss(fixed, moved, **kwargs)
    if normalized in {"dice", "soft_dice"}:
        return lambda fixed, moved: dice_loss(fixed, moved, **kwargs)
    raise ValueError(f"Unsupported loss function '{name}'")
