from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def _spatial_dims(displacement: torch.Tensor) -> int:
    dims = displacement.shape[-1]
    if dims not in (2, 3):
        raise ValueError(f"Only 2D and 3D fields are supported, got last dimension {dims}")
    if displacement.ndim != dims + 2:
        raise ValueError(
            f"Expected tensor of shape [B, *spatial, {dims}], got {tuple(displacement.shape)}"
        )
    return dims


def _permute_vector_to_image(dims: int) -> tuple[int, ...]:
    if dims == 2:
        return (0, 3, 1, 2)
    return (0, 4, 1, 2, 3)


def _permute_image_to_vector(dims: int) -> tuple[int, ...]:
    if dims == 2:
        return (0, 2, 3, 1)
    return (0, 2, 3, 4, 1)


def identity_grid(
    shape: Sequence[int],
    *,
    batch_size: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    align_corners: bool = True,
) -> torch.Tensor:
    """Create a normalized identity sampling grid.

    The returned tensor matches PyTorch's `grid_sample` convention and has shape
    `[B, *shape, dims]`.
    """

    dims = len(shape)
    if dims not in (2, 3):
        raise ValueError(f"Only 2D and 3D grids are supported, got shape {tuple(shape)}")

    size = (batch_size, 1, *shape)
    if dims == 2:
        affine = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1)
    else:
        affine = torch.eye(3, 4, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1)
    return F.affine_grid(affine, size=size, align_corners=align_corners)


def warp_tensor(
    tensor: torch.Tensor,
    displacement: torch.Tensor,
    *,
    align_corners: bool = True,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Warp an image-like tensor by a normalized displacement field."""

    dims = _spatial_dims(displacement)
    if tensor.ndim != dims + 2:
        raise ValueError(
            f"Expected tensor of shape [B, C, *spatial], got {tuple(tensor.shape)} for {dims}D warp"
        )

    base_grid = identity_grid(
        displacement.shape[1:-1],
        batch_size=tensor.shape[0],
        device=tensor.device,
        dtype=tensor.dtype,
        align_corners=align_corners,
    )
    sample_grid = base_grid + displacement.to(dtype=tensor.dtype)
    return F.grid_sample(
        tensor,
        sample_grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )


def compose_displacements(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    align_corners: bool = True,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Compose two normalized displacement fields.

    If `phi_1(x) = x + first(x)` and `phi_2(x) = x + second(x)`, this returns the
    displacement of `phi_1 o phi_2`.
    """

    dims = _spatial_dims(first)
    if first.shape != second.shape:
        raise ValueError(f"Expected matching shapes, got {tuple(first.shape)} and {tuple(second.shape)}")

    composed_first = warp_tensor(
        first.permute(*_permute_vector_to_image(dims)),
        second,
        align_corners=align_corners,
        mode="bilinear",
        padding_mode=padding_mode,
    ).permute(*_permute_image_to_vector(dims))
    return second + composed_first
