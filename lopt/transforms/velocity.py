from __future__ import annotations

import torch

from lopt.transforms.grid import identity_grid


def integrate_velocity(velocity: torch.Tensor, steps: int = 6, *, align_corners: bool = True) -> torch.Tensor:
    """Integrate a stationary velocity field with scaling and squaring.

    The input and output are normalized displacement-like vector fields of shape
    `[B, *spatial, dims]`, matching PyTorch `grid_sample` coordinates.

    This implementation is adapted from FireANTs' `scaling_and_squaring`
    backend and kept local here until the learned optimizer is integrated into a
    FireANTs fork.
    """

    if steps < 0:
        raise ValueError("steps must be non-negative")
    dims = velocity.shape[-1]
    if dims not in (2, 3):
        raise ValueError(f"Only 2D and 3D velocities are supported, got last dimension {dims}")
    if velocity.ndim != dims + 2:
        raise ValueError(
            f"Expected tensor of shape [B, *spatial, {dims}], got {tuple(velocity.shape)}"
        )

    grid = identity_grid(
        velocity.shape[1:-1],
        batch_size=velocity.shape[0],
        device=velocity.device,
        dtype=velocity.dtype,
        align_corners=align_corners,
    )
    displacement = velocity / (2**steps)
    if dims == 2:
        for _ in range(steps):
            disp_img = displacement.permute(0, 3, 1, 2)
            displacement = displacement + torch.nn.functional.grid_sample(
                disp_img,
                grid + displacement,
                align_corners=align_corners,
                padding_mode="border",
            ).permute(0, 2, 3, 1)
    else:
        for _ in range(steps):
            disp_img = displacement.permute(0, 4, 1, 2, 3)
            displacement = displacement + torch.nn.functional.grid_sample(
                disp_img,
                grid + displacement,
                align_corners=align_corners,
                padding_mode="border",
            ).permute(0, 2, 3, 4, 1)
    return displacement
