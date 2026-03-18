from __future__ import annotations

import torch

from lopt.transforms.grid import warp_tensor


def make_gaussian_blob_pair(
    *,
    size: int = 32,
    translation: tuple[float, float] = (0.15, -0.1),
    sigma: float = 0.22,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a simple 2D registration pair and the displacement used to warp it."""

    coords = torch.linspace(-1.0, 1.0, size, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    blob = torch.exp(-((xx**2 + yy**2) / (2 * sigma**2)))
    fixed = blob.unsqueeze(0).unsqueeze(0)

    true_displacement = torch.zeros(1, size, size, 2, device=device, dtype=dtype)
    true_displacement[..., 0] = translation[0]
    true_displacement[..., 1] = translation[1]
    moving = warp_tensor(fixed, true_displacement)
    return fixed, moving, true_displacement
