from __future__ import annotations

import torch
from torch import nn


class UpdateNet(nn.Module):
    """Small local convolutional update network for imitation learning."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        out_channels: int = 2,
        spatial_dims: int = 2,
    ) -> None:
        super().__init__()
        if spatial_dims == 2:
            conv = nn.Conv2d
        elif spatial_dims == 3:
            conv = nn.Conv3d
        else:
            raise ValueError(f"Only 2D and 3D models are supported, got {spatial_dims}")
        self.net = nn.Sequential(
            conv(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            conv(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            conv(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
