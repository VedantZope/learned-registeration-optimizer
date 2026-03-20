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


class ResidualUpdateNet(nn.Module):
    """Residual update network anchored to a stable scaled-gradient baseline."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        out_channels: int = 2,
        spatial_dims: int = 2,
        initial_scale: float = -0.05,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.base_scale = nn.Parameter(torch.tensor(initial_scale))
        self.residual_scale = residual_scale
        self.residual_net = UpdateNet(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            spatial_dims=spatial_dims,
        )
        final_layer = self.residual_net.net[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_update = self.base_scale * x[:, 4:6]
        residual = self.residual_scale * torch.tanh(self.residual_net(x))
        return base_update + residual


class ScaleOnlyResidualNet(nn.Module):
    """Scale-only version of the residual updater for low-dimensional NES diagnostics."""

    def __init__(self, initial_scale: float = -0.05) -> None:
        super().__init__()
        self.base_scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_scale * x[:, 4:6]
