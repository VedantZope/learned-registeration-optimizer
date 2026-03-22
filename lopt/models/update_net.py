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


class AdamNetLikeUpdateNet(nn.Module):
    """Residual updater anchored on the negative image gradient."""

    def __init__(
        self,
        hidden_channels: int = 16,
        out_channels: int = 2,
        spatial_dims: int = 2,
    ) -> None:
        super().__init__()
        self.residual_net = UpdateNet(
            in_channels=4,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            spatial_dims=spatial_dims,
        )
        final_layer = self.residual_net.net[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward_components(
        self,
        gradient: torch.Tensor,
        fixed: torch.Tensor,
        moved: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = self.residual_net(torch.cat([fixed, moved, gradient], dim=1))
        update = -gradient + residual
        return -gradient, residual, update

    def forward(
        self,
        gradient: torch.Tensor,
        fixed: torch.Tensor,
        moved: torch.Tensor,
    ) -> torch.Tensor:
        _, _, update = self.forward_components(gradient, fixed, moved)
        return update
