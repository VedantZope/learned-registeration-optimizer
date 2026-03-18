from __future__ import annotations

import torch
from torch import nn


class UpdateNet(nn.Module):
    """Minimal placeholder learned optimizer network.

    The first real version should stay small and local. This placeholder exists
    only to establish the package surface and expected tensor flow.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 16, out_channels: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
