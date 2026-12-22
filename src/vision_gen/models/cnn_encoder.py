from __future__ import annotations

import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    """Residual convolutional block optimized for cuDNN fused kernels."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class SpatialCNNEncoder(nn.Module):
    """
    Hierarchical CNN encoder producing dense spatial feature grids (B, H'*W', encoder_dim)
    for spatial attention along with global visual representations.
    """

    def __init__(self, encoder_dim: int = 128, grid_size: int = 7) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResidualConvBlock(32, 64, stride=2)
        self.stage2 = ResidualConvBlock(64, 128, stride=2)
        self.stage3 = ResidualConvBlock(128, encoder_dim, stride=1)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        self.norm = nn.LayerNorm(encoder_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 3, H, W) -> feature_grid: (B, grid_size*grid_size, encoder_dim)
        x = self.stem(images)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.adaptive_pool(x)
        bsz, ch, gh, gw = x.shape
        grid = x.permute(0, 2, 3, 1).reshape(bsz, gh * gw, ch)
        return self.norm(grid)
