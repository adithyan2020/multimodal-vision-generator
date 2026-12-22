from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcitation(nn.Module):
    """Channel-wise Squeeze-and-Excitation recalibration block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=(2, 3), keepdim=True)
        scale = torch.sigmoid(self.fc2(self.act(self.fc1(scale))))
        return x * scale


class ResidualSEBlock(nn.Module):
    """cuDNN-optimized residual convolutional block with optional Squeeze-and-Excitation."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SqueezeExcitation(out_ch) if use_se else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.shortcut(x))


def build_2d_sinusoidal_pos_embed(grid_size: int, dim: int) -> torch.Tensor:
    """Deterministic 2D sinusoidal spatial positional encoding (1, grid_size^2, dim)."""
    if dim % 4 != 0:
        raise ValueError(f"encoder_dim ({dim}) must be divisible by 4 for 2D positional encoding")
    half = dim // 2
    quarter = dim // 4
    omega = torch.exp(torch.arange(quarter, dtype=torch.float32) * -(math.log(10000.0) / quarter))

    coords = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    y_angles = yy.reshape(-1, 1) * omega.unsqueeze(0)
    x_angles = xx.reshape(-1, 1) * omega.unsqueeze(0)

    pos = torch.cat(
        [torch.sin(y_angles), torch.cos(y_angles), torch.sin(x_angles), torch.cos(x_angles)],
        dim=-1,
    )
    assert pos.shape == (grid_size * grid_size, half * 2)
    return pos.unsqueeze(0)


class MultiScaleSpatialCNNEncoder(nn.Module):
    """
    Hierarchical CNN encoder with Squeeze-and-Excitation blocks, Feature Pyramid
    multi-scale fusion (C2 + C3), and 2D sinusoidal positional embeddings.

    Outputs:
      - spatial_grid: (B, grid_size*grid_size, encoder_dim) for spatial cross-attention
      - global_feat:  (B, encoder_dim) pooled scene representation
    """

    def __init__(
        self,
        encoder_dim: int = 128,
        grid_size: int = 7,
        use_se_fpn: bool = True,
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.grid_size = grid_size
        self.use_se_fpn = use_se_fpn

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResidualSEBlock(32, 64, stride=2, use_se=use_se_fpn)
        self.stage2 = ResidualSEBlock(64, 128, stride=2, use_se=use_se_fpn)
        self.stage3 = ResidualSEBlock(128, encoder_dim, stride=1, use_se=use_se_fpn)

        if use_se_fpn:
            self.fpn_lat_s1 = nn.Conv2d(64, encoder_dim, kernel_size=1, bias=False)
            self.fpn_lat_s2 = nn.Conv2d(128, encoder_dim, kernel_size=1, bias=False)
            self.fpn_fuse = nn.Sequential(
                nn.Conv2d(encoder_dim, encoder_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(encoder_dim),
                nn.SiLU(inplace=True),
            )
            self.register_buffer(
                "pos_embed",
                build_2d_sinusoidal_pos_embed(grid_size, encoder_dim),
                persistent=False,
            )
        else:
            self.fpn_lat_s1 = None
            self.fpn_lat_s2 = None
            self.fpn_fuse = None
            self.pos_embed = None

        self.adaptive_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        self.norm = nn.LayerNorm(encoder_dim)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(images)
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)

        if self.use_se_fpn and self.fpn_lat_s1 is not None and self.fpn_lat_s2 is not None and self.fpn_fuse is not None:
            p3 = F.adaptive_avg_pool2d(c3, (self.grid_size, self.grid_size))
            p2 = F.adaptive_avg_pool2d(self.fpn_lat_s2(c2), (self.grid_size, self.grid_size))
            p1 = F.adaptive_avg_pool2d(self.fpn_lat_s1(c1), (self.grid_size, self.grid_size))
            fused = self.fpn_fuse(p3 + 0.5 * p2 + 0.25 * p1)
        else:
            fused = self.adaptive_pool(c3)

        bsz, ch, gh, gw = fused.shape
        grid = fused.permute(0, 2, 3, 1).reshape(bsz, gh * gw, ch)
        if self.pos_embed is not None:
            grid = grid + self.pos_embed.to(dtype=grid.dtype)
        grid = self.norm(grid)

        # Combine average and max pooled visual descriptors
        global_feat = 0.5 * (grid.mean(dim=1) + grid.max(dim=1).values)
        return grid, global_feat
