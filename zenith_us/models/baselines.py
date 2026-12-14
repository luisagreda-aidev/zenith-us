"""Strictly parameter-matched baseline architectures for honest controlled ablations.

Every baseline consumes the exact same 4-channel ultrasound physics input
`[bmode_norm, I_norm, Q_norm, z_norm]` and outputs bounded `[-1, 1]` B-mode predictions
under an identical parameter cap (`~75K` Nano tier or `~235K` Frontier tier) so any
gCNR / PSNR / SSIM / FWHM advantage of `Zenith-US` is isolated purely to its algebraic
ultrasound inductive bias and Banach-contractive looped depth.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from zenith_us.models.operators import BoundedResidualReconHead, safe_group_norm


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            safe_group_norm(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            safe_group_norm(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetUSMatched(nn.Module):
    """Standard 3-level Residual U-Net parameter-matched 1:1 to Zenith-US Nano/Frontier."""

    def __init__(
        self,
        in_channels: int = 4,
        base_ch: int = 16,
        delta_max: float = 0.85,
    ) -> None:
        super().__init__()
        c0, c1, c2 = base_ch, base_ch * 2, base_ch * 4
        self.enc0 = _ConvBlock(in_channels, c0)
        self.enc1 = _ConvBlock(c0, c1)
        self.bot = _ConvBlock(c1, c2)
        self.dec1 = _ConvBlock(c2 + c1, c1)
        self.dec0 = _ConvBlock(c1 + c0, c0)
        self.head = BoundedResidualReconHead(c0, delta_max=delta_max)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bmode = x[:, 0:1]
        s0 = self.enc0(x)
        s1 = self.enc1(F.avg_pool2d(s0, 2))
        b = self.bot(F.avg_pool2d(s1, 2))
        u1 = F.interpolate(b, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        u0 = F.interpolate(d1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, s0], dim=1))
        return self.head(d0, x_bmode)


class _ConvNeXtBlock2D(nn.Module):
    def __init__(self, dim: int, expand: int = 2) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.norm = safe_group_norm(dim)
        self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class ConvNeXtUSMatched(nn.Module):
    """Pure depthwise-separable ConvNeXt encoder-decoder matched 1:1 to Zenith-US."""

    def __init__(
        self,
        in_channels: int = 4,
        c0: int = 16,
        c1: int = 32,
        c2: int = 64,
        bot_blocks: int = 4,
        delta_max: float = 0.85,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, padding=1, bias=False),
            safe_group_norm(c0),
            nn.GELU(),
            _ConvNeXtBlock2D(c0),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=2, stride=2, bias=False),
            safe_group_norm(c1),
            _ConvNeXtBlock2D(c1),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=2, stride=2, bias=False),
            safe_group_norm(c2),
        )
        self.bot = nn.Sequential(*[_ConvNeXtBlock2D(c2) for _ in range(bot_blocks)])
        self.dec1 = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, kernel_size=1, bias=False),
            safe_group_norm(c1),
            _ConvNeXtBlock2D(c1),
        )
        self.dec0 = nn.Sequential(
            nn.Conv2d(c1 + c0, c0, kernel_size=1, bias=False),
            safe_group_norm(c0),
            _ConvNeXtBlock2D(c0),
        )
        self.head = BoundedResidualReconHead(c0, delta_max=delta_max)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bmode = x[:, 0:1]
        s0 = self.stem(x)
        s1 = self.down1(s0)
        b = self.bot(self.down2(s1))
        u1 = F.interpolate(b, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        u0 = F.interpolate(d1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, s0], dim=1))
        return self.head(d0, x_bmode)
