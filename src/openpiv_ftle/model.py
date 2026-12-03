"""Spatio-Temporal Hybrid Neural Operator (FNO2d branch + smooth GELU coordinate trunk)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierFeatureEncoding(nn.Module):
    """C-infinity smooth multi-scale sin/cos encoding for continuous (x, y, t) coordinates."""

    def __init__(self, in_dim: int = 3, num_frequencies: int = 4) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_frequencies = num_frequencies
        freqs = (2.0 ** torch.arange(num_frequencies, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs)

    @property
    def out_dim(self) -> int:
        return self.in_dim * (1 + 2 * self.num_frequencies)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_dim]
        proj = x.unsqueeze(-1) * self.freqs  # [..., in_dim, F]
        enc = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1).flatten(-2)
        return torch.cat([x, enc], dim=-1)


class SpectralConv2d(nn.Module):
    """2D Fourier Neural Operator spectral convolution layer."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int = 12, modes2: int = 12) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        out_ft = torch.zeros(
            B,
            self.out_channels,
            H,
            W // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        if m1 > 0 and m2 > 0:
            out_ft[:, :, :m1, :m2] = self._compl_mul2d(
                x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2]
            )
            out_ft[:, :, -m1:, :m2] = self._compl_mul2d(
                x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2]
            )

        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FNOBlock2d(nn.Module):
    """Single FNO2d residual block with spectral convolution + 1x1 spatial bypass."""

    def __init__(self, width: int, modes: int = 12) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1=modes, modes2=modes)
        self.bypass = nn.Conv2d(width, width, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.spectral(x) + self.bypass(x))


class SpatioTemporalPIVOperator(nn.Module):
    """Hybrid Neural Operator u_theta(x, y, t; z) with FNO2d branch and C-infinity GELU trunk."""

    def __init__(
        self,
        in_frames: int = 3,
        latent_dim: int = 128,
        fno_width: int = 32,
        fno_modes: int = 12,
        trunk_hidden_dim: int = 128,
        trunk_layers: int = 4,
    ) -> None:
        super().__init__()
        self.in_frames = in_frames
        self.latent_dim = latent_dim

        self.branch = nn.Sequential(
            nn.Conv2d(in_frames, fno_width, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            FNOBlock2d(fno_width, modes=fno_modes),
            nn.Conv2d(fno_width, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.fourier = FourierFeatureEncoding(in_dim=3, num_frequencies=4)
        layers: list[nn.Module] = [nn.Linear(self.fourier.out_dim, trunk_hidden_dim), nn.GELU()]
        for _ in range(max(trunk_layers - 2, 0)):
            layers.extend([nn.Linear(trunk_hidden_dim, trunk_hidden_dim), nn.GELU()])
        layers.append(nn.Linear(trunk_hidden_dim, latent_dim))
        self.trunk = nn.Sequential(*layers)

        self.head = nn.Linear(latent_dim, 2)
        # Initialize residual head to zero so u_total starts at the coarse OpenPIV baseline
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def encode_frames(self, image_burst: torch.Tensor) -> torch.Tensor:
        """Encode image burst [B, in_frames, H, W] into latent vector [B, latent_dim]."""
        return self.branch(image_burst)

    def forward(self, xyt: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate dimensionless velocity residual (du, dv) at continuous (x, y, t).

        xyt: [N, 3] or [B, N, 3] in [-1, 1]^3
        z:   [1, latent_dim] or [B, latent_dim]
        """
        trunk_feat = self.trunk(self.fourier(xyt))
        if xyt.ndim == 3 and z.ndim == 2:
            z = z.unsqueeze(1)
        return self.head(trunk_feat * z)
