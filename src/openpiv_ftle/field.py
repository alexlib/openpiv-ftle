"""Continuous neural velocity field u(x, y, t) for single-experiment assimilation.

Conventions (all dimensionless):
    x_hat = x / L_ref,  y_hat = y / L_ref   (right-handed, y up, [-1, 1] spans the image)
    t_hat = t * U_ref / L_ref                (convective time)
    u_hat = u / U_ref

The network represents the FULL velocity, not a residual on top of an interpolated
PIV field. The coarse PIV result enters only through data terms (window-averaged
forward model) and initialisation, so every derivative used by the physics losses
and diagnostics is a derivative of one smooth function.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class VelocityField(nn.Module):
    """Fourier-feature GELU MLP: (x_hat, y_hat, t_hat) -> (u_hat, v_hat)."""

    def __init__(
        self,
        t_center: float = 0.0,
        t_halfspan: float = 1.0,
        hidden: int = 128,
        layers: int = 4,
        n_freq_space: int = 5,
        n_freq_time: int = 2,
    ) -> None:
        super().__init__()
        self.register_buffer("t_center", torch.tensor(float(t_center)))
        self.register_buffer("t_halfspan", torch.tensor(max(float(t_halfspan), 1e-6)))
        self.register_buffer("fs", math.pi * 2.0 ** torch.arange(n_freq_space, dtype=torch.float32))
        self.register_buffer("ft", math.pi * 2.0 ** torch.arange(n_freq_time, dtype=torch.float32) / 2.0)
        in_dim = 3 + 2 * 2 * n_freq_space + 2 * n_freq_time
        mods: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(max(layers - 2, 0)):
            mods += [nn.Linear(hidden, hidden), nn.GELU()]
        mods.append(nn.Linear(hidden, 2))
        self.net = nn.Sequential(*mods)

    def features(self, xyt: torch.Tensor) -> torch.Tensor:
        xy = xyt[..., :2]
        t_in = (xyt[..., 2:3] - self.t_center) / self.t_halfspan
        ps = (xy.unsqueeze(-1) * self.fs).flatten(-2)
        pt = t_in * self.ft
        return torch.cat(
            [xy, t_in, torch.sin(ps), torch.cos(ps), torch.sin(pt), torch.cos(pt)], dim=-1
        )

    def forward(self, xyt: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Signature-compatible with SpatioTemporalPIVOperator (z is ignored)."""
        return self.net(self.features(xyt))
