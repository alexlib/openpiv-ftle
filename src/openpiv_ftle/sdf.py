"""Signed Distance Function (SDF) utilities and differentiable GridSDF module."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter


def phys_to_grid_sample(xy: torch.Tensor) -> torch.Tensor:
    """Convert right-handed physical [-1, 1]^2 coords (x right, y up)
    to PyTorch grid_sample coords (x right, y down).
    """
    return torch.stack([xy[..., 0], -xy[..., 1]], dim=-1)


def compute_sdf_from_mask(
    fluid_mask_np: np.ndarray,
    domain_scale: float = 1.0,
    smooth_sigma: float = 1.0,
) -> torch.Tensor:
    """Convert a binary mask (1 = fluid, 0 = solid obstacle) into a smooth SDF grid.

    Returns a tensor of shape [1, 1, H, W] where:
        phi > 0 in fluid | phi == 0 on wall | phi < 0 inside solid.
    """
    mask = (np.asarray(fluid_mask_np) > 0).astype(np.float64)
    if np.all(mask > 0.5):
        # Pure fluid domain with no solid obstacles: phi > 0 everywhere
        return torch.ones((1, 1, mask.shape[0], mask.shape[1]), dtype=torch.float32)
    if np.all(mask <= 0.5):
        return -torch.ones((1, 1, mask.shape[0], mask.shape[1]), dtype=torch.float32)

    dist_fluid = distance_transform_edt(mask)
    dist_solid = distance_transform_edt(1.0 - mask)
    phi_px = dist_fluid - dist_solid
    if smooth_sigma > 0:
        phi_px = gaussian_filter(phi_px, sigma=smooth_sigma)
    ref_len = max(mask.shape[0], mask.shape[1]) / (2.0 * domain_scale)
    phi_norm = phi_px / max(ref_len, 1.0)
    return torch.tensor(phi_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


class GridSDF(nn.Module):
    """Differentiable bicubic SDF wrapper for arbitrary experimental wall masks."""

    def __init__(self, phi_grid: torch.Tensor) -> None:
        super().__init__()
        if phi_grid.ndim == 2:
            phi_grid = phi_grid.unsqueeze(0).unsqueeze(0)
        elif phi_grid.ndim == 3:
            phi_grid = phi_grid.unsqueeze(0)
        self.register_buffer("phi_grid", phi_grid.float())

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """Query SDF values at physical coordinates xy: [N, 2] in [-1, 1]."""
        gs_xy = phys_to_grid_sample(xy)
        grid = gs_xy.view(1, -1, 1, 2)
        phi = F.grid_sample(
            self.phi_grid,
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=True,
        )
        return phi.view(-1, 1)

    def get_normal(self, xy: torch.Tensor) -> torch.Tensor:
        """Compute unit outward normal (pointing into fluid) at xy: [N, 2]."""
        xy_req = xy.detach().clone().requires_grad_(True)
        phi = self.forward(xy_req)
        grad_phi = torch.autograd.grad(phi.sum(), xy_req, create_graph=True)[0]
        return grad_phi / (torch.norm(grad_phi, dim=-1, keepdim=True) + 1e-12)
