"""Unsupervised photometric and physics-informed losses (divergence, no-slip, vorticity)."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from .config import ScalingConfig
from .sdf import GridSDF, phys_to_grid_sample


def charbonnier_loss(diff: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Smooth robust L1-like Charbonnier penalty."""
    return torch.sqrt(diff * diff + eps * eps)


def sample_fluid_points(
    sdf_model: GridSDF,
    num_points: int,
    glare_buffer: float,
    device: torch.device,
    bound: float = 0.92,
) -> torch.Tensor:
    """Uniformly sample 2D physical coordinates in [-bound, bound]^2 outside solid & glare buffer."""
    collected: list[torch.Tensor] = []
    remaining = num_points
    for _ in range(10):
        cand = torch.empty((max(remaining * 2, 256), 2), device=device).uniform_(-bound, bound)
        with torch.no_grad():
            phi = sdf_model(cand).squeeze(-1)
        valid = cand[phi > glare_buffer]
        if valid.shape[0] > 0:
            collected.append(valid[:remaining])
            remaining -= min(valid.shape[0], remaining)
        if remaining <= 0:
            break
    if not collected:
        return torch.empty((num_points, 2), device=device).uniform_(-1.0, 1.0)
    out = torch.cat(collected, dim=0)
    if out.shape[0] < num_points:
        pad = out[torch.randint(0, out.shape[0], (num_points - out.shape[0],), device=device)]
        out = torch.cat([out, pad], dim=0)
    return out[:num_points]


def sample_wall_and_band_points(
    sdf_model: GridSDF,
    num_points: int,
    band_width: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project random coordinates onto phi=0 (wall) and 0 < phi < band_width (glare gap)."""
    xy = torch.empty((num_points, 2), device=device).uniform_(-1.0, 1.0)
    for _ in range(3):
        phi = sdf_model(xy)
        n = sdf_model.get_normal(xy)
        xy = (xy - phi * n).clamp(-1.0, 1.0)

    xy_wall = xy.detach()
    n_wall = sdf_model.get_normal(xy_wall).detach()
    d = torch.empty((num_points, 1), device=device).uniform_(1e-4, band_width)
    xy_band = (xy_wall + d * n_wall).clamp(-1.0, 1.0).detach()

    t_rand = torch.empty((num_points, 1), device=device).uniform_(-1.0, 1.0)
    return torch.cat([xy_wall, t_rand], dim=-1), torch.cat([xy_band, t_rand], dim=-1)


def photometric_warping_loss(
    model: torch.nn.Module,
    z: torch.Tensor,
    frame_a: torch.Tensor,
    frame_b_warped: torch.Tensor,
    sdf_model: GridSDF,
    scaling: ScalingConfig,
    num_points: int = 2048,
    glare_buffer: float = 0.03,
    t_val: float = 0.0,
) -> torch.Tensor:
    """Masked Charbonnier photometric warping loss in the fluid domain.

    frame_a, frame_b_warped: [1, 1, H, W] normalized to [0, 1].
    """
    device = frame_a.device
    # Oversample and prioritize active particle pixels (above median intensity) for strong gradients
    xy_cand = sample_fluid_points(sdf_model, num_points * 3, glare_buffer, device)
    gs_cand = phys_to_grid_sample(xy_cand).view(1, -1, 1, 2)
    with torch.no_grad():
        ia_cand = F.grid_sample(frame_a, gs_cand, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        thresh = torch.quantile(ia_cand, 0.5)
        active = xy_cand[ia_cand >= thresh]
    xy = active[:num_points] if active.shape[0] >= num_points else xy_cand[:num_points]

    t_col = torch.full((xy.shape[0], 1), t_val, device=device)
    xyt = torch.cat([xy, t_col], dim=-1)

    duv = model(xyt, z)  # dimensionless residual velocity [N, 2]
    sx, sy = scaling.vel_dimless_to_norm_shift()
    shift_norm = torch.stack([duv[:, 0] * sx, duv[:, 1] * sy], dim=-1)

    gs_a = phys_to_grid_sample(xy).view(1, -1, 1, 2)
    gs_b = phys_to_grid_sample(xy + shift_norm).view(1, -1, 1, 2)

    ia = F.grid_sample(frame_a, gs_a, mode="bicubic", padding_mode="border", align_corners=True)
    ib = F.grid_sample(
        frame_b_warped, gs_b, mode="bicubic", padding_mode="border", align_corners=True
    )
    return charbonnier_loss(ia - ib).mean()


def no_slip_wall_loss(
    model: torch.nn.Module,
    z: torch.Tensor,
    xyt_wall: torch.Tensor,
    coarse_vel_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Enforce total velocity u_total = u_coarse + u_theta = 0 on the wall phi=0."""
    vel_res = model(xyt_wall, z)
    if coarse_vel_fn is not None:
        with torch.no_grad():
            vel_coarse = coarse_vel_fn(xyt_wall[:, :2])
        vel_total = vel_res + vel_coarse
    else:
        vel_total = vel_res
    return torch.mean(vel_total * vel_total)


def vorticity_transport_loss(
    model: torch.nn.Module,
    z: torch.Tensor,
    xyt_band: torch.Tensor,
    reynolds_number: float,
    coarse_vel_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pressure-free 2D Navier-Stokes vorticity transport & divergence loss."""
    xyt = xyt_band.detach().clone().requires_grad_(True)
    vel = model(xyt, z)
    if coarse_vel_fn is not None:
        vel = vel + coarse_vel_fn(xyt[:, :2])

    u, v = vel[:, 0:1], vel[:, 1:2]

    grads_u = torch.autograd.grad(u.sum(), xyt, create_graph=True)[0]
    grads_v = torch.autograd.grad(v.sum(), xyt, create_graph=True)[0]
    du_dx, du_dy = grads_u[:, 0:1], grads_u[:, 1:2]
    dv_dx, dv_dy = grads_v[:, 0:1], grads_v[:, 1:2]

    loss_div = torch.mean((du_dx + dv_dy) ** 2)
    omega = dv_dx - du_dy

    grads_w = torch.autograd.grad(omega.sum(), xyt, create_graph=True)[0]
    dw_dx, dw_dy, dw_dt = grads_w[:, 0:1], grads_w[:, 1:2], grads_w[:, 2:3]
    d2w_dx2 = torch.autograd.grad(dw_dx.sum(), xyt, create_graph=True)[0][:, 0:1]
    d2w_dy2 = torch.autograd.grad(dw_dy.sum(), xyt, create_graph=True)[0][:, 1:2]

    res_ns = dw_dt + (u * dw_dx + v * dw_dy) - (1.0 / reynolds_number) * (d2w_dx2 + d2w_dy2)
    return torch.mean(res_ns * res_ns), loss_div
