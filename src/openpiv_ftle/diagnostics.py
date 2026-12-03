"""Mesh-free analytical diagnostics: Autograd WSS, bounded RK4, Exact FTLE, Washout Time."""

from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from .config import ScalingConfig
from .sdf import GridSDF


class PhysicalDiagnostics:
    """Extracts physical fluid mechanics diagnostics from a continuous velocity model."""

    def __init__(
        self,
        model: torch.nn.Module,
        sdf_model: GridSDF,
        scaling: ScalingConfig | None = None,
        mu: float = 1e-3,
        u_ref: float = 1.0,
        l_ref: float = 1.0,
        coarse_vel_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.model = model
        self.sdf = sdf_model
        if scaling is not None:
            self.mu = scaling.mu
            self.u_ref = scaling.u_ref
            self.l_ref = scaling.l_ref
        else:
            self.mu = mu
            self.u_ref = u_ref
            self.l_ref = l_ref
        self.coarse_vel_fn = coarse_vel_fn

    def total_velocity_dimless(self, z: torch.Tensor, xyt: torch.Tensor) -> torch.Tensor:
        """Evaluate dimensionless total velocity (coarse + neural residual)."""
        vel = self.model(xyt, z)
        if self.coarse_vel_fn is not None:
            vel = vel + self.coarse_vel_fn(xyt[:, :2])
        return vel

    def compute_wall_shear_stress(
        self,
        z: torch.Tensor,
        wall_xy: torch.Tensor,
        t_val: float = 0.0,
    ) -> torch.Tensor:
        """Compute exact Wall Shear Stress tau_w = mu * (du_t / dn) in Pascals along curved walls."""
        n_pts = wall_xy.shape[0]
        t_col = torch.full((n_pts, 1), t_val, device=wall_xy.device, dtype=wall_xy.dtype)
        xyt = torch.cat([wall_xy, t_col], dim=-1).detach().requires_grad_(True)

        vel_phys = self.total_velocity_dimless(z, xyt) * self.u_ref
        u, v = vel_phys[:, 0:1], vel_phys[:, 1:2]

        grad_u = torch.autograd.grad(u.sum(), xyt, create_graph=False, retain_graph=True)[0][:, :2]
        grad_v = torch.autograd.grad(v.sum(), xyt, create_graph=False)[0][:, :2]
        grad_u = grad_u / self.l_ref
        grad_v = grad_v / self.l_ref

        n = self.sdf.get_normal(wall_xy)
        nx, ny = n[:, 0:1], n[:, 1:2]
        tx, ty = -ny, nx

        du_dn = grad_u[:, 0:1] * nx + grad_u[:, 1:2] * ny
        dv_dn = grad_v[:, 0:1] * nx + grad_v[:, 1:2] * ny
        dut_dn = du_dn * tx + dv_dn * ty

        return self.mu * dut_dn

    def integrate_rk4_bounded(
        self,
        z: torch.Tensor,
        init_xy: torch.Tensor,
        t_start: float,
        t_end: float,
        dt: float,
        enable_grad: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched RK4 pathline integrator with differentiable SDF wall-penetration guard.

        Supports forward (t_end > t_start, dt > 0) and backward (t_end < t_start, dt < 0)
        integration.
        """
        pos0 = init_xy.detach().clone().requires_grad_(enable_grad)
        pos = pos0
        t = float(t_start)
        num_steps = max(1, int(round(abs(t_end - t_start) / abs(dt))))
        step_dt = (t_end - t_start) / num_steps
        paths = [pos]

        def get_vel(xy: torch.Tensor, curr_t: float) -> torch.Tensor:
            t_col = torch.full((xy.shape[0], 1), curr_t, device=xy.device, dtype=xy.dtype)
            return self.total_velocity_dimless(z, torch.cat([xy, t_col], dim=-1))

        for _ in range(num_steps):
            k1 = get_vel(pos, t)
            k2 = get_vel(pos + 0.5 * step_dt * k1, t + 0.5 * step_dt)
            k3 = get_vel(pos + 0.5 * step_dt * k2, t + 0.5 * step_dt)
            k4 = get_vel(pos + step_dt * k3, t + step_dt)
            pos = pos + (step_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += step_dt

            phi = self.sdf(pos)
            penetration = F.relu(-phi)
            if torch.any(penetration > 0):
                pos = pos + (penetration + 1e-5) * self.sdf.get_normal(pos)
            paths.append(pos)

        return torch.stack(paths, dim=0), pos0

    def compute_exact_ftle(
        self,
        z: torch.Tensor,
        seed_xy: torch.Tensor,
        t_start: float,
        t_end: float,
        dt: float,
    ) -> torch.Tensor:
        """Compute Finite-Time Lyapunov Exponents (FTLE) via autograd through RK4."""
        paths, pos0 = self.integrate_rk4_bounded(z, seed_xy, t_start, t_end, dt, enable_grad=True)
        pos_end = paths[-1]

        grad_x = torch.autograd.grad(pos_end[:, 0].sum(), pos0, retain_graph=True)[0]
        grad_y = torch.autograd.grad(pos_end[:, 1].sum(), pos0)[0]
        jac = torch.stack([grad_x, grad_y], dim=1)  # [N, 2, 2]

        cauchy_green = torch.bmm(jac.transpose(1, 2), jac)
        max_eig = torch.linalg.eigvalsh(cauchy_green)[:, -1]
        t_phys = abs(t_end - t_start) * (self.l_ref / self.u_ref)
        return (1.0 / (2.0 * max(t_phys, 1e-12))) * torch.log(torch.clamp(max_eig, min=1e-12))

    @torch.no_grad()
    def compute_residence_washout_time(
        self,
        z_sequence: Sequence[torch.Tensor],
        seed_xy: torch.Tensor,
        roi_bounds: tuple[float, float, float, float],
        dt_norm: float,
        dt_phys: float,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Track virtual fluid parcels across sliding time windows for Residence / Washout Time.

        Returns (residence_time_sec, active_mask, washout_fraction_curve).
        """
        n_pts = seed_xy.shape[0]
        device = seed_xy.device
        pos = seed_xy.clone()
        residence_time = torch.zeros(n_pts, device=device, dtype=seed_xy.dtype)
        active_mask = torch.ones(n_pts, dtype=torch.bool, device=device)
        x_min, x_max, y_min, y_max = roi_bounds
        washout_curve: list[float] = [1.0]

        for z in z_sequence:
            paths, _ = self.integrate_rk4_bounded(
                z, pos, t_start=-1.0, t_end=1.0, dt=dt_norm, enable_grad=False
            )
            for step_pos in paths[1:]:
                inside = (
                    (step_pos[:, 0] >= x_min)
                    & (step_pos[:, 0] <= x_max)
                    & (step_pos[:, 1] >= y_min)
                    & (step_pos[:, 1] <= y_max)
                )
                still_in = active_mask & inside
                residence_time[still_in] += dt_phys
                active_mask = still_in
                washout_curve.append(float(active_mask.float().mean()))

            pos = paths[-1]
            if not torch.any(active_mask):
                break

        return residence_time, active_mask, washout_curve
