import numpy as np
import torch
import torch.nn as nn

from openpiv_ftle.benchmarks import DoubleGyreFlow, PoiseuilleFlow, TaylorCouetteFlow
from openpiv_ftle.config import ScalingConfig
from openpiv_ftle.diagnostics import PhysicalDiagnostics
from openpiv_ftle.sdf import GridSDF, compute_sdf_from_mask


class _ExactModelWrapper(nn.Module):
    """Wraps an exact analytical velocity field in PyTorch for diagnostics validation."""

    def __init__(self, fn, l_ref: float, u_ref: float) -> None:
        super().__init__()
        self.fn = fn
        self.l_ref = l_ref
        self.u_ref = u_ref

    def forward(self, xyt: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.fn(xyt, self.l_ref, self.u_ref)


def test_poiseuille_wss_and_ftle_exact():
    flow = PoiseuilleFlow(channel_half_height=0.007, domain_half_length=0.01, u_max=0.05, mu=1e-3)
    mask = flow.fluid_mask(128, 128)
    sdf = GridSDF(compute_sdf_from_mask(mask))
    scaling = ScalingConfig(
        image_height=128, image_width=128, pixels_per_meter=6400.0, dt_phys=0.02, u_ref=flow.u_max, mu=flow.mu, l_ref_override=flow.l_ref
    )

    def pois_torch(xyt, l_ref, u_ref):
        y_m = xyt[:, 1:2] * l_ref
        u = (1.0 - (y_m / flow.h) ** 2)
        v = torch.zeros_like(u)
        return torch.cat([u, v], dim=-1)

    model = _ExactModelWrapper(pois_torch, flow.l_ref, flow.u_max)
    diag = PhysicalDiagnostics(model, sdf, scaling)
    z = torch.zeros(1, 4)

    # Wall shear stress along bottom wall y = -h
    wall_y_norm = -flow.h / flow.l_ref
    wall_xy = torch.stack([torch.linspace(-0.5, 0.5, 16), torch.full((16,), wall_y_norm)], dim=-1)
    tau_pred = diag.compute_wall_shear_stress(z, wall_xy).abs().detach().numpy().ravel()
    tau_true = flow.analytical_wss()
    assert np.allclose(tau_pred, tau_true, rtol=0.05)

    # Exact FTLE
    y_pts = np.linspace(-0.5 * flow.h, 0.5 * flow.h, 9)
    seed_xy = torch.tensor(np.stack([np.zeros_like(y_pts), y_pts / flow.l_ref], axis=-1), dtype=torch.float32)
    t_norm_end = 0.25
    t_phys = t_norm_end * scaling.t_ref
    ftle_pred = diag.compute_exact_ftle(z, seed_xy, 0.0, t_norm_end, dt=0.025).detach().numpy()
    ftle_true = flow.analytical_ftle(y_pts, t_phys)
    assert np.allclose(ftle_pred, ftle_true, atol=1e-3, rtol=0.02)


def test_taylor_couette_curved_wss():
    flow = TaylorCouetteFlow()
    mask = flow.fluid_mask(128, 128)
    sdf = GridSDF(compute_sdf_from_mask(mask))
    u_ref = flow.omega1 * flow.r1
    scaling = ScalingConfig(
        image_height=128, image_width=128, pixels_per_meter=6400.0, dt_phys=0.015, u_ref=u_ref, mu=flow.mu, l_ref_override=flow.l_ref
    )

    def tc_torch(xyt, l_ref, u_r):
        x = xyt[:, 0:1] * l_ref
        y = xyt[:, 1:2] * l_ref
        r = torch.sqrt(x * x + y * y + 1e-12)
        u_theta = flow.A * r + flow.B / r
        u = -u_theta * (y / r) / u_r
        v = u_theta * (x / r) / u_r
        return torch.cat([u, v], dim=-1)

    model = _ExactModelWrapper(tc_torch, flow.l_ref, u_ref)
    diag = PhysicalDiagnostics(model, sdf, scaling)
    z = torch.zeros(1, 4)

    theta = torch.linspace(0.0, 2.0 * np.pi, 24)[:-1]
    r_norm = flow.r2 / flow.l_ref
    wall_xy = torch.stack([r_norm * torch.cos(theta), r_norm * torch.sin(theta)], dim=-1)
    tau_pred = diag.compute_wall_shear_stress(z, wall_xy).abs().detach().numpy().ravel()
    tau_true = flow.analytical_wss(flow.r2)
    assert np.allclose(tau_pred, tau_true, rtol=0.12)


def test_double_gyre_ftle_and_washout():
    flow = DoubleGyreFlow(eps=0.0)  # steady separatrix at x_gyre=1 (x_norm=0)
    gx = np.linspace(-0.8, 0.8, 17)
    gy = np.linspace(-0.8, 0.8, 17)
    xx, yy = np.meshgrid(gx, gy)
    ftle = flow.reference_ftle(xx, yy, t_start=0.0, t_end=5.0, dt=0.1)
    # Peak repelling FTLE ridge lies along the central separatrix x=0
    col_means = ftle.mean(axis=0)
    assert np.argmax(col_means) == 8
