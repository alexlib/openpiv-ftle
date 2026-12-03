"""3-Way Comparison Harness: Ground Truth vs OpenPIV+PIVPy Coarse Reference vs Hybrid Neural Operator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from .config import ScalingConfig


@dataclass
class BenchmarkMetrics:
    """Quantitative error metrics comparing a method against Analytical Ground Truth."""

    method_name: str
    vel_rmse: float
    vel_rel_l2: float
    wss_rel_error: float | None = None
    ftle_rmse: float | None = None
    lcs_top_decile_iou: float | None = None


class CoarsePIVDiagnostics:
    """Coarse-grid reference diagnostics from an OpenPIV + PIVPy xarray.Dataset."""

    def __init__(self, ds: xr.Dataset, scaling: ScalingConfig) -> None:
        self.ds = ds
        self.scaling = scaling
        # Convert PIVPy pixel displacement per frame -> physical m/s
        px_to_ms = 1.0 / (scaling.pixels_per_meter * scaling.dt_phys)

        x_px = ds["x"].values
        y_px = ds["y"].values
        # Ensure ascending y for RegularGridInterpolator
        u_vals = np.nan_to_num(ds["u"].isel(t=0).values * px_to_ms, nan=0.0)
        v_vals = np.nan_to_num(ds["v"].isel(t=0).values * px_to_ms, nan=0.0)
        if y_px[0] > y_px[-1]:
            y_px = y_px[::-1]
            u_vals = u_vals[::-1, :]
            v_vals = v_vals[::-1, :]

        # Map pixel axes to physical meters [-l_ref, l_ref]
        self.x_m = (x_px / max(scaling.image_width - 1, 1) * 2.0 - 1.0) * scaling.l_ref
        self.y_m = (y_px / max(scaling.image_height - 1, 1) * 2.0 - 1.0) * scaling.l_ref
        self.u_grid = u_vals
        self.v_grid = v_vals

        self.interp_u = RegularGridInterpolator(
            (self.y_m, self.x_m), u_vals, bounds_error=False, fill_value=0.0
        )
        self.interp_v = RegularGridInterpolator(
            (self.y_m, self.x_m), v_vals, bounds_error=False, fill_value=0.0
        )

    def velocity_at(self, x_m: np.ndarray, y_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.stack([y_m.ravel(), x_m.ravel()], axis=-1)
        u = self.interp_u(pts).reshape(x_m.shape)
        v = self.interp_v(pts).reshape(x_m.shape)
        return u, v

    def compute_wss_finite_diff(
        self,
        wall_x_m: np.ndarray,
        wall_y_m: np.ndarray,
        normal_x: np.ndarray,
        normal_y: np.ndarray,
        step_m: float | None = None,
    ) -> np.ndarray:
        """Estimate WSS = mu * (u_t(wall + h*n) - 0) / h from coarse gridded velocity."""
        if step_m is None:
            step_m = float(np.mean(np.diff(self.y_m)))
        probe_x = wall_x_m + step_m * normal_x
        probe_y = wall_y_m + step_m * normal_y
        u_p, v_p = self.velocity_at(probe_x, probe_y)
        tx, ty = -normal_y, normal_x
        u_tan = u_p * tx + v_p * ty
        return self.scaling.mu * (u_tan / max(step_m, 1e-12))

    def compute_ftle_gridded(
        self,
        x0_m: np.ndarray,
        y0_m: np.ndarray,
        t_start: float,
        t_end: float,
        dt: float = 0.05,
        delta: float = 1e-4,
    ) -> np.ndarray:
        """Compute FTLE via RK4 advection on the interpolated coarse PIV grid + finite diff."""
        pts = np.stack([x0_m.ravel(), y0_m.ravel()], axis=-1)
        offsets = np.array([[delta, 0.0], [-delta, 0.0], [0.0, delta], [0.0, -delta]])
        pos = pts[None, :, :] + offsets[:, None, :]

        num_steps = max(1, int(round(abs(t_end - t_start) / abs(dt))))
        step_dt = (t_end - t_start) / num_steps

        for _ in range(num_steps):
            k1x, k1y = self.velocity_at(pos[..., 0], pos[..., 1])
            k1 = np.stack([k1x, k1y], axis=-1)
            p2 = pos + 0.5 * step_dt * k1
            k2x, k2y = self.velocity_at(p2[..., 0], p2[..., 1])
            k2 = np.stack([k2x, k2y], axis=-1)
            p3 = pos + 0.5 * step_dt * k2
            k3x, k3y = self.velocity_at(p3[..., 0], p3[..., 1])
            k3 = np.stack([k3x, k3y], axis=-1)
            p4 = pos + step_dt * k3
            k4x, k4y = self.velocity_at(p4[..., 0], p4[..., 1])
            k4 = np.stack([k4x, k4y], axis=-1)
            pos = pos + (step_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        dx = (pos[0] - pos[1]) / (2.0 * delta)
        dy = (pos[2] - pos[3]) / (2.0 * delta)
        jac = np.stack([dx, dy], axis=-1)
        cauchy = np.einsum("nji,njk->nik", jac, jac)
        eigs = np.linalg.eigvalsh(cauchy)[:, -1]
        t_abs = abs(t_end - t_start)
        ftle = (1.0 / (2.0 * max(t_abs, 1e-12))) * np.log(np.maximum(eigs, 1e-12))
        return ftle.reshape(x0_m.shape)


def evaluate_velocity_metrics(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_true: np.ndarray,
    v_true: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute (RMSE, relative_L2) between predicted and ground-truth velocity fields."""
    if mask is not None:
        sel = mask > 0.5
        du = u_pred[sel] - u_true[sel]
        dv = v_pred[sel] - v_true[sel]
        ut = u_true[sel]
        vt = v_true[sel]
    else:
        du = u_pred - u_true
        dv = v_pred - v_true
        ut = u_true
        vt = v_true

    err_sq = du ** 2 + dv ** 2
    true_sq = ut ** 2 + vt ** 2
    rmse = float(np.sqrt(np.mean(err_sq)))
    rel_l2 = float(np.sqrt(np.sum(err_sq)) / max(np.sqrt(np.sum(true_sq)), 1e-12))
    return rmse, rel_l2


def evaluate_lcs_iou(ftle_pred: np.ndarray, ftle_true: np.ndarray, quantile: float = 0.9) -> float:
    """Compute Intersection-over-Union of top-decile FTLE ridges (LCS)."""
    thresh_p = np.quantile(ftle_pred, quantile)
    thresh_t = np.quantile(ftle_true, quantile)
    ridge_p = ftle_pred >= thresh_p
    ridge_t = ftle_true >= thresh_t
    inter = np.logical_and(ridge_p, ridge_t).sum()
    union = np.logical_or(ridge_p, ridge_t).sum()
    return float(inter / max(union, 1))
