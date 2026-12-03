"""Benchmark of the corrected assimilation against OpenPIV and analytical truth."""

from __future__ import annotations

import time
from dataclasses import dataclass, field as dc_field

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

from .assim import AssimConfig, Frame, assimilate, pair_from_openpiv
from .benchmarks import DoubleGyreFlow, PoiseuilleFlow, SyntheticPIVGenerator, TaylorCouetteFlow
from .config import PreprocessConfig
from .diagnostics import PhysicalDiagnostics
from .preprocess import (
    compute_background,
    interpolate_coarse_to_pixels,
    run_openpiv_multipass,
    subtract_background,
)
from .sdf import GridSDF, compute_sdf_from_mask


@dataclass
class Case:
    name: str
    flow: object
    u_ref: float
    dt_phys: float
    pair_times: np.ndarray  # start time of each pair [s]
    ftle_T: float
    t_eval: float = 0.0


def make_case(name: str) -> Case:
    if name == "poiseuille":
        f = PoiseuilleFlow()
        return Case(name, f, f.u_max, 0.02, np.arange(4) * 0.02, ftle_T=0.1)
    if name == "taylor_couette":
        f = TaylorCouetteFlow()
        return Case(name, f, f.omega1 * f.r1, 0.015, np.arange(4) * 0.015, ftle_T=0.2)
    if name == "double_gyre":
        f = DoubleGyreFlow(eps=0.25)
        # pairs must span the FTLE window: FTLE needs u(x, t) over all of [0, T]
        return Case(name, f, f.A * np.pi, 0.08, np.linspace(0.0, 4.0, 11), ftle_T=4.0, t_eval=0.0)
    raise ValueError(name)


@dataclass
class Result:
    name: str
    metrics: dict = dc_field(default_factory=dict)
    seconds: float = 0.0


def _rel(a, b, sel):
    e = np.sqrt(np.sum((a[0][sel] - b[0][sel]) ** 2 + (a[1][sel] - b[1][sel]) ** 2))
    return float(e / max(np.sqrt(np.sum(b[0][sel] ** 2 + b[1][sel] ** 2)), 1e-12))


def _wall_points(case: Case, n: int = 400):
    f = case.flow
    if case.name == "poiseuille":
        x = np.linspace(-0.8, 0.8, n) * f.l_ref
        xy = np.concatenate([np.stack([x, np.full(n, f.h)], -1), np.stack([x, np.full(n, -f.h)], -1)])
        nrm = np.concatenate([np.tile([0.0, -1.0], (n, 1)), np.tile([0.0, 1.0], (n, 1))])
        tau = np.full(2 * n, f.analytical_wss())
        return xy, nrm, tau
    if case.name == "taylor_couette":
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        c = np.stack([np.cos(th), np.sin(th)], -1)
        xy = np.concatenate([f.r1 * c, f.r2 * c])
        nrm = np.concatenate([c, -c])
        tau = np.concatenate([np.full(n, f.analytical_wss(f.r1)), np.full(n, f.analytical_wss(f.r2))])
        return xy, nrm, tau
    return None


def run_case(name: str, size: int = 256, cfg: AssimConfig | None = None, verbose: bool = True,
             seed: int = 42, return_state: bool = False, wall: str = "mask"):
    """wall='mask': SDF from the binary pixel mask (what an experiment gives by default);
    wall='exact': SDF from the analytic geometry (sub-pixel wall localisation)."""
    t0 = time.time()
    case = make_case(name)
    flow, L, U = case.flow, case.flow.l_ref, case.u_ref
    T_ref = L / U
    frame = Frame(size, size)
    gen = SyntheticPIVGenerator(image_size=(size, size), density=0.03, glare_width_px=2.5,
                                noise_std=1.5, seed=seed)
    syn = _generate_at_times(gen, flow, case, U)  # independent pairs at case.pair_times
    mask = syn["mask"]
    bg = compute_background(syn["a"] + syn["b"], "min")
    A = [subtract_background(a, bg) for a in syn["a"]]
    B = [subtract_background(b, bg) for b in syn["b"]]
    pre = PreprocessConfig(windowsizes=(64, 32), overlap=(32, 16))
    static = (mask == 0) if np.any(mask == 0) else None

    pairs, coarse_dense = [], []
    for a, b, tk in zip(A, B, case.pair_times):
        try:
            x, y, u, v, chc = run_openpiv_multipass(a, b, pre, static_mask=static)
        except ValueError:
            x, y, u, v, chc = run_openpiv_multipass(a, b, pre, static_mask=None)
        t_mid_hat = (tk + 0.5 * case.dt_phys) / T_ref
        pairs.append(pair_from_openpiv(frame, a, b, t_mid_hat, x, y, u, v, chc, pre.windowsizes[-1]))
        ud, vd = interpolate_coarse_to_pixels((size, size), x, y, u, v)
        coarse_dense.append((ud / frame.s / (case.dt_phys / T_ref), vd / frame.s / (case.dt_phys / T_ref)))

    if wall == "exact" and static is not None:
        cc, rr = np.meshgrid(np.arange(size, dtype=float), np.arange(size, dtype=float))
        xg, yg = frame.px_to_hat(cc, rr)
        if name == "poiseuille":
            phi = flow.h / L - np.abs(yg)
        else:
            rg = np.hypot(xg, yg)
            phi = np.minimum(rg - flow.r1 / L, flow.r2 / L - rg)
        sdf = GridSDF(torch.tensor(phi, dtype=torch.float32)[None, None])
    else:
        sdf = GridSDF(compute_sdf_from_mask(mask, smooth_sigma=1.0) * (size / 2) / frame.s)
    dt_hat = case.dt_phys / T_ref
    nu = 1e-3 / 1000.0
    re = U * L / nu
    if name == "double_gyre":
        re = 1e9  # kinematic model, not a viscous NS solution: inviscid transport only
    cfg = cfg or AssimConfig()
    if name == "double_gyre":
        cfg.lam_ns = 0.0  # double gyre with eps>0 is not an Euler/NS solution
    wall_vel = _wall_velocity_fn(case)
    field, hist = assimilate(pairs, frame, sdf, dt_hat, re, cfg, wall_velocity=wall_vel)

    # ---------------- evaluation on a pixel-aligned grid
    t_eval = case.t_eval if name == "double_gyre" else case.pair_times[0] + 0.5 * case.dt_phys
    k_eval = int(np.argmin(np.abs(case.pair_times + 0.5 * case.dt_phys - t_eval)))
    step = 4
    rows = np.arange(0, size, step)
    cols = np.arange(0, size, step)
    C, R = np.meshgrid(cols, rows)
    xh, yh = frame.px_to_hat(C.astype(float), R.astype(float))
    fluid = mask[R, C] > 0.5
    dist_px = distance_transform_edt(mask)[R, C]
    inner = fluid & (np.abs(xh) < 0.85) & (np.abs(yh) < 0.85)
    near = inner & (dist_px <= pre.windowsizes[-1]) if static is not None else None
    ut = flow.velocity_phys(xh * L, yh * L, t_eval)
    ut = (ut[0] / U, ut[1] / U)
    uc = (coarse_dense[k_eval][0][R, C], coarse_dense[k_eval][1][R, C])
    with torch.no_grad():
        xyt = torch.tensor(np.stack([xh.ravel(), yh.ravel(), np.full(xh.size, t_eval / T_ref)], -1),
                           dtype=torch.float32)
        un = field(xyt).numpy()
    un = (un[:, 0].reshape(xh.shape), un[:, 1].reshape(xh.shape))
    m = {
        "vel_relL2_coarse": _rel(uc, ut, inner),
        "vel_relL2_field": _rel(un, ut, inner),
    }
    if near is not None:
        m["nearwall_relL2_coarse"] = _rel(uc, ut, near)
        m["nearwall_relL2_field"] = _rel(un, ut, near)

    # ---------------- wall shear stress
    wp = _wall_points(case)
    mu = 1e-3
    if wp is not None:
        xy_m, nrm, tau_true = wp
        diag = PhysicalDiagnostics(field, sdf, mu=mu, u_ref=U, l_ref=L)
        # use exact analytic normals (mask-derived normals differ by pixelisation)
        xyt_w = torch.tensor(np.c_[xy_m / L, np.full(len(xy_m), t_eval / T_ref)], dtype=torch.float32,
                             requires_grad=True)
        vel = field(xyt_w) * U
        gu = torch.autograd.grad(vel[:, 0].sum(), xyt_w, retain_graph=True)[0][:, :2].detach().numpy() / L
        gv = torch.autograd.grad(vel[:, 1].sum(), xyt_w)[0][:, :2].detach().numpy() / L
        nx, ny = nrm[:, 0], nrm[:, 1]
        tx, ty = -ny, nx
        dut_dn = (gu[:, 0] * nx + gu[:, 1] * ny) * tx + (gv[:, 0] * nx + gv[:, 1] * ny) * ty
        tau_f = np.abs(mu * dut_dn)
        # coarse: finite difference with one vector spacing (16 px)
        h_hat = (pre.windowsizes[-1] - pre.overlap[-1]) / frame.s
        probe = xy_m / L + h_hat * nrm
        pc = (probe[:, 0] * frame.s + 0.5 * (size - 1), 0.5 * (size - 1) - probe[:, 1] * frame.s)
        ig_u = RegularGridInterpolator((np.arange(size), np.arange(size)), coarse_dense[k_eval][0])
        ig_v = RegularGridInterpolator((np.arange(size), np.arange(size)), coarse_dense[k_eval][1])
        pts = np.stack([pc[1], pc[0]], -1)
        ut_probe = (ig_u(pts) * tx + ig_v(pts) * ty) * U
        ut_wall = np.zeros(len(xy_m))
        if wall_vel is not None:
            uw = wall_vel(torch.tensor(xy_m / L, dtype=torch.float32)).numpy() * U
            ut_wall = uw[:, 0] * tx + uw[:, 1] * ty
        tau_c = np.abs(mu * (ut_probe - ut_wall) / (h_hat * L))
        m["wss_relerr_coarse"] = float(np.mean(np.abs(tau_c - tau_true) / tau_true))
        m["wss_relerr_field"] = float(np.mean(np.abs(tau_f - tau_true) / tau_true))
        m["wss_true_Pa"] = float(np.mean(tau_true))

    # ---------------- FTLE (forward) on interior grid
    g = np.linspace(-0.8, 0.8, 48)
    gx, gy = np.meshgrid(g, g)
    seed_xy = np.stack([gx.ravel(), gy.ravel()], -1)
    if name == "poiseuille":
        fsel = (np.abs(gy) * L < 0.9 * flow.h).ravel()
        ftle_true = flow.analytical_ftle(gy * L, case.ftle_T).ravel()
    elif name == "taylor_couette":
        r = np.hypot(gx, gy) * L
        fsel = ((r > flow.r1 * 1.1) & (r < flow.r2 * 0.95)).ravel()
        ftle_true = flow.analytical_ftle(gx * L, gy * L, case.ftle_T).ravel()
    else:
        fsel = np.ones(gx.size, bool)
        ftle_true = flow.reference_ftle(gx * L, gy * L, t_eval, t_eval + case.ftle_T, dt=0.02).ravel()
    T_hat = case.ftle_T / T_ref
    nsteps = 40
    diag = PhysicalDiagnostics(field, sdf, mu=mu, u_ref=U, l_ref=L)
    ftle_f = diag.compute_exact_ftle(None, torch.tensor(seed_xy, dtype=torch.float32), t_eval / T_ref,
                                     t_eval / T_ref + T_hat, dt=T_hat / nsteps).detach().numpy()
    ftle_c = _coarse_ftle(coarse_dense, case, frame, seed_xy, t_eval, T_ref, nsteps)
    m["ftle_rmse_coarse"] = float(np.sqrt(np.mean((ftle_c[fsel] - ftle_true[fsel]) ** 2)))
    m["ftle_rmse_field"] = float(np.sqrt(np.mean((ftle_f[fsel] - ftle_true[fsel]) ** 2)))
    m["ftle_true_rms"] = float(np.sqrt(np.mean(ftle_true[fsel] ** 2)))
    if name == "double_gyre":
        from .compare import evaluate_lcs_iou
        m["lcs_iou_coarse"] = evaluate_lcs_iou(ftle_c.reshape(gx.shape), ftle_true.reshape(gx.shape))
        m["lcs_iou_field"] = evaluate_lcs_iou(ftle_f.reshape(gx.shape), ftle_true.reshape(gx.shape))
    res = Result(name, m, time.time() - t0)
    if verbose:
        print(f"[{name}] {res.seconds:.0f}s " + " ".join(f"{k}={v:.4g}" for k, v in m.items()))
    if return_state:
        return res, dict(field=field, hist=hist, case=case, frame=frame, coarse=coarse_dense, mask=mask,
                         pairs=pairs, ftle=(gx, gy, ftle_true, ftle_c, ftle_f, fsel))
    return res


def _wall_velocity_fn(case: Case):
    """Known wall kinematics in hat units (None = all walls stationary)."""
    if case.name != "taylor_couette":
        return None
    f, U, L = case.flow, case.u_ref, case.flow.l_ref
    r_split = 0.5 * (f.r1 + f.r2) / L

    def uw(xy: torch.Tensor) -> torch.Tensor:
        inner = (xy.norm(dim=-1, keepdim=True) < r_split).float()
        return inner * f.omega1 * (L / U) * torch.stack([-xy[:, 1], xy[:, 0]], -1)

    return uw


def _generate_at_times(gen: SyntheticPIVGenerator, flow, case: Case, U: float) -> dict:
    """Independent image pairs whose first frame is recorded at case.pair_times[k]."""
    a, b = [], []
    mask = None
    for tk in case.pair_times:
        shifted = _TimeShift(flow, tk)
        s = gen.generate_sequence(shifted, num_pairs=1, dt_phys=case.dt_phys, u_ref=U)
        a.append(s.frames_a[0]); b.append(s.frames_b[0]); mask = s.fluid_mask
    return {"a": a, "b": b, "mask": mask}


class _TimeShift:
    def __init__(self, flow, t0):
        self._f, self._t0 = flow, t0
        self.l_ref = flow.l_ref
        self.name = flow.name

    def fluid_mask(self, h, w):
        return self._f.fluid_mask(h, w)

    def velocity_phys(self, x, y, t=0.0):
        return self._f.velocity_phys(x, y, t + self._t0)


def _coarse_ftle(coarse_dense, case, frame, seed_xy, t0, T_ref, nsteps, delta=2e-3):
    """FTLE from the OpenPIV fields: RK4 on the spline-interpolated grid, linear in time
    between pair snapshots, finite-difference flow-map gradient."""
    size = frame.height
    tmid = (case.pair_times + 0.5 * case.dt_phys) / T_ref
    ax = np.arange(size, dtype=float)
    ius = [RegularGridInterpolator((ax, ax), c[0], bounds_error=False, fill_value=0.0) for c in coarse_dense]
    ivs = [RegularGridInterpolator((ax, ax), c[1], bounds_error=False, fill_value=0.0) for c in coarse_dense]

    def vel(p, t):
        col = p[..., 0] * frame.s + 0.5 * (size - 1)
        row = 0.5 * (size - 1) - p[..., 1] * frame.s
        q = np.stack([row.ravel(), col.ravel()], -1)
        if len(tmid) == 1:
            i0 = i1 = 0; w = 0.0
        else:
            tt = np.clip(t, tmid[0], tmid[-1])
            i1 = int(np.clip(np.searchsorted(tmid, tt), 1, len(tmid) - 1)); i0 = i1 - 1
            w = (tt - tmid[i0]) / (tmid[i1] - tmid[i0])
        u = (1 - w) * ius[i0](q) + w * ius[i1](q)
        v = (1 - w) * ivs[i0](q) + w * ivs[i1](q)
        return np.stack([u.reshape(p.shape[:-1]), v.reshape(p.shape[:-1])], -1)

    offs = np.array([[delta, 0], [-delta, 0], [0, delta], [0, -delta]])
    pos = seed_xy[None] + offs[:, None]
    T_hat = case.ftle_T / T_ref
    h = T_hat / nsteps
    t = t0 / T_ref
    for _ in range(nsteps):
        k1 = vel(pos, t); k2 = vel(pos + 0.5 * h * k1, t + 0.5 * h)
        k3 = vel(pos + 0.5 * h * k2, t + 0.5 * h); k4 = vel(pos + h * k3, t + h)
        pos = pos + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += h
    J = np.stack([(pos[0] - pos[1]) / (2 * delta), (pos[2] - pos[3]) / (2 * delta)], -1)
    lam = np.linalg.eigvalsh(np.einsum("nji,njk->nik", J, J))[:, -1]
    return np.log(np.maximum(lam, 1e-12)) / (2 * case.ftle_T)
