"""Physics-informed assimilation of PIV images into a continuous velocity field.

Data model (one experiment, K image pairs):
    pair k: frames (I_a, I_b) recorded at t_k and t_k + dt; midpoint t_m = t_k + dt/2.

Losses (all act on ONE smooth field u_theta, never on an interpolated PIV grid):
    L_photo : I_a(X(t_m - dt/2)) = I_b(X(t_m + dt/2)), pathline X through u_theta,
              integrated from each midpoint with RK2 half-steps. Raw (background-
              subtracted) frames are sampled directly; no pre-warped image is used.
    L_piv   : OpenPIV vector = fluid-weighted average of the u_theta displacement
              over its interrogation window (forward model of cross-correlation),
              so the coarse data do not pull the field toward a smeared profile.
    L_div, L_ns : incompressibility and pressure-free vorticity transport.
    L_wall  : no-slip on phi = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from .field import VelocityField
from .sdf import GridSDF


# --------------------------------------------------------------------------- geometry
@dataclass
class Frame:
    """Pixel <-> dimensionless mapping shared by every component."""

    height: int
    width: int

    @property
    def s(self) -> float:
        """Pixels per unit of x_hat."""
        return 0.5 * (max(self.height, self.width) - 1)

    def px_to_hat(self, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (col - 0.5 * (self.width - 1)) / self.s, (0.5 * (self.height - 1) - row) / self.s

    def hat_to_gs(self, xy: torch.Tensor) -> torch.Tensor:
        """x_hat, y_hat -> grid_sample coords (align_corners=True, y down)."""
        gx = xy[..., 0] * self.s / (0.5 * (self.width - 1))
        gy = -xy[..., 1] * self.s / (0.5 * (self.height - 1))
        return torch.stack([gx, gy], dim=-1)

    def sample(self, img: torch.Tensor, xy: torch.Tensor, mode: str = "bicubic") -> torch.Tensor:
        """img [1,1,H,W]; xy [N,2] -> [N]."""
        g = self.hat_to_gs(xy).view(1, -1, 1, 2)
        return F.grid_sample(img, g, mode=mode, padding_mode="zeros", align_corners=True).view(-1)


# --------------------------------------------------------------------------- data
@dataclass
class PairData:
    frame_a: np.ndarray  # background-subtracted, [H, W]
    frame_b: np.ndarray
    t_mid: float  # t_hat at pair midpoint
    piv_xy: np.ndarray  # [M, 2] window centres, hat units
    piv_disp: np.ndarray  # [M, 2] measured displacement over dt, hat units
    window_px: int  # final interrogation window size
    _pyr: dict = dc_field(default_factory=dict, repr=False)

    def images(self, sigma: float, device) -> tuple[torch.Tensor, torch.Tensor]:
        key = round(float(sigma), 3)
        if key not in self._pyr:
            a, b = self.frame_a.astype(np.float32), self.frame_b.astype(np.float32)
            if sigma > 0:
                a, b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
            sc = max(float(np.percentile(np.concatenate([a.ravel(), b.ravel()]), 99.5)), 1e-6)
            self._pyr[key] = tuple(
                torch.from_numpy(im / sc).float()[None, None].to(device) for im in (a, b)
            )
        return self._pyr[key]


def pair_from_openpiv(
    frame: Frame,
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    t_mid: float,
    x_phys: np.ndarray,
    y_phys: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
    valid: np.ndarray,
    window_px: int,
) -> PairData:
    """Convert `run_openpiv_multipass` output (y up, pixel units) to hat units."""
    col = np.asarray(x_phys, float)
    row = (frame.height - 1) - np.asarray(y_phys, float)
    xh, yh = frame.px_to_hat(col, row)
    ok = np.asarray(valid, bool) & np.isfinite(u_px) & np.isfinite(v_px)
    xy = np.stack([xh[ok], yh[ok]], -1)
    disp = np.stack([np.asarray(u_px)[ok], np.asarray(v_px)[ok]], -1) / frame.s
    return PairData(frame_a, frame_b, float(t_mid), xy, disp, int(window_px))


# --------------------------------------------------------------------------- kinematics
def _vel(field: VelocityField, xy: torch.Tensor, t: float) -> torch.Tensor:
    tc = torch.full((xy.shape[0], 1), float(t), device=xy.device, dtype=xy.dtype)
    return field(torch.cat([xy, tc], -1))


def pair_endpoints(
    field: VelocityField, xy_mid: torch.Tensor, t_mid: float, dt_hat: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pathline positions at t_mid -/+ dt/2 from xy_mid (RK2 midpoint, one step each way)."""
    h = 0.5 * dt_hat
    k1 = _vel(field, xy_mid, t_mid)
    xa = xy_mid - h * _vel(field, xy_mid - 0.5 * h * k1, t_mid - 0.5 * h)
    xb = xy_mid + h * _vel(field, xy_mid + 0.5 * h * k1, t_mid + 0.5 * h)
    return xa, xb


# --------------------------------------------------------------------------- sampling
def sample_fluid(sdf: GridSDF, n: int, min_phi: float, device, bound: float = 1.0) -> torch.Tensor:
    out, have = [], 0
    for _ in range(50):
        c = torch.empty((4 * n, 2), device=device).uniform_(-bound, bound)
        with torch.no_grad():
            keep = sdf(c).view(-1) > min_phi
        out.append(c[keep])
        have += int(keep.sum())
        if have >= n:
            break
    return torch.cat(out)[:n]


def sample_wall(sdf: GridSDF, n: int, device, iters: int = 4) -> torch.Tensor:
    xy = sample_fluid(sdf, n, -1e9, device)  # anywhere
    for _ in range(iters):
        phi = sdf(xy)
        nrm = sdf.get_normal(xy)
        xy = (xy - phi * nrm).clamp(-1, 1).detach()
    with torch.no_grad():
        ok = sdf(xy).view(-1).abs() < 2e-3
    return xy[ok]


# --------------------------------------------------------------------------- losses
def photometric_loss(field, pair, frame, sdf, dt_hat, n, sigma, buffer, device, eps=1e-2):
    ia_img, ib_img = pair.images(sigma, device)
    xm = sample_fluid(sdf, n, buffer, device)
    xa, xb = pair_endpoints(field, xm, pair.t_mid, dt_hat)
    with torch.no_grad():
        w = ((sdf(xa).view(-1) > buffer) & (sdf(xb).view(-1) > buffer)).float()
    d = frame.sample(ia_img, xa) - frame.sample(ib_img, xb)
    return (w * torch.sqrt(d * d + eps * eps)).sum() / w.sum().clamp(min=1.0)


def piv_window_loss(field, pair, frame, sdf, dt_hat, device, k: int = 4):
    """Window-averaged forward model of a cross-correlation vector."""
    xy = torch.as_tensor(pair.piv_xy, dtype=torch.float32, device=device)
    meas = torch.as_tensor(pair.piv_disp, dtype=torch.float32, device=device)
    half = 0.5 * pair.window_px / frame.s
    o = (torch.arange(k, device=device, dtype=torch.float32) + 0.5) / k * 2.0 - 1.0
    oo = torch.stack(torch.meshgrid(o, o, indexing="ij"), -1).view(-1, 2)
    jit = (torch.rand_like(oo) - 0.5) * (2.0 / k)
    pts = (xy[:, None, :] + (oo + jit)[None] * half).view(-1, 2)
    with torch.no_grad():
        w = (sdf(pts).view(xy.shape[0], -1) > 0).float()
    xa, xb = pair_endpoints(field, pts, pair.t_mid, dt_hat)
    disp = (xb - xa).view(xy.shape[0], -1, 2)
    wsum = w.sum(1)
    pred = (w[..., None] * disp).sum(1) / wsum.clamp(min=1.0)[:, None]
    ok = (wsum >= 0.25 * k * k).float()
    r = (pred - meas) / dt_hat  # velocity units
    return (ok * (r * r).sum(-1)).sum() / ok.sum().clamp(min=1.0)


def physics_losses(field, xyt: torch.Tensor, re: float):
    xyt = xyt.detach().clone().requires_grad_(True)
    vel = field(xyt)
    u, v = vel[:, :1], vel[:, 1:]
    gu = torch.autograd.grad(u.sum(), xyt, create_graph=True)[0]
    gv = torch.autograd.grad(v.sum(), xyt, create_graph=True)[0]
    div = gu[:, :1] + gv[:, 1:2]
    w = gv[:, :1] - gu[:, 1:2]
    gw = torch.autograd.grad(w.sum(), xyt, create_graph=True)[0]
    wxx = torch.autograd.grad(gw[:, :1].sum(), xyt, create_graph=True)[0][:, :1]
    wyy = torch.autograd.grad(gw[:, 1:2].sum(), xyt, create_graph=True)[0][:, 1:2]
    res = gw[:, 2:3] + u * gw[:, :1] + v * gw[:, 1:2] - (wxx + wyy) / re
    return (div * div).mean(), (res * res).mean()


# --------------------------------------------------------------------------- training
@dataclass
class AssimConfig:
    hidden: int = 128
    layers: int = 4
    n_freq_space: int = 5
    n_freq_time: int = 2
    iters_fit: int = 600  # phase A: PIV forward model + div
    iters_refine: int = 2400  # phase B: + photometric, wall, NS
    lr: float = 2e-3
    n_photo: int = 4096
    n_phys: int = 768
    n_wall: int = 512
    glare_buffer_px: float = 2.0
    sigma_schedule: tuple[float, ...] = (1.5, 0.75, 0.0)
    lam_photo: float = 1.0
    lam_piv_fit: float = 1.0
    lam_piv_refine: float = 0.05
    lam_div: float = 0.05
    lam_wall: float = 1.0
    lam_ns: float = 1e-4
    seed: int = 0
    log_every: int = 200


def assimilate(
    pairs: list[PairData],
    frame: Frame,
    sdf: GridSDF,
    dt_hat: float,
    reynolds: float,
    cfg: AssimConfig | None = None,
    device: str = "cpu",
    monitor=None,
    wall_velocity=None,
) -> tuple[VelocityField, dict[str, list[float]]]:
    """wall_velocity: optional callable xy_hat [N,2] -> u_hat [N,2] for moving walls
    (no-slip means u = u_wall, which is zero only for stationary walls)."""
    cfg = cfg or AssimConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    sdf = sdf.to(device)
    tm = np.array([p.t_mid for p in pairs])
    t_lo, t_hi = tm.min() - 0.5 * dt_hat, tm.max() + 0.5 * dt_hat
    field = VelocityField(
        t_center=0.5 * (t_lo + t_hi),
        t_halfspan=max(0.5 * (t_hi - t_lo), dt_hat),
        hidden=cfg.hidden,
        layers=cfg.layers,
        n_freq_space=cfg.n_freq_space,
        n_freq_time=cfg.n_freq_time,
    ).to(device)
    has_wall = bool((sdf.phi_grid <= 0).any())
    buffer = cfg.glare_buffer_px / frame.s if has_wall else -1e9
    hist: dict[str, list[float]] = {k: [] for k in ["it", "photo", "piv", "div", "ns", "wall"]}
    n_tot = cfg.iters_fit + cfg.iters_refine
    opt = torch.optim.Adam(field.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=n_tot, pct_start=0.05)

    for it in range(n_tot):
        refine = it >= cfg.iters_fit
        pair = pairs[np.random.randint(len(pairs))]
        opt.zero_grad()
        l_piv = piv_window_loss(field, pair, frame, sdf, dt_hat, device)
        xy_c = sample_fluid(sdf, cfg.n_phys, 0.0 if has_wall else -1e9, device)
        t_c = torch.empty((xy_c.shape[0], 1), device=device).uniform_(t_lo, t_hi)
        l_div, l_ns = physics_losses(field, torch.cat([xy_c, t_c], -1), reynolds)
        zero = torch.zeros((), device=device)
        l_photo = l_wall = zero
        if refine:
            stage = min(int(len(cfg.sigma_schedule) * (it - cfg.iters_fit) / cfg.iters_refine),
                        len(cfg.sigma_schedule) - 1)
            l_photo = photometric_loss(field, pair, frame, sdf, dt_hat, cfg.n_photo,
                                       cfg.sigma_schedule[stage], buffer, device)
            if has_wall:
                xw = sample_wall(sdf, cfg.n_wall, device)
                tw = torch.empty((xw.shape[0], 1), device=device).uniform_(t_lo, t_hi)
                uw = field(torch.cat([xw, tw], -1))
                if wall_velocity is not None:
                    uw = uw - wall_velocity(xw)
                l_wall = uw.pow(2).sum(-1).mean()
        loss = (
            (cfg.lam_piv_refine if refine else cfg.lam_piv_fit) * l_piv
            + cfg.lam_div * l_div
            + (cfg.lam_ns * l_ns if refine else zero)
            + cfg.lam_photo * l_photo
            + cfg.lam_wall * l_wall
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % cfg.log_every == 0 or it == n_tot - 1:
            for k, v in zip(hist, [it, l_photo, l_piv, l_div, l_ns, l_wall]):
                hist[k].append(float(v))
            if monitor is not None:
                monitor(it, field, hist)
    return field.eval(), hist
