"""Analytical fluid mechanics benchmarks and synthetic PIV image generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ScalingConfig


def _render_gaussian_particles(
    height: int,
    width: int,
    x_px: np.ndarray,
    y_row: np.ndarray,
    sigma_px: np.ndarray,
    intensities: np.ndarray,
    background: float = 25.0,
) -> np.ndarray:
    """Render crisp, bright sub-pixel Gaussian tracer particles onto a dark background."""
    img = np.full((height, width), background, dtype=np.float32)
    valid = (x_px >= 2.0) & (x_px < width - 3.0) & (y_row >= 2.0) & (y_row < height - 3.0)
    if not np.any(valid):
        return img

    xv = x_px[valid]
    yv = y_row[valid]
    sv = sigma_px[valid]
    iv = intensities[valid]

    offs = np.arange(-2, 3, dtype=np.float32)
    dx, dy = np.meshgrid(offs, offs)  # [5, 5]
    x0 = np.round(xv).astype(int)
    y0 = np.round(yv).astype(int)
    fx = (xv - x0)[:, None, None].astype(np.float32)
    fy = (yv - y0)[:, None, None].astype(np.float32)
    patch = iv[:, None, None].astype(np.float32) * np.exp(
        -((dx[None] - fx) ** 2 + (dy[None] - fy) ** 2)
        / (2.0 * (sv[:, None, None].astype(np.float32) ** 2))
    )
    np.add.at(
        img,
        (y0[:, None, None] + dy[None].astype(int), x0[:, None, None] + dx[None].astype(int)),
        patch,
    )
    return img


def _closed_form_shear_ftle(shear_s: np.ndarray, t_abs: float) -> np.ndarray:
    """Exact FTLE for a pure-shear / azimuthal-shear flow with strain parameter s = |gamma| * T."""
    half_s2 = 0.5 * shear_s * shear_s
    lam_max = 1.0 + half_s2 + shear_s * np.sqrt(1.0 + 0.25 * shear_s * shear_s)
    return (1.0 / (2.0 * max(t_abs, 1e-12))) * np.log(np.maximum(lam_max, 1e-12))


class PoiseuilleFlow:
    """Plane Poiseuille channel flow with exact analytical WSS, FTLE, and Residence Time."""

    name = "poiseuille"

    def __init__(
        self,
        channel_half_height: float = 0.007,
        domain_half_length: float = 0.01,
        u_max: float = 0.05,
        mu: float = 1e-3,
    ) -> None:
        self.h = channel_half_height
        self.l_ref = domain_half_length
        self.u_max = u_max
        self.mu = mu

    def fluid_mask(self, height: int, width: int) -> np.ndarray:
        y_phys = np.linspace(self.l_ref, -self.l_ref, height)[:, None]
        mask = (np.abs(y_phys) <= self.h).astype(np.float32)
        return np.broadcast_to(mask, (height, width)).copy()

    def velocity_phys(
        self, x_phys: np.ndarray, y_phys: np.ndarray, t_phys: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        inside = np.abs(y_phys) <= self.h
        u = np.where(inside, self.u_max * (1.0 - (y_phys / self.h) ** 2), 0.0)
        v = np.zeros_like(u)
        return u, v

    def analytical_wss(self) -> float:
        """Exact wall shear stress magnitude |tau_w| = 2 * mu * U_max / H (Pa)."""
        return 2.0 * self.mu * self.u_max / self.h

    def analytical_ftle(self, y0_phys: np.ndarray, t_abs: float) -> np.ndarray:
        """Exact closed-form FTLE sigma(y0, T) inside the channel."""
        shear_rate = (2.0 * self.u_max * np.abs(y0_phys)) / (self.h ** 2)
        shear_s = np.where(np.abs(y0_phys) <= self.h, shear_rate * t_abs, 0.0)
        return _closed_form_shear_ftle(shear_s, t_abs)

    def analytical_residence_time(
        self, x0_phys: np.ndarray, y0_phys: np.ndarray, x_max_phys: float
    ) -> np.ndarray:
        """Exact residence time to exit x = x_max_phys."""
        u, _ = self.velocity_phys(x0_phys, y0_phys, 0.0)
        dist = np.maximum(x_max_phys - x0_phys, 0.0)
        return np.where(u > 1e-12, dist / np.maximum(u, 1e-12), np.inf)


class TaylorCouetteFlow:
    """Circular Taylor-Couette flow between concentric cylinders (curved SDF walls)."""

    name = "taylor_couette"

    def __init__(
        self,
        r_inner: float = 0.0035,
        r_outer: float = 0.0085,
        omega_inner: float = 6.0,
        domain_half_length: float = 0.01,
        mu: float = 1e-3,
    ) -> None:
        self.r1 = r_inner
        self.r2 = r_outer
        self.omega1 = omega_inner
        self.l_ref = domain_half_length
        self.mu = mu
        denom = self.r2 ** 2 - self.r1 ** 2
        self.A = -(self.omega1 * self.r1 ** 2) / denom
        self.B = (self.omega1 * (self.r1 ** 2) * (self.r2 ** 2)) / denom

    def fluid_mask(self, height: int, width: int) -> np.ndarray:
        x = np.linspace(-self.l_ref, self.l_ref, width)[None, :]
        y = np.linspace(self.l_ref, -self.l_ref, height)[:, None]
        r = np.hypot(x, y)
        return ((r >= self.r1) & (r <= self.r2)).astype(np.float32)

    def velocity_phys(
        self, x_phys: np.ndarray, y_phys: np.ndarray, t_phys: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        r = np.hypot(x_phys, y_phys)
        inside = (r >= self.r1) & (r <= self.r2)
        r_safe = np.maximum(r, 1e-12)
        u_theta = np.where(inside, self.A * r_safe + self.B / r_safe, 0.0)
        u = -u_theta * (y_phys / r_safe)
        v = u_theta * (x_phys / r_safe)
        return u, v

    def analytical_wss(self, radius: float) -> float:
        """Exact wall shear stress magnitude |tau_w(r)| = 2 * mu * |B| / r^2 (Pa)."""
        return 2.0 * self.mu * abs(self.B) / (radius ** 2)

    def analytical_ftle(self, x0_phys: np.ndarray, y0_phys: np.ndarray, t_abs: float) -> np.ndarray:
        """Exact closed-form FTLE in the annulus."""
        r = np.hypot(x0_phys, y0_phys)
        inside = (r >= self.r1) & (r <= self.r2)
        shear_rate = 2.0 * abs(self.B) / np.maximum(r ** 2, 1e-12)
        shear_s = np.where(inside, shear_rate * t_abs, 0.0)
        return _closed_form_shear_ftle(shear_s, t_abs)


class DoubleGyreFlow:
    """Unsteady time-periodic double-gyre flow (Shadden et al., 2005) on [0, 2] x [0, 1]."""

    name = "double_gyre"

    def __init__(
        self,
        amplitude: float = 0.1,
        eps: float = 0.25,
        omega: float = 2.0 * np.pi / 10.0,
        domain_half_length: float = 1.0,
    ) -> None:
        self.A = amplitude
        self.eps = eps
        self.omega = omega
        self.l_ref = domain_half_length

    def _to_gyre_coords(self, x_phys: np.ndarray, y_phys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Map [-l_ref, l_ref]^2 -> [0, 2] x [0, 1]
        xg = (x_phys / self.l_ref + 1.0)
        yg = 0.5 * (y_phys / self.l_ref + 1.0)
        return xg, yg

    def fluid_mask(self, height: int, width: int) -> np.ndarray:
        return np.ones((height, width), dtype=np.float32)

    def velocity_phys(
        self, x_phys: np.ndarray, y_phys: np.ndarray, t_phys: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        xg, yg = self._to_gyre_coords(x_phys, y_phys)
        a_t = self.eps * np.sin(self.omega * t_phys)
        b_t = 1.0 - 2.0 * self.eps * np.sin(self.omega * t_phys)
        f = a_t * (xg ** 2) + b_t * xg
        df_dx = 2.0 * a_t * xg + b_t

        u = -np.pi * self.A * np.sin(np.pi * f) * np.cos(np.pi * yg)
        v = np.pi * self.A * np.cos(np.pi * f) * np.sin(np.pi * yg) * df_dx
        # chain rule for y = 2*yg - 1 (gyre box stretched onto the square image):
        # without the factor 2 the mapped field has div u != 0
        return u, 2.0 * v

    def reference_ftle(
        self,
        x0_phys: np.ndarray,
        y0_phys: np.ndarray,
        t_start: float,
        t_end: float,
        dt: float = 0.05,
        delta: float = 1e-4,
    ) -> np.ndarray:
        """High-precision variational RK4 FTLE from the exact analytical velocity."""
        pts = np.stack([x0_phys.ravel(), y0_phys.ravel()], axis=-1)
        offsets = np.array([[delta, 0.0], [-delta, 0.0], [0.0, delta], [0.0, -delta]])
        # Shape: [4, N, 2]
        perturbed = pts[None, :, :] + offsets[:, None, :]
        num_steps = max(1, int(round(abs(t_end - t_start) / abs(dt))))
        step_dt = (t_end - t_start) / num_steps
        t = float(t_start)

        pos = perturbed.copy()
        for _ in range(num_steps):
            k1x, k1y = self.velocity_phys(pos[..., 0], pos[..., 1], t)
            k1 = np.stack([k1x, k1y], axis=-1)
            p2 = pos + 0.5 * step_dt * k1
            k2x, k2y = self.velocity_phys(p2[..., 0], p2[..., 1], t + 0.5 * step_dt)
            k2 = np.stack([k2x, k2y], axis=-1)
            p3 = pos + 0.5 * step_dt * k2
            k3x, k3y = self.velocity_phys(p3[..., 0], p3[..., 1], t + 0.5 * step_dt)
            k3 = np.stack([k3x, k3y], axis=-1)
            p4 = pos + step_dt * k3
            k4x, k4y = self.velocity_phys(p4[..., 0], p4[..., 1], t + step_dt)
            k4 = np.stack([k4x, k4y], axis=-1)
            pos = pos + (step_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += step_dt

        dx = (pos[0] - pos[1]) / (2.0 * delta)
        dy = (pos[2] - pos[3]) / (2.0 * delta)
        jac = np.stack([dx, dy], axis=-1)  # [N, 2, 2]
        cauchy = np.einsum("nji,njk->nik", jac, jac)
        eigs = np.linalg.eigvalsh(cauchy)[:, -1]
        t_abs = abs(t_end - t_start)
        ftle = (1.0 / (2.0 * max(t_abs, 1e-12))) * np.log(np.maximum(eigs, 1e-12))
        return ftle.reshape(x0_phys.shape)


@dataclass
class SyntheticPIVDataset:
    """Container for a synthetic PIV image sequence and its ground-truth metadata."""

    frames_a: list[np.ndarray]
    frames_b: list[np.ndarray]
    fluid_mask: np.ndarray
    scaling: ScalingConfig
    times: np.ndarray


class SyntheticPIVGenerator:
    """Generates realistic synthetic PIV image pairs from an analytical flow field."""

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        density: float = 0.055,
        particle_diam_mean: float = 1.6,
        particle_diam_std: float = 0.25,
        background_level: float = 25.0,
        glare_width_px: float = 0.0,
        glare_intensity: float = 140.0,
        noise_std: float = 3.0,
        seed: int = 42,
        pathline_substeps: int = 8,
    ) -> None:
        self.pathline_substeps = pathline_substeps
        self.height, self.width = image_size
        self.density = density
        self.diam_mean = particle_diam_mean
        self.diam_std = particle_diam_std
        self.background_level = background_level
        self.glare_width_px = glare_width_px
        self.glare_intensity = glare_intensity
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def generate_sequence(
        self,
        flow: PoiseuilleFlow | TaylorCouetteFlow | DoubleGyreFlow,
        num_pairs: int = 10,
        dt_phys: float = 0.02,
        u_ref: float = 0.05,
        mu: float = 1e-3,
    ) -> SyntheticPIVDataset:
        H, W = self.height, self.width
        l_ref = flow.l_ref
        # [-1, 1] spans pixel centres 0 .. W-1 (grid_sample align_corners=True)
        px_per_m = 0.5 * (max(H, W) - 1) / l_ref
        scaling = ScalingConfig(
            image_height=H,
            image_width=W,
            pixels_per_meter=px_per_m,
            dt_phys=dt_phys,
            u_ref=u_ref,
            mu=mu,
            l_ref_override=l_ref,
        )
        mask = flow.fluid_mask(H, W)

        # Optional static laser glare strip near solid wall
        glare_img = np.zeros((H, W), dtype=np.float32)
        if self.glare_width_px > 0 and np.any(mask == 0):
            from scipy.ndimage import distance_transform_edt

            dist_wall = distance_transform_edt(mask)
            glare_img = self.glare_intensity * np.exp(-0.5 * (dist_wall / self.glare_width_px) ** 2)
            glare_img = np.where(mask > 0, glare_img, self.glare_intensity)

        n_particles = int(round(self.density * H * W))
        frames_a: list[np.ndarray] = []
        frames_b: list[np.ndarray] = []
        times = np.arange(num_pairs, dtype=float) * dt_phys

        for t_idx in range(num_pairs):
            t0 = times[t_idx]
            # Seed particles in pixel space: x in [0, W-1], y_row in [0, H-1]
            x1_px = self.rng.uniform(0.0, W - 1.0, n_particles)
            y1_row = self.rng.uniform(0.0, H - 1.0, n_particles)

            # Filter particles inside fluid mask (and optionally drop inside glare gap)
            ri = np.clip(np.round(y1_row).astype(int), 0, H - 1)
            ci = np.clip(np.round(x1_px).astype(int), 0, W - 1)
            keep = mask[ri, ci] > 0.5
            x1_px, y1_row = x1_px[keep], y1_row[keep]

            # Convert pixel coords -> physical meters (right-handed: y up)
            x1_m = (x1_px / (W - 1) * 2.0 - 1.0) * l_ref
            y1_m = (1.0 - y1_row / (H - 1) * 2.0) * l_ref

            if self.pathline_substeps > 0:
                # exact pathline over [t0, t0 + dt] (RK4 sub-steps)
                xm, ym = x1_m.copy(), y1_m.copy()
                hs = dt_phys / self.pathline_substeps
                ts = t0
                for _ in range(self.pathline_substeps):
                    k1 = flow.velocity_phys(xm, ym, ts)
                    k2 = flow.velocity_phys(xm + 0.5 * hs * k1[0], ym + 0.5 * hs * k1[1], ts + 0.5 * hs)
                    k3 = flow.velocity_phys(xm + 0.5 * hs * k2[0], ym + 0.5 * hs * k2[1], ts + 0.5 * hs)
                    k4 = flow.velocity_phys(xm + hs * k3[0], ym + hs * k3[1], ts + hs)
                    xm = xm + hs / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                    ym = ym + hs / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                    ts += hs
                x2_px = (xm / l_ref + 1.0) * 0.5 * (W - 1)
                y2_row = (1.0 - ym / l_ref) * 0.5 * (H - 1)
            else:  # legacy: forward-Euler displacement u(x1, t0) * dt
                u_m, v_m = flow.velocity_phys(x1_m, y1_m, t0)
                x2_px = x1_px + u_m * dt_phys * px_per_m
                y2_row = y1_row - v_m * dt_phys * px_per_m

            n_keep = len(x1_px)
            # Convert particle diameter (~1.6 px) to Gaussian sigma (~0.65 px)
            sigma = np.clip(self.rng.normal(self.diam_mean, self.diam_std, n_keep), 1.1, 2.8) / 2.355
            inten = self.rng.uniform(130.0, 255.0, n_keep)

            img_a = _render_gaussian_particles(
                H, W, x1_px, y1_row, sigma, inten, background=self.background_level
            )
            img_b = _render_gaussian_particles(
                H, W, x2_px, y2_row, sigma, inten, background=self.background_level
            )

            if self.glare_width_px > 0:
                img_a = img_a + glare_img
                img_b = img_b + glare_img
            if self.noise_std > 0:
                img_a = img_a + self.rng.normal(0.0, self.noise_std, (H, W))
                img_b = img_b + self.rng.normal(0.0, self.noise_std, (H, W))

            frames_a.append(np.clip(img_a, 0.0, 255.0).astype(np.float32))
            frames_b.append(np.clip(img_b, 0.0, 255.0).astype(np.float32))

        return SyntheticPIVDataset(
            frames_a=frames_a,
            frames_b=frames_b,
            fluid_mask=mask,
            scaling=scaling,
            times=times,
        )
