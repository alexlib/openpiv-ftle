"""Configuration dataclasses and dimensionless scaling utilities for openpiv-ftle."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScalingConfig:
    """Maps between pixel coordinates, physical units (SI), and [-1, 1] normalized coordinates.

    All internal neural-operator coordinates (x, y) use right-handed physical orientation:
    x in [-1, 1] (left -> right), y in [-1, 1] (bottom -> top), with (u, v) positive right/up.
    """

    image_height: int
    image_width: int
    pixels_per_meter: float = 1.0
    dt_phys: float = 1.0
    u_ref: float = 1.0
    mu: float = 1e-3
    rho: float = 1000.0
    l_ref_override: float | None = None

    @property
    def l_ref(self) -> float:
        """Domain half-length L_ref in meters."""
        if self.l_ref_override is not None:
            return float(self.l_ref_override)
        return 0.5 * max(self.image_width, self.image_height) / self.pixels_per_meter

    @property
    def t_ref(self) -> float:
        """Reference convective timescale T_ref = L_ref / U_ref in seconds."""
        return self.l_ref / self.u_ref

    @property
    def nu(self) -> float:
        """Kinematic viscosity nu = mu / rho in m^2/s."""
        return self.mu / self.rho

    @property
    def reynolds_number(self) -> float:
        """Reynolds number Re = U_ref * L_ref / nu."""
        return (self.u_ref * self.l_ref) / self.nu

    def vel_dimless_to_px_shift(self, u_dimless: float, v_dimless: float) -> tuple[float, float]:
        """Convert dimensionless velocity (u/U_ref, v/U_ref) to pixel displacement over dt_phys."""
        scale = self.u_ref * self.dt_phys * self.pixels_per_meter
        return u_dimless * scale, v_dimless * scale

    def vel_dimless_to_norm_shift(self) -> tuple[float, float]:
        """Multiplicative factors (sx, sy) converting dimensionless (u, v) to [-1, 1] shift per frame."""
        px_scale = self.u_ref * self.dt_phys * self.pixels_per_meter
        sx = px_scale * (2.0 / max(self.image_width - 1, 1))
        sy = px_scale * (2.0 / max(self.image_height - 1, 1))
        return sx, sy


@dataclass
class PreprocessConfig:
    """Parameters for OpenPIV multi-pass coarse PIV and PIVPy export."""

    windowsizes: tuple[int, ...] = (64, 32)
    overlap: tuple[int, ...] = (32, 16)
    sig2noise_method: str = "peak2peak"
    sig2noise_threshold: float = 1.2
    replace_outliers_method: str = "localmean"
    outlier_kernel_size: int = 3
    outlier_max_iter: int = 10
    background_method: str = "min"  # "min", "lowpass", or "none"
    interpolation_order: int = 3


@dataclass
class TrainConfig:
    """Hyperparameters and curriculum schedule for the Hybrid Neural Operator."""

    in_frames: int = 3
    latent_dim: int = 128
    trunk_hidden_dim: int = 128
    trunk_layers: int = 4
    fno_modes: int = 12
    fno_width: int = 32
    band_width: float = 0.03
    glare_buffer: float = 0.03
    warmup_epochs: int = 20
    total_epochs: int = 100
    lr: float = 1.5e-3
    batch_size: int = 4
    num_collocation: int = 2048
    num_wall_points: int = 1024
    lambda_photo: float = 20.0
    lambda_div: float = 0.05
    lambda_wall_warmup: float = 0.05
    lambda_wall_final: float = 0.3
    lambda_ns: float = 0.005
    lambda_reg: float = 0.05
    seed: int = 42
