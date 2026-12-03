"""OpenPIV + PIVPy pre-processing, NetCDF/Zarr export, and coarse-field pre-warping."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import xarray as xr
from openpiv import filters, preprocess as piv_pre, tools, validation, windef
from pivpy import pivpy as _pivpy  # noqa: F401  # registers .piv accessor
from pivpy.schema import build_dataset, validate
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter, map_coordinates

from .config import PreprocessConfig


def compute_background(
    images: Sequence[np.ndarray],
    method: str = "min",
    sigma: float = 3.0,
) -> np.ndarray:
    """Estimate static background (e.g. laser glare) from an image sequence."""
    if not images:
        raise ValueError("images sequence cannot be empty")
    stack = np.asarray(images, dtype=np.float32)
    if method == "min":
        return np.min(stack, axis=0)
    if method == "lowpass":
        mean_img = np.mean(stack, axis=0)
        return gaussian_filter(mean_img, sigma=sigma)
    if method == "none":
        return np.zeros_like(stack[0], dtype=np.float32)
    raise ValueError(f"Unknown background method: {method!r}")


def subtract_background(image: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Subtract background and clip negative intensities to zero."""
    return np.clip(image.astype(np.float32) - background.astype(np.float32), 0.0, None)


def run_openpiv_multipass(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    cfg: PreprocessConfig | None = None,
    static_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run OpenPIV multi-pass cross-correlation with window deformation.

    Returns right-handed physical-orientation 2D grids (x, y, u_px, v_px, chc)
    where x increases right, y increases up, and (u_px, v_px) are pixel displacements.
    """
    cfg = cfg or PreprocessConfig()
    settings = windef.PIVSettings()
    settings.windowsizes = cfg.windowsizes
    settings.overlap = cfg.overlap
    settings.num_iterations = len(cfg.windowsizes)
    settings.sig2noise_method = cfg.sig2noise_method
    settings.sig2noise_threshold = cfg.sig2noise_threshold
    settings.sig2noise_validate = True
    settings.interpolation_order = cfg.interpolation_order
    settings.scaling_factor = 1.0
    settings.dt = 1.0
    settings.static_mask = static_mask

    fa = frame_a.astype(np.int32)
    fb = frame_b.astype(np.int32)

    x, y, u, v, s2n = windef.first_pass(fa, fb, settings)
    invalid = validation.sig2noise_val(s2n, threshold=cfg.sig2noise_threshold)
    u, v = filters.replace_outliers(
        u,
        v,
        invalid,
        method=cfg.replace_outliers_method,
        max_iter=cfg.outlier_max_iter,
        kernel_size=cfg.outlier_kernel_size,
    )
    grid_mask = np.zeros_like(u, dtype=bool)
    u = np.ma.masked_array(u, mask=grid_mask)
    v = np.ma.masked_array(v, mask=grid_mask)
    valid = ~invalid

    for iteration in range(1, len(cfg.windowsizes)):
        x, y, u, v, grid_mask, flags = windef.multipass_img_deform(
            fa, fb, iteration, x, y, u, v, settings
        )
        valid = ~flags
        u, v = filters.replace_outliers(
            u,
            v,
            flags,
            method=cfg.replace_outliers_method,
            max_iter=cfg.outlier_max_iter,
            kernel_size=cfg.outlier_kernel_size,
        )
        u = np.ma.masked_array(u, mask=grid_mask)
        v = np.ma.masked_array(v, mask=grid_mask)

    u_arr = np.ma.filled(u, np.nan)
    v_arr = np.ma.filled(v, np.nan)

    # Convert from image-downward coords to right-handed physical coords (y up, v up)
    x_phys, y_phys, u_phys, v_phys = tools.transform_coordinates(
        x.copy(), y.copy(), u_arr.copy(), v_arr.copy()
    )
    chc = valid.astype(float)
    return x_phys, y_phys, u_phys, v_phys, chc


def to_pivpy_dataset(
    x: np.ndarray,
    y: np.ndarray,
    u_frames: Sequence[np.ndarray] | np.ndarray,
    v_frames: Sequence[np.ndarray] | np.ndarray,
    chc_frames: Sequence[np.ndarray] | np.ndarray | None = None,
    dt: float = 1.0,
    files: list[str] | None = None,
) -> xr.Dataset:
    """Package coarse OpenPIV arrays into a validated PIVPy canonical xarray.Dataset."""
    x1d = np.asarray(x[0, :] if x.ndim == 2 else x, dtype=float)
    y1d = np.asarray(y[:, 0] if y.ndim == 2 else y, dtype=float)

    u_arr = np.asarray(u_frames, dtype=float)
    v_arr = np.asarray(v_frames, dtype=float)
    if u_arr.ndim == 3:
        # (T, H, W) -> (H, W, T)
        u_arr = np.moveaxis(u_arr, 0, -1)
        v_arr = np.moveaxis(v_arr, 0, -1)

    if chc_frames is not None:
        chc_arr = np.asarray(chc_frames, dtype=float)
        if chc_arr.ndim == 3:
            chc_arr = np.moveaxis(chc_arr, 0, -1)
    else:
        chc_arr = None

    ds = build_dataset(
        x=x1d,
        y=y1d,
        u=u_arr,
        v=v_arr,
        chc=chc_arr,
        delta_t=dt,
        files=files,
    )
    validate(ds)
    return ds


def save_pivpy_dataset(ds: xr.Dataset, path: str | Path) -> Path:
    """Save a PIVPy Dataset to NetCDF (.nc) or Zarr (.zarr)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".zarr":
        ds.to_zarr(out, mode="w")
    else:
        ds.to_netcdf(out, engine="h5netcdf")
    return out


def load_pivpy_dataset(path: str | Path) -> xr.Dataset:
    """Load a PIVPy Dataset from NetCDF (.nc) or Zarr (.zarr)."""
    p = Path(path)
    if p.suffix == ".zarr":
        return xr.open_zarr(p)
    return xr.open_dataset(p, engine="h5netcdf")


def interpolate_coarse_to_pixels(
    image_shape: tuple[int, int],
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    u_phys: np.ndarray,
    v_phys: np.ndarray,
    interpolation_order: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate coarse OpenPIV velocity (right-handed physical coords) onto pixel grid.

    Returns (u_dense, v_dense) in image row/col order [H, W] with right-handed sign
    (u > 0 right, v > 0 up).
    """
    H, W = image_shape
    x1d = np.asarray(x_grid[0, :] if x_grid.ndim == 2 else x_grid, dtype=float)
    y1d = np.asarray(y_grid[:, 0] if y_grid.ndim == 2 else y_grid, dtype=float)

    # RectBivariateSpline requires strictly ascending axes and finite values.
    u_clean = np.nan_to_num(u_phys, nan=0.0)
    v_clean = np.nan_to_num(v_phys, nan=0.0)
    # y_phys from transform_coordinates is descending (H -> 0); sort ascending then flip back.
    if y1d[0] > y1d[-1]:
        y_asc = y1d[::-1]
        u_asc = u_clean[::-1, :]
        v_asc = v_clean[::-1, :]
    else:
        y_asc = y1d
        u_asc = u_clean
        v_asc = v_clean

    kx = min(interpolation_order, max(len(y_asc) - 1, 1))
    ky = min(interpolation_order, max(len(x1d) - 1, 1))
    spline_u = RectBivariateSpline(y_asc, x1d, u_asc, kx=kx, ky=ky)
    spline_v = RectBivariateSpline(y_asc, x1d, v_asc, kx=kx, ky=ky)

    # Evaluate spline on ascending grid, then flip vertically so row 0 is top (y = H - 1).
    side_x = np.arange(W, dtype=float)
    side_y_asc = np.arange(H, dtype=float)
    u_dense = spline_u(side_y_asc, side_x)[::-1, :]
    v_dense = spline_v(side_y_asc, side_x)[::-1, :]
    return u_dense.astype(np.float32), v_dense.astype(np.float32)


def prewarp_frame_b(
    frame_b: np.ndarray,
    u_dense_px: np.ndarray,
    v_dense_px: np.ndarray,
    interpolation_order: int = 3,
) -> np.ndarray:
    """Backward-warp frame_b by the coarse pixel displacement (u_dense_px, v_dense_px).

    Since frame_b(x + u, y_row - v) ~ frame_a(x, y_row), warping frame_b to
    frame_a's coordinates reduces residual displacement to < 2 pixels.
    """
    H, W = frame_b.shape
    grid_y, grid_x = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    # v_dense_px is positive UP, so in image row coordinates (downwards) displacement is -v_dense_px
    sample_y = grid_y - v_dense_px
    sample_x = grid_x + u_dense_px
    warped = map_coordinates(
        frame_b.astype(np.float32),
        [sample_y, sample_x],
        order=interpolation_order,
        mode="nearest",
    )
    return warped.astype(np.float32)
