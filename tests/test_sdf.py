import numpy as np
import torch

from openpiv_ftle.losses import sample_wall_and_band_points
from openpiv_ftle.sdf import GridSDF, compute_sdf_from_mask


def test_sdf_circular_obstacle():
    H, W = 128, 128
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    # Solid circle of radius 0.4 at origin (fluid = 1 outside, solid = 0 inside)
    fluid_mask = ((xx ** 2 + yy ** 2) >= 0.4 ** 2).astype(np.float32)
    phi_grid = compute_sdf_from_mask(fluid_mask)
    sdf = GridSDF(phi_grid)

    # Origin should be negative (inside solid), corners positive (fluid)
    pts = torch.tensor([[0.0, 0.0], [0.8, 0.8], [-0.8, -0.8]], dtype=torch.float32)
    vals = sdf(pts).squeeze(-1)
    assert vals[0].item() < -0.3
    assert vals[1].item() > 0.4
    assert vals[2].item() > 0.4

    # Outward normal at (0.6, 0.0) should point along +x
    n = sdf.get_normal(torch.tensor([[0.6, 0.0]], dtype=torch.float32))
    assert n[0, 0].item() > 0.95
    assert abs(n[0, 1].item()) < 0.1


def test_wall_and_band_projection():
    H, W = 128, 128
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    fluid_mask = ((xx ** 2 + yy ** 2) >= 0.4 ** 2).astype(np.float32)
    sdf = GridSDF(compute_sdf_from_mask(fluid_mask))

    xyt_wall, xyt_band = sample_wall_and_band_points(sdf, num_points=256, band_width=0.05, device=torch.device("cpu"))
    phi_wall = sdf(xyt_wall[:, :2])
    phi_band = sdf(xyt_band[:, :2])

    assert torch.median(torch.abs(phi_wall)).item() < 0.02
    assert torch.median(phi_band).item() > 0.0
