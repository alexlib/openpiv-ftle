import numpy as np
import torch

from openpiv_ftle.assim import Frame, PairData, pair_endpoints, piv_window_loss
from openpiv_ftle.benchmarks import DoubleGyreFlow
from openpiv_ftle.sdf import GridSDF


class _Rot(torch.nn.Module):
    """Solid-body rotation u = (-y, x): pathlines are circles."""

    def forward(self, xyt, z=None):
        return torch.stack([-xyt[:, 1], xyt[:, 0]], -1)


class _Uniform(torch.nn.Module):
    def __init__(self, u, v):
        super().__init__()
        self.c = torch.tensor([u, v])

    def forward(self, xyt, z=None):
        return self.c.expand(xyt.shape[0], 2)


def test_frame_mapping_matches_grid_sample():
    fr = Frame(64, 64)
    img = torch.zeros(1, 1, 64, 64)
    img[0, 0, 10, 50] = 1.0
    xh, yh = fr.px_to_hat(np.array(50.0), np.array(10.0))
    val = fr.sample(img, torch.tensor([[float(xh), float(yh)]]), mode="bilinear")
    assert abs(float(val) - 1.0) < 1e-5


def test_pair_endpoints_follow_curved_pathlines():
    xy = torch.tensor([[0.5, 0.0]])
    dt = 0.2
    xa, xb = pair_endpoints(_Rot(), xy, 0.0, dt)
    exact_b = torch.tensor([[0.5 * np.cos(dt / 2), 0.5 * np.sin(dt / 2)]], dtype=torch.float32)
    exact_a = torch.tensor([[0.5 * np.cos(dt / 2), -0.5 * np.sin(dt / 2)]], dtype=torch.float32)
    assert torch.allclose(xb, exact_b, atol=2e-4)
    assert torch.allclose(xa, exact_a, atol=2e-4)


def test_piv_window_loss_zero_for_consistent_uniform_flow():
    fr = Frame(64, 64)
    sdf = GridSDF(torch.ones(1, 1, 64, 64))
    dt = 0.1
    xy = np.array([[0.0, 0.0], [0.3, -0.2]])
    disp = np.tile([[0.4 * dt, -0.1 * dt]], (2, 1))
    pair = PairData(np.zeros((64, 64)), np.zeros((64, 64)), 0.0, xy, disp, 16)
    loss = piv_window_loss(_Uniform(0.4, -0.1), pair, fr, sdf, dt, "cpu")
    assert float(loss) < 1e-10


def test_double_gyre_is_divergence_free_in_image_coords():
    f = DoubleGyreFlow(eps=0.25)
    h = 1e-5
    x, y = np.meshgrid(np.linspace(-0.9, 0.9, 7), np.linspace(-0.9, 0.9, 7))
    du = (f.velocity_phys(x + h, y, 1.3)[0] - f.velocity_phys(x - h, y, 1.3)[0]) / (2 * h)
    dv = (f.velocity_phys(x, y + h, 1.3)[1] - f.velocity_phys(x, y - h, 1.3)[1]) / (2 * h)
    assert np.max(np.abs(du + dv)) < 1e-6
