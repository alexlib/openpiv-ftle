import numpy as np
import torch

from openpiv_ftle.config import ScalingConfig
from openpiv_ftle.losses import (
    no_slip_wall_loss,
    photometric_warping_loss,
    sample_wall_and_band_points,
    vorticity_transport_loss,
)
from openpiv_ftle.model import SpatioTemporalPIVOperator
from openpiv_ftle.sdf import GridSDF, compute_sdf_from_mask


def test_operator_and_physics_losses_autograd():
    H, W = 64, 64
    mask = np.ones((H, W), dtype=np.float32)
    mask[:6, :] = 0.0
    mask[-6:, :] = 0.0
    sdf = GridSDF(compute_sdf_from_mask(mask))
    scaling = ScalingConfig(image_height=H, image_width=W, pixels_per_meter=3200.0, dt_phys=0.02, u_ref=0.05)

    model = SpatioTemporalPIVOperator(in_frames=3, latent_dim=32, fno_width=16, fno_modes=8, trunk_hidden_dim=32)
    burst = torch.rand(1, 3, H, W)
    fa = burst[:, 1:2]
    fb_w = burst[:, 2:3]

    z = model.encode_frames(burst)
    assert z.shape == (1, 32)

    l_photo = photometric_warping_loss(model, z, fa, fb_w, sdf, scaling, num_points=128)
    xyt_wall, xyt_band = sample_wall_and_band_points(sdf, 64, 0.05, torch.device("cpu"))
    l_wall = no_slip_wall_loss(model, z, xyt_wall)
    l_ns, l_div = vorticity_transport_loss(model, z, xyt_band, reynolds_number=scaling.reynolds_number)

    total = l_photo + 0.1 * l_div + l_wall + 0.05 * l_ns
    total.backward()

    # Ensure second-order derivatives in vorticity_transport_loss backprop cleanly to trunk & branch
    trunk_grads = [p.grad for p in model.trunk.parameters() if p.grad is not None]
    branch_grads = [p.grad for p in model.branch.parameters() if p.grad is not None]
    assert len(trunk_grads) > 0
    assert len(branch_grads) > 0
    assert all(torch.isfinite(g).all() for g in trunk_grads)
