import numpy as np

from openpiv_ftle.benchmarks import (
    DoubleGyreFlow,
    PoiseuilleFlow,
    SyntheticPIVGenerator,
    TaylorCouetteFlow,
)
from openpiv_ftle.compare import (
    CoarsePIVDiagnostics,
    evaluate_lcs_iou,
    evaluate_velocity_metrics,
)
from openpiv_ftle.config import PreprocessConfig
from openpiv_ftle.preprocess import run_openpiv_multipass, to_pivpy_dataset


def test_synthetic_piv_and_coarse_comparison():
    flow = PoiseuilleFlow()
    gen = SyntheticPIVGenerator(image_size=(128, 128), density=0.03, glare_width_px=2.0, noise_std=1.0)
    syn = gen.generate_sequence(flow, num_pairs=2, dt_phys=0.02, u_ref=flow.u_max, mu=flow.mu)
    assert len(syn.frames_a) == 2
    assert syn.frames_a[0].shape == (128, 128)

    cfg = PreprocessConfig(windowsizes=(32, 16), overlap=(16, 8))
    x, y, u, v, chc = run_openpiv_multipass(syn.frames_a[0], syn.frames_b[0], cfg)
    ds = to_pivpy_dataset(x, y, [u], [v], [chc], dt=0.02)
    coarse = CoarsePIVDiagnostics(ds, syn.scaling)

    gx = np.linspace(-0.6 * flow.l_ref, 0.6 * flow.l_ref, 16)
    gy = np.linspace(-0.6 * flow.l_ref, 0.6 * flow.l_ref, 16)
    xx, yy = np.meshgrid(gx, gy)
    u_t, v_t = flow.velocity_phys(xx, yy, 0.0)
    u_c, v_c = coarse.velocity_at(xx, yy)

    rmse, rel_l2 = evaluate_velocity_metrics(u_c, v_c, u_t, v_t)
    assert np.isfinite(rmse)
    assert rel_l2 < 0.35

    ftle_true = flow.analytical_ftle(yy, 0.25)
    ftle_c = coarse.compute_ftle_gridded(xx, yy, 0.0, 0.25, dt=0.05)
    iou = evaluate_lcs_iou(ftle_c, ftle_true)
    assert 0.0 <= iou <= 1.0


def test_taylor_couette_and_double_gyre_generators():
    for flow, u_ref in [(TaylorCouetteFlow(), 0.02), (DoubleGyreFlow(), 0.3)]:
        gen = SyntheticPIVGenerator(image_size=(64, 64), density=0.02)
        syn = gen.generate_sequence(flow, num_pairs=1, dt_phys=0.02, u_ref=u_ref)
        assert syn.frames_a[0].shape == (64, 64)
