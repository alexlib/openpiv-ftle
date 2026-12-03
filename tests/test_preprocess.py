from importlib.resources import files

import numpy as np
from openpiv import tools
from pivpy.schema import validate

from openpiv_ftle.config import PreprocessConfig
from openpiv_ftle.preprocess import (
    compute_background,
    interpolate_coarse_to_pixels,
    load_pivpy_dataset,
    prewarp_frame_b,
    run_openpiv_multipass,
    save_pivpy_dataset,
    subtract_background,
    to_pivpy_dataset,
)


def test_openpiv_multipass_and_pivpy_roundtrip(tmp_path):
    data_dir = files("openpiv") / "data" / "test1"
    fa = tools.imread(data_dir / "exp1_001_a.bmp")
    fb = tools.imread(data_dir / "exp1_001_b.bmp")

    bg = compute_background([fa, fb], method="min")
    fa_clean = subtract_background(fa, bg)
    fb_clean = subtract_background(fb, bg)

    cfg = PreprocessConfig(windowsizes=(64, 32), overlap=(32, 16))
    x, y, u, v, chc = run_openpiv_multipass(fa_clean, fb_clean, cfg)

    ds = to_pivpy_dataset(x, y, [u], [v], [chc], dt=1.0, files=["exp1_001"])
    validate(ds)

    nc_path = save_pivpy_dataset(ds, tmp_path / "coarse.nc")
    ds_loaded = load_pivpy_dataset(nc_path)
    validate(ds_loaded)
    assert np.allclose(ds["u"].values, ds_loaded["u"].values, equal_nan=True)

    u_d, v_d = interpolate_coarse_to_pixels(fa.shape, x, y, u, v)
    fb_warped = prewarp_frame_b(fb, u_d, v_d)
    assert fb_warped.shape == fb.shape
    # Pre-warping should reduce intensity mismatch vs unwarped pair
    diff_raw = np.mean(np.abs(fa.astype(float) - fb.astype(float)))
    diff_warped = np.mean(np.abs(fa.astype(float) - fb_warped.astype(float)))
    assert diff_warped <= diff_raw
