"""Command-line interface for openpiv-ftle."""

from __future__ import annotations

import argparse
import sys


def _run_benchmark(case: str, epochs: int, size: int) -> None:
    import numpy as np
    import torch

    from .benchmarks import (
        DoubleGyreFlow,
        PoiseuilleFlow,
        SyntheticPIVGenerator,
        TaylorCouetteFlow,
    )
    from .compare import CoarsePIVDiagnostics, evaluate_velocity_metrics
    from .config import PreprocessConfig, TrainConfig
    from .diagnostics import PhysicalDiagnostics
    from .preprocess import (
        interpolate_coarse_to_pixels,
        prewarp_frame_b,
        run_openpiv_multipass,
        to_pivpy_dataset,
    )
    from .sdf import GridSDF, compute_sdf_from_mask
    from .train import CoarseVelocityField, PIVBurstDataset, train_operator

    cases = (
        ["poiseuille", "taylor_couette", "double_gyre"] if case == "all" else [case]
    )
    for name in cases:
        if name == "poiseuille":
            flow = PoiseuilleFlow()
            u_ref, dt_phys = flow.u_max, 0.02
        elif name == "taylor_couette":
            flow = TaylorCouetteFlow()
            u_ref, dt_phys = flow.omega1 * flow.r1, 0.015
        else:
            flow = DoubleGyreFlow()
            u_ref, dt_phys = flow.A * np.pi, 0.08

        gen = SyntheticPIVGenerator(
            image_size=(size, size), density=0.03, glare_width_px=2.5, noise_std=1.5
        )
        syn = gen.generate_sequence(flow, num_pairs=4, dt_phys=dt_phys, u_ref=u_ref, mu=1e-3)
        pre_cfg = (
            PreprocessConfig(windowsizes=(32, 16), overlap=(16, 8))
            if size <= 128
            else PreprocessConfig(windowsizes=(64, 32), overlap=(32, 16))
        )

        warped_b = []
        coarse_dimless = []
        u_list, v_list, chc_list = [], [], []
        x_g = y_g = None
        static_mask = (syn.fluid_mask == 0) if np.any(syn.fluid_mask == 0) else None
        for fa, fb in zip(syn.frames_a, syn.frames_b):
            x_g, y_g, u_px, v_px, chc = run_openpiv_multipass(
                fa, fb, pre_cfg, static_mask=static_mask
            )
            u_list.append(u_px)
            v_list.append(v_px)
            chc_list.append(chc)
            u_d, v_d = interpolate_coarse_to_pixels((size, size), x_g, y_g, u_px, v_px)
            warped_b.append(prewarp_frame_b(fb, u_d, v_d))
            px_to_dimless = 1.0 / (syn.scaling.pixels_per_meter * dt_phys * u_ref)
            coarse_dimless.append((u_d * px_to_dimless, v_d * px_to_dimless))

        ds = to_pivpy_dataset(x_g, y_g, u_list, v_list, chc_list, dt=dt_phys)
        coarse_diag = CoarsePIVDiagnostics(ds, syn.scaling)

        sdf_grid = compute_sdf_from_mask(syn.fluid_mask)
        sdf_model = GridSDF(sdf_grid)
        burst_ds = PIVBurstDataset(syn.frames_a, warped_b, coarse_dimless)
        t_cfg = TrainConfig(total_epochs=epochs, warmup_epochs=max(1, epochs // 4))
        model, hist = train_operator(burst_ds, sdf_model, syn.scaling, t_cfg, device="cpu")

        # Evaluate on interior grid
        gx = np.linspace(-0.8 * flow.l_ref, 0.8 * flow.l_ref, 32)
        gy = np.linspace(-0.8 * flow.l_ref, 0.8 * flow.l_ref, 32)
        xx, yy = np.meshgrid(gx, gy)
        u_true, v_true = flow.velocity_phys(xx, yy, 0.0)
        u_coarse, v_coarse = coarse_diag.velocity_at(xx, yy)

        rmse_c, l2_c = evaluate_velocity_metrics(u_coarse, v_coarse, u_true, v_true)

        coarse_fn = CoarseVelocityField(coarse_dimless[0][0], coarse_dimless[0][1])
        diag = PhysicalDiagnostics(model, sdf_model, syn.scaling, coarse_vel_fn=coarse_fn)
        with torch.no_grad():
            z = model.encode_frames(burst_ds[0]["burst"].unsqueeze(0))
            xy_norm = np.stack(
                [xx.ravel() / flow.l_ref, yy.ravel() / flow.l_ref, np.zeros(xx.size)], axis=-1
            )
            vel_nn = (
                diag.total_velocity_dimless(z, torch.tensor(xy_norm, dtype=torch.float32))
                .numpy()
                * u_ref
            )
        rmse_nn, l2_nn = evaluate_velocity_metrics(
            vel_nn[:, 0].reshape(xx.shape), vel_nn[:, 1].reshape(xx.shape), u_true, v_true
        )

        print(
            f"[{name}] Coarse OpenPIV+PIVPy: RMSE={rmse_c:.5f} (relL2={l2_c:.3f}) | "
            f"Hybrid NO: RMSE={rmse_nn:.5f} (relL2={l2_nn:.3f}) | "
            f"FinalLoss={hist['total_loss'][-1]:.5f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openpiv-ftle")
    sub = parser.add_subparsers(dest="command")

    bench = sub.add_parser("benchmark", help="Run analytical PIV + FTLE/WSS benchmarks")
    bench.add_argument(
        "--case",
        choices=["poiseuille", "taylor_couette", "double_gyre", "all"],
        default="poiseuille",
    )
    bench.add_argument("--epochs", type=int, default=10)
    bench.add_argument("--size", type=int, default=128)

    b2 = sub.add_parser("benchmark2", help="Corrected assimilation vs OpenPIV vs truth")
    b2.add_argument("--case", choices=["poiseuille", "taylor_couette", "double_gyre", "all"],
                    default="poiseuille")
    b2.add_argument("--size", type=int, default=256)
    b2.add_argument("--iters", type=int, default=3000, help="total optimiser steps")

    args = parser.parse_args(argv)
    if args.command == "benchmark2":
        from .assim import AssimConfig
        from .bench2 import run_case

        names = ["poiseuille", "taylor_couette", "double_gyre"] if args.case == "all" else [args.case]
        for n in names:
            fit = max(1, args.iters // 5)
            run_case(n, size=args.size, cfg=AssimConfig(iters_fit=fit, iters_refine=args.iters - fit))
        return 0
    if args.command == "benchmark":
        _run_benchmark(args.case, args.epochs, args.size)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
