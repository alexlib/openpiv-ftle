import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # `openpiv-ftle`: Physics-Informed Hybrid Neural Operator for Continuous PIV & Lagrangian Diagnostics

    This interactive notebook walks through the complete **`openpiv-ftle`** pipeline, explaining what each stage does, what physical insights it unlocks, and how it compares against **Analytical Ground Truth** and a **Coarse & Robust Reference (OpenPIV + PIVPy)**.

    ### Why a Hybrid Neural Operator?
    - **Standard PIV (OpenPIV + PIVPy)** excels at robust, large-displacement cross-correlation, outlier filtering, and `xarray` dataset management, but interrogation windows ($32\times 32$ or $16\times 16$ px) average out sharp velocity gradients near walls and smear thin Lagrangian Coherent Structures (LCS).
    - **Laser glare & near-wall particle sparsity** starve cross-correlation in the crucial boundary layer ($0 < \phi < \delta$), causing finite-difference Wall Shear Stress ($\tau_w$) to underpredict true shear.
    - **Our Hybrid Approach** uses OpenPIV to pre-warp the images (reducing residual shifts to $< 2$ px), then trains a continuous, $C^\infty$-smooth (`GELU`) **FNO2d + Coordinate MLP** $\mathbf{u}_\theta(x, y, t; z)$ without ground-truth velocity labels using:
      1. **Masked Photometric Warping Loss** ($\mathcal{L}_{\text{photo}}$) in the well-seeded fluid core
      2. **Exact Incompressibility** ($\nabla \cdot \mathbf{u} = 0$)
      3. **Native No-Slip Wall Enforcement** ($\mathbf{u} = \mathbf{0}$ on $\phi = 0$ via `GridSDF`)
      4. **2D Vorticity Transport PDE** ($\mathcal{L}_{\text{NS}}$) inside the particle-sparse near-wall glare gap
    """)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from openpiv_ftle import (
        CoarsePIVDiagnostics,
        CoarseVelocityField,
        DoubleGyreFlow,
        GridSDF,
        PhysicalDiagnostics,
        PIVBurstDataset,
        PoiseuilleFlow,
        PreprocessConfig,
        SyntheticPIVGenerator,
        TaylorCouetteFlow,
        TrainConfig,
        compute_sdf_from_mask,
        evaluate_lcs_iou,
        evaluate_velocity_metrics,
        interpolate_coarse_to_pixels,
        prewarp_frame_b,
        run_openpiv_multipass,
        to_pivpy_dataset,
        train_operator,
    )

    return (
        CoarsePIVDiagnostics,
        CoarseVelocityField,
        DoubleGyreFlow,
        GridSDF,
        PIVBurstDataset,
        PhysicalDiagnostics,
        PoiseuilleFlow,
        PreprocessConfig,
        SyntheticPIVGenerator,
        TaylorCouetteFlow,
        TrainConfig,
        compute_sdf_from_mask,
        evaluate_lcs_iou,
        evaluate_velocity_metrics,
        interpolate_coarse_to_pixels,
        np,
        plt,
        prewarp_frame_b,
        run_openpiv_multipass,
        to_pivpy_dataset,
        torch,
        train_operator,
    )


@app.cell
def _(mo):
    flow_dropdown = mo.ui.dropdown(
        options={
            "Unsteady Double-Gyre (FTLE & LCS Ridges)": "double_gyre",
            "Plane Poiseuille Channel (WSS & Washout)": "poiseuille",
            "Circular Taylor-Couette (Curved Wall WSS)": "taylor_couette",
        },
        value="Unsteady Double-Gyre (FTLE & LCS Ridges)",
        label="Benchmark Flow",
    )
    glare_slider = mo.ui.slider(0.0, 5.0, step=0.5, value=0.0, label="Near-Wall Laser Glare Width (px)")
    noise_slider = mo.ui.slider(0.0, 6.0, step=0.5, value=3.0, label="Camera Sensor Noise (std)")
    density_slider = mo.ui.slider(0.02, 0.08, step=0.005, value=0.055, label="Seeding Density (particles/px²)")
    epochs_slider = mo.ui.slider(5, 50, step=5, value=15, label="Training Epochs")

    mo.vstack([
        mo.md("### 1. Configure Realistic 256×256 PIV Experiment"),
        mo.hstack([flow_dropdown, epochs_slider]),
        mo.hstack([glare_slider, noise_slider, density_slider]),
    ])
    return (
        density_slider,
        epochs_slider,
        flow_dropdown,
        glare_slider,
        noise_slider,
    )


@app.cell
def _(
    DoubleGyreFlow,
    PoiseuilleFlow,
    SyntheticPIVGenerator,
    TaylorCouetteFlow,
    density_slider,
    flow_dropdown,
    glare_slider,
    mo,
    noise_slider,
    np,
    plt,
):
    from importlib.resources import files as _pkg_files
    from openpiv import tools as _piv_tools

    case_name = flow_dropdown.value
    img_size = 256

    if case_name == "poiseuille":
        flow = PoiseuilleFlow()
        u_ref, dt_phys = flow.u_max, 0.025
    elif case_name == "taylor_couette":
        flow = TaylorCouetteFlow()
        u_ref, dt_phys = flow.omega1 * flow.r1, 0.02
    else:
        flow = DoubleGyreFlow(eps=0.0)
        u_ref, dt_phys = flow.A * np.pi, 0.15

    gen = SyntheticPIVGenerator(
        image_size=(img_size, img_size),
        density=density_slider.value,
        particle_diam_mean=1.6,
        particle_diam_std=0.25,
        glare_width_px=glare_slider.value,
        noise_std=noise_slider.value,
    )
    syn = gen.generate_sequence(flow, num_pairs=4, dt_phys=dt_phys, u_ref=u_ref, mu=1e-3)

    _real_a = _piv_tools.imread(_pkg_files("openpiv") / "data" / "test1" / "exp1_001_a.bmp")[:256, :256]

    fig_ab, axes_ab = plt.subplots(1, 3, figsize=(12.5, 4.0))
    axes_ab[0].imshow(syn.frames_a[0], cmap="gray", vmin=0, vmax=255)
    axes_ab[0].set_title("Synthetic Frame A ($I_t$, 256×256)")
    axes_ab[1].imshow(syn.frames_b[0], cmap="gray", vmin=0, vmax=255)
    axes_ab[1].set_title("Synthetic Frame B ($I_{t+1}$, 256×256)")
    axes_ab[2].imshow(_real_a, cmap="gray", vmin=0, vmax=255)
    axes_ab[2].set_title("Reference Real PIV (`openpiv/test1` crop)")
    plt.tight_layout()

    mo.vstack([
        mo.md(f"### 2. Realistic Synthetic PIV Pair vs. Real PIV (`{case_name}`, $Re = {syn.scaling.reynolds_number:.1f}$)"),
        fig_ab,
    ])
    return case_name, dt_phys, flow, img_size, syn, u_ref


@app.cell
def _(
    CoarsePIVDiagnostics,
    PreprocessConfig,
    dt_phys,
    img_size,
    interpolate_coarse_to_pixels,
    mo,
    np,
    plt,
    prewarp_frame_b,
    run_openpiv_multipass,
    syn,
    to_pivpy_dataset,
    u_ref,
):
    pre_cfg = PreprocessConfig(windowsizes=(64, 32), overlap=(32, 16))
    static_mask = (syn.fluid_mask == 0) if np.any(syn.fluid_mask == 0) else None
    warped_b = []
    coarse_dimless = []
    u_list, v_list, chc_list = [], [], []
    x_g = y_g = None

    for fa, fb in zip(syn.frames_a, syn.frames_b):
        x_g, y_g, u_px, v_px, chc = run_openpiv_multipass(fa, fb, pre_cfg, static_mask=static_mask)
        u_list.append(u_px)
        v_list.append(v_px)
        chc_list.append(chc)
        u_d, v_d = interpolate_coarse_to_pixels((img_size, img_size), x_g, y_g, u_px, v_px)
        warped_b.append(prewarp_frame_b(fb, u_d, v_d))
        px_to_dimless = 1.0 / (syn.scaling.pixels_per_meter * dt_phys * u_ref)
        coarse_dimless.append((u_d * px_to_dimless, v_d * px_to_dimless))

    pivpy_ds = to_pivpy_dataset(x_g, y_g, u_list, v_list, chc_list, dt=dt_phys)
    coarse_diag = CoarsePIVDiagnostics(pivpy_ds, syn.scaling)

    speed_coarse = np.hypot(u_list[0], v_list[0])
    fig_piv, axes_piv = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes_piv[0].imshow(syn.frames_a[0], cmap="gray", vmin=0, vmax=255, alpha=0.65)
    axes_piv[0].quiver(x_g, img_size - 1 - y_g, u_list[0], v_list[0], color="cyan", scale=80)
    axes_piv[0].set_title("OpenPIV Multi-Pass Vectors (64→32 px) on Frame A")
    im_spd = axes_piv[1].imshow(speed_coarse, cmap="viridis", origin="upper")
    axes_piv[1].set_title("Coarse PIVPy Speed [px/frame]")
    plt.colorbar(im_spd, ax=axes_piv[1], fraction=0.046)
    plt.tight_layout()

    mo.vstack([
        mo.md("### 3. Standard OpenPIV + PIVPy Coarse Result"),
        fig_piv,
    ])
    return coarse_diag, coarse_dimless, warped_b


@app.cell
def _(GridSDF, compute_sdf_from_mask, mo, np, plt, syn, warped_b):
    sdf_grid = compute_sdf_from_mask(syn.fluid_mask)
    sdf_model = GridSDF(sdf_grid)

    diff_raw = float(np.mean(np.abs(syn.frames_a[0] - syn.frames_b[0])))
    diff_warp = float(np.mean(np.abs(syn.frames_a[0] - warped_b[0])))

    fig_prep, axes_prep = plt.subplots(1, 3, figsize=(12, 3.6))
    axes_prep[0].imshow(syn.fluid_mask, cmap="RdBu")
    axes_prep[0].set_title("Static Wall Mask (1=fluid, 0=solid)")
    im_phi = axes_prep[1].imshow(sdf_grid.squeeze().numpy(), cmap="coolwarm")
    axes_prep[1].contour(sdf_grid.squeeze().numpy(), levels=[0.0, 0.03], colors=["black", "lime"], linewidths=1.2)
    axes_prep[1].set_title("GridSDF $\phi=0$ (black) & Glare Gap $\delta$ (green)")
    plt.colorbar(im_phi, ax=axes_prep[1], fraction=0.046)
    axes_prep[2].imshow(np.abs(syn.frames_a[0] - warped_b[0]), cmap="magma")
    axes_prep[2].set_title(f"Pre-Warped Residual $|I_t - \tilde{{I}}_{{t+1}}|$ ({diff_raw:.1f} → {diff_warp:.1f})")
    plt.tight_layout()

    mo.vstack([
        mo.md("### 4. Realistic Training Inputs: Wall SDF, Glare Gap & Pre-Warped Residual"),
        fig_prep,
    ])
    return (sdf_model,)


@app.cell
def _(
    PIVBurstDataset,
    TrainConfig,
    coarse_dimless,
    epochs_slider,
    mo,
    plt,
    sdf_model,
    syn,
    train_operator,
    warped_b,
):
    burst_ds = PIVBurstDataset(syn.frames_a, warped_b, coarse_dimless)
    t_cfg = TrainConfig(
        total_epochs=epochs_slider.value,
        warmup_epochs=max(1, epochs_slider.value // 3),
        num_collocation=1024,
        num_wall_points=512,
    )
    model, history = train_operator(burst_ds, sdf_model, syn.scaling, t_cfg, device="cpu")

    fig_loss, ax_loss = plt.subplots(figsize=(8, 3.2))
    ax_loss.plot(history["photo_loss"], label="Photometric ($L_{photo}$)")
    ax_loss.plot(history["wall_loss"], label="No-Slip Wall ($L_{wall}$)")
    ax_loss.plot(history["div_loss"], label="Incompressibility ($L_{div}$)")
    ax_loss.plot(history["ns_loss"], label="Vorticity PDE ($L_{NS}$)")
    ax_loss.axvline(t_cfg.warmup_epochs - 1, color="k", linestyle="--", alpha=0.5, label="Phase 2 Start")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (log scale)")
    ax_loss.set_title("2-Phase Physics-Informed Curriculum Training")
    ax_loss.legend(ncol=3, fontsize=8)
    plt.tight_layout()

    mo.vstack([
        mo.md("### 4. Stage 2: Hybrid Neural Operator Curriculum Training"),
        fig_loss,
    ])
    return burst_ds, model


@app.cell
def _(
    CoarseVelocityField,
    PhysicalDiagnostics,
    burst_ds,
    case_name,
    coarse_diag,
    coarse_dimless,
    evaluate_lcs_iou,
    evaluate_velocity_metrics,
    flow,
    mo,
    model,
    np,
    plt,
    sdf_model,
    syn,
    torch,
    u_ref,
):
    coarse_fn = CoarseVelocityField(coarse_dimless[0][0], coarse_dimless[0][1])
    diag = PhysicalDiagnostics(model, sdf_model, syn.scaling, coarse_vel_fn=coarse_fn)

    with torch.no_grad():
        z_lat = model.encode_frames(burst_ds[0]["burst"].unsqueeze(0))

    y_span = 0.95 * flow.h if case_name == "poiseuille" else 0.85 * flow.l_ref
    x_span = 0.75 * flow.l_ref
    gx = np.linspace(-x_span, x_span, 32)
    gy = np.linspace(-y_span, y_span, 32)
    xx, yy = np.meshgrid(gx, gy)
    u_true, v_true = flow.velocity_phys(xx, yy, 0.0)
    u_coarse, v_coarse = coarse_diag.velocity_at(xx, yy)

    xy_norm = np.stack([xx.ravel() / flow.l_ref, yy.ravel() / flow.l_ref, np.zeros(xx.size)], axis=-1)
    with torch.no_grad():
        vel_nn = diag.total_velocity_dimless(z_lat, torch.tensor(xy_norm, dtype=torch.float32)).numpy() * u_ref
    u_nn = vel_nn[:, 0].reshape(xx.shape)
    v_nn = vel_nn[:, 1].reshape(xx.shape)

    if case_name == "taylor_couette":
        r_eval = np.hypot(xx, yy)
        fluid_pts = (r_eval >= flow.r1) & (r_eval <= flow.r2)
    elif case_name == "poiseuille":
        fluid_pts = np.abs(yy) <= flow.h
    else:
        fluid_pts = np.ones_like(xx, dtype=bool)

    rmse_c, l2_c = evaluate_velocity_metrics(u_coarse, v_coarse, u_true, v_true, mask=fluid_pts)
    rmse_nn, l2_nn = evaluate_velocity_metrics(u_nn, v_nn, u_true, v_true, mask=fluid_pts)

    t_ftle = 0.25 if case_name != "double_gyre" else 2.5
    t_norm_end = t_ftle / syn.scaling.t_ref
    seed_xy = torch.tensor(xy_norm[:, :2], dtype=torch.float32)
    ftle_nn = diag.compute_exact_ftle(z_lat, seed_xy, 0.0, t_norm_end, dt=t_norm_end / 10).detach().numpy().reshape(xx.shape)
    ftle_coarse = coarse_diag.compute_ftle_gridded(xx, yy, 0.0, t_ftle, dt=t_ftle / 10)
    if case_name == "poiseuille":
        ftle_true = flow.analytical_ftle(yy, t_ftle)
    elif case_name == "taylor_couette":
        ftle_true = flow.analytical_ftle(xx, yy, t_ftle)
    else:
        ftle_true = flow.reference_ftle(xx, yy, 0.0, t_ftle, dt=t_ftle / 10)

    ftle_rmse_c = float(np.sqrt(np.mean((ftle_coarse[fluid_pts] - ftle_true[fluid_pts]) ** 2)))
    ftle_rmse_nn = float(np.sqrt(np.mean((ftle_nn[fluid_pts] - ftle_true[fluid_pts]) ** 2)))
    iou_c = evaluate_lcs_iou(ftle_coarse, ftle_true)
    iou_nn = evaluate_lcs_iou(ftle_nn, ftle_true)

    fig_prof, axes_prof = plt.subplots(1, 2, figsize=(11, 3.6))
    mid_col = xx.shape[1] // 2
    axes_prof[0].plot(gy * 1e3, u_true[:, mid_col], "k-", lw=2.2, label="Analytical Ground Truth")
    axes_prof[0].plot(gy * 1e3, u_coarse[:, mid_col], "b--o", ms=3, label="OpenPIV + PIVPy Coarse")
    axes_prof[0].plot(gy * 1e3, u_nn[:, mid_col], "r-", lw=1.8, label="Hybrid Neural Operator")
    axes_prof[0].set_xlabel("y [mm]")
    axes_prof[0].set_ylabel("u [m/s]")
    axes_prof[0].set_title("Centerline Velocity Profile $u(0, y)$")
    axes_prof[0].legend(fontsize=8)
    axes_prof[0].grid(alpha=0.3)

    axes_prof[1].plot(gy * 1e3, ftle_true[:, mid_col], "k-", lw=2.2, label="Ground Truth FTLE")
    axes_prof[1].plot(gy * 1e3, ftle_coarse[:, mid_col], "b--o", ms=3, label="Coarse FTLE")
    axes_prof[1].plot(gy * 1e3, ftle_nn[:, mid_col], "r-", lw=1.8, label="Hybrid NO Exact FTLE")
    axes_prof[1].set_xlabel("y [mm]")
    axes_prof[1].set_ylabel("FTLE [1/s]")
    axes_prof[1].set_title("Centerline FTLE Profile $\\sigma(0, y)$")
    axes_prof[1].legend(fontsize=8)
    axes_prof[1].grid(alpha=0.3)
    plt.tight_layout()

    vmax_ftle = float(np.percentile(ftle_true, 99))
    fig_cmp, axes_cmp = plt.subplots(1, 3, figsize=(13, 3.6))
    im0 = axes_cmp[0].contourf(xx * 1e3, yy * 1e3, ftle_true, levels=20, cmap="inferno", vmin=0, vmax=vmax_ftle)
    axes_cmp[0].set_title("Ground Truth FTLE")
    axes_cmp[1].contourf(xx * 1e3, yy * 1e3, np.clip(ftle_coarse, 0, vmax_ftle), levels=20, cmap="inferno", vmin=0, vmax=vmax_ftle)
    axes_cmp[1].set_title(f"Coarse FTLE (RMSE={ftle_rmse_c:.2f})")
    axes_cmp[2].contourf(xx * 1e3, yy * 1e3, np.clip(ftle_nn, 0, vmax_ftle), levels=20, cmap="inferno", vmin=0, vmax=vmax_ftle)
    axes_cmp[2].set_title(f"Hybrid NO FTLE (RMSE={ftle_rmse_nn:.2f})")
    plt.colorbar(im0, ax=axes_cmp[2], fraction=0.046)
    plt.tight_layout()

    metrics_md = mo.md(f"""
    ### 6. 3-Way Quantitative Comparison & Flow Insights

    | Method | Velocity RMSE [m/s] | Relative $L_2$ Error | FTLE RMSE [1/s] | Top-Decile LCS IoU |
    | :--- | :---: | :---: | :---: | :---: |
    | **OpenPIV + PIVPy (Coarse Reference)** | `{rmse_c:.5f}` | `{l2_c:.3f}` | `{ftle_rmse_c:.3f}` | `{iou_c:.3f}` |
    | **Hybrid Neural Operator (`openpiv-ftle`)** | `{rmse_nn:.5f}` | `{l2_nn:.3f}` | `{ftle_rmse_nn:.3f}` | `{iou_nn:.3f}` |
    """)

    mo.vstack([metrics_md, fig_prof, fig_cmp])


@app.cell
def _(mo):
    mo.md(r"""
    ### 6. What Insights Can We Extract on Real Experimental PIV Data?
    1. **Sub-Window Boundary Layer & Wall Shear Stress ($\tau_w$):** Querying `PhysicalDiagnostics.compute_wall_shear_stress` along curved `GridSDF` contours reveals separation and reattachment points ($\tau_w = 0$) inside the laser-glare zone where cross-correlation fails.
    2. **Sharp Lagrangian Coherent Structures (FTLE):** Differentiating directly through the GPU-batched RK4 flow map eliminates finite-difference grid noise, isolating repelling ($\Delta t > 0$) and attracting ($\Delta t < 0$) vortex boundaries.
    3. **Residence & Washout Time ($\tau_{\text{res}}$):** Tracking thousands of virtual fluid parcels across sliding bursts quantifies mixing, stagnation zones, and washout half-lives in cavities, wakes, or biomedical chambers.
    """)


if __name__ == "__main__":
    app.run()
