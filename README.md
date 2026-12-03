# `openpiv-ftle`

**Physics-Informed Hybrid Neural Operator for Continuous PIV & Lagrangian Diagnostics**

Traditional Particle Image Velocimetry (PIV) tools (OpenPIV, PIVlab) output discrete, window-averaged velocity grids (e.g., $16\times 16$ or $32\times 32$ px), which smear thin boundary layers and introduce discretization noise when computing spatial derivatives. Meanwhile, pure deep-learning optical flow struggles with large bulk displacements, near-wall laser glare, and lacks continuous spatio-temporal differentiability.

`openpiv-ftle` bridges **OpenPIV** and **PIVPy** with a continuous **Spatio-Temporal Hybrid Neural Operator** $\mathbf{u}_\theta(x, y, t; z)$ to recover sub-window boundary layers and extract mesh-free Lagrangian and wall diagnostics directly from PIV image sequences—**without ground-truth velocity labels**.

---

## Core Idea & Architecture

1. **OpenPIV + PIVPy Coarse Pre-Processing (`preprocess.py`, `sdf.py`)**
   - Background glare estimation/subtraction and static wall masking.
   - Multi-pass cross-correlation with window deformation (`openpiv.windef`) exported to canonical `pivpy` `xarray.Dataset` (`.nc` / `.zarr`).
   - Backward pre-warping ($I_{t+1} \to \tilde{I}_{t+1}$) so the neural operator only learns small residual corrections ($< 2$ px).
   - Smooth, differentiable Signed Distance Function (`GridSDF`) from arbitrary experimental obstacle masks.

2. **Spatio-Temporal Hybrid Neural Operator (`model.py`, `losses.py`, `train.py`)**
   - **Branch Network**: Hybrid Conv2d + 2D Fourier Neural Operator (`SpectralConv2d`) encodes image bursts into a global flow latent $z$.
   - **Trunk Network**: Smooth multi-scale Fourier feature encoding + $C^\infty$ `GELU` MLP maps continuous $(x, y, t)$ to residual velocity $(\Delta u, \Delta v)$, initialized at zero so $\mathbf{u}_{\text{total}} = \mathbf{u}_{\text{coarse}} + \mathbf{u}_\theta$ refines the OpenPIV baseline.
   - **Unsupervised + Physics-Informed Losses**:
     - $\mathcal{L}_{\text{photo}}$: Masked Charbonnier photometric warping loss in the fluid domain.
     - $\mathcal{L}_{\text{div}}$: Exact incompressibility ($\partial u/\partial x + \partial v/\partial y = 0$).
     - $\mathcal{L}_{\text{wall}}$: Native no-slip condition ($\mathbf{u} = \mathbf{0}$ on $\phi = 0$).
     - $\mathcal{L}_{\text{NS}}$: Pressure-free 2D Navier–Stokes vorticity transport PDE inside the particle-sparse near-wall glare gap ($0 < \phi < \delta$).

3. **Mesh-Free Analytical Diagnostics (`diagnostics.py`)**
   - **Wall Shear Stress ($\tau_w = \mu \, \partial u_t / \partial n$)** along curved boundaries via `torch.autograd` and `GridSDF` normals.
   - **Exact FTLE & Lagrangian Coherent Structures (LCS)** via `torch.autograd` through a GPU-batched, SDF-bounded RK4 flow map (forward repelling & backward attracting ridges).
   - **Residence / Washout Time ($\tau_{\text{res}}$)** via parallel parcel escape tracking across sliding time windows.

4. **Analytical Ground-Truth Benchmarks & 3-Way Comparison (`benchmarks.py`, `compare.py`)**
   - Canonical flows with exact analytical velocity, WSS, FTLE, and/or washout time: **Plane Poiseuille**, **Circular Taylor–Couette**, and **Unsteady Double-Gyre**.
   - Realistic synthetic PIV image generator with controllable particle size, seeding density, near-wall laser glare, and sensor noise for side-by-side comparison of **Ground Truth**, **OpenPIV + PIVPy Coarse Reference**, and **Hybrid Neural Operator**.

---

## Quickstart

```bash
# Install dependencies (including local editable openpiv-python & pivpy)
uv sync

# Run unit tests
uv run pytest -v

# Run CLI benchmark
uv run openpiv-ftle benchmark --case poiseuille --epochs 15 --size 256

# Launch the interactive marimo walkthrough notebook
uv run marimo edit notebooks/openpiv_ftle_walkthrough.py
```

---

## Repository Structure

```text
openpiv-ftle/
├── PLAN.md                                # Original architectural design & equations
├── pyproject.toml                         # uv / PEP 621 project & dependencies
├── src/openpiv_ftle/
│   ├── config.py                          # ScalingConfig, PreprocessConfig, TrainConfig
│   ├── sdf.py                             # compute_sdf_from_mask & differentiable GridSDF
│   ├── preprocess.py                      # OpenPIV multipass, PIVPy NetCDF/Zarr, pre-warping
│   ├── model.py                           # FNO2d Branch + Fourier-encoded GELU Trunk
│   ├── losses.py                          # L_photo, L_div, L_wall, L_NS
│   ├── train.py                           # 2-phase curriculum training loop
│   ├── diagnostics.py                     # Autograd WSS, bounded RK4, exact FTLE, washout time
│   ├── benchmarks.py                      # Poiseuille, Taylor-Couette, Double-Gyre & synthetic PIV
│   ├── compare.py                         # Coarse OpenPIV+PIVPy baseline & error metrics
│   └── cli.py                             # openpiv-ftle CLI
├── tests/                                 # Pytest verification suite
└── notebooks/
    ├── openpiv_ftle_walkthrough.py        # Interactive marimo walkthrough
    └── validation_pivpy.ipynb             # Jupyter validation notebook
```
