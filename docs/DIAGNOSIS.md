# Why the first version did not work, and what changed

Benchmarks: 256×256 synthetic images, 4 pairs for the steady flows (11 for the double gyre), on CPU.
Relative L2 errors are measured inside the fluid; "near wall" means within one 32 px window of a wall.

## What went wrong in v1

1. **Physics residual applied to an interpolated PIV grid.** `L_NS` was evaluated on
   `u_coarse + u_theta`, where `u_coarse` is a bicubic `grid_sample` of a spline through
   32 px PIV vectors. Its third derivatives (∇²ω) are interpolation noise. With the network
   at zero, the residual is already 7.8×10⁵ for Poiseuille (exact flow: 0). Weighted by 0.005,
   it outweighed the other terms, and the network distorted itself (86 px residual) trying
   to cancel noise it cannot represent. Poiseuille relL2 went to 13.6.
2. **No background subtraction in the CLI or notebook.** The raw frames carried a background
   of 25 plus a 140-count glare strip, so OpenPIV's peak-to-peak S/N was about 1.0.
   Taylor–Couette failed validation outright.
3. **The time coordinate was never trained.** Every photometric sample used t = 0 for every
   pair, but FTLE then integrated the field over times the data never covered (unsteady double gyre).
4. **Pre-warp + residual approximation.** `Ĩ_b(x+s) = I_b(x + s + d_c(x+s))` makes the learned
   shift implicit. The true residual after pre-warp reaches 4.5 px at the walls, more than the
   ~1 px basin of the particle-image photometric loss.
5. **`L_reg` pulled the residual toward zero,** which means toward the smeared PIV profile.
6. **Stationary-wall no-slip.** u = 0 was imposed on every wall, which is wrong for the
   rotating inner Taylor–Couette cylinder.
7. **Benchmark bugs.** The double-gyre v component lacked the factor 2 from the y-stretch
   (so ∇·u ≠ 0 in image coordinates). Synthetic particles moved by forward Euler, not along
   pathlines. Pixel scaling had a W vs W−1 mismatch (0.4%).
8. **Budget.** 15 epochs × 4 pairs = 60 optimiser steps.

## v2 (`field.py`, `assim.py`, `bench2.py`)

- One smooth network represents the **full** velocity u(x̂, ŷ, t̂). Every physics term and
  every diagnostic differentiates only this function.
- **Photometric loss on the raw (background-subtracted) frames:** I_a(X(t_m − dt/2)) = I_b(X(t_m + dt/2)).
  The pathline is integrated through the network with RK2 half-steps from each pair midpoint,
  at that pair's real time. Pre-warping is no longer needed. The PIV fit gives the initial
  guess, and a blur schedule (σ = 1.5 → 0.75 → 0 px) widens the basin.
- **PIV data as a forward model:** each OpenPIV vector is matched to the fluid-weighted mean
  displacement of the field over its 32 px window. This anchors the field without biasing
  sub-window structure.
- Moving-wall no-slip (`wall_velocity=`), Adam + OneCycle, 600 fit + 2400 refine steps (~7 min on CPU).

## Results (OpenPIV → assimilated field)

| case | velocity relL2 | near-wall relL2 | WSS rel. error | FTLE RMSE (1/s) |
|---|---|---|---|---|
| Poiseuille | 0.091 → 0.0020 | 0.245 → 0.0055 | 0.13 → 0.11 | 1.46 → 0.12 |
| Taylor–Couette (moving wall) | 0.263 → 0.0096 | 0.263 → 0.0096 | 0.40 → 0.36 | 1.26 → 0.26 |
| Double gyre (ε = 0.25, T = 4 s) | 0.235 → 0.034 | – | – | 0.18 → 0.013 (LCS IoU 0.35 → 0.93) |

![](ftle_benchmark.png)

## Open issue: wall shear stress

Velocity is accurate to within 4 px of the wall (gradient within 1–2%). Inside the
particle-free glare gap (last ~3 px), the slope overshoots by ~10%, and the field's zero
crossing sits 0.27 px inside the fluid. That is the pixel-mask SDF wall position. WSS is
therefore limited by sub-pixel wall localisation and by the unconstrained profile in the
gap, not by the bulk fit. For Taylor–Couette the exact analytic wall did not reduce the 36%
error, so the cause there is the gap profile near curved and moving walls. Candidate fixes:
a hard no-slip constraint, u = u_wall + φ·N(x); weighting NS collocation into the band;
or a narrower glare buffer.

Reproduce: `uv run openpiv-ftle benchmark2 --case all`. Diagnostic scripts are in `scripts/`.
