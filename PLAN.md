Here is the complete, self-contained `PLAN.md` combining our entire architectural discussion, equations, engineering caveats, and PyTorch code snippets—including a dedicated post-processing module for **Residence / Washout Time**, **FTLE**, and **Wall Shear Stress** integrated with **OpenPIV** and **PIVPу**.

---

markdown

````
# Project Plan: Physics-Informed Hybrid Neural Operator for Continuous PIV & Lagrangian Diagnostics

## 1. Executive Summary & Core Vision
Traditional Particle Image Velocimetry (PIV) tools (OpenPIV, PIVlab) output discrete, window-averaged velocity grids (e.g., 16×16 or 32×32 px), which smear thin boundary layers and introduce discretization noise when computing spatial derivatives. Meanwhile, pure deep-learning optical flow struggles with large bulk displacements, wall glare, and lacks continuous spatio-temporal differentiability.

**Our Solution:** A **Coarse-to-Fine Physics-Informed Hybrid Neural Operator** that bridges OpenPIV/PIVPу with continuous neural operator learning:
1. **OpenPIV + PIVPу** handles large-displacement cross-correlation, outlier filtering, background glare removal, and binary wall masking.
2. **A Spatio-Temporal Hybrid Neural Operator** $\mathbf{u}_\theta(x, y, t)$ (FNO spectral branch + smooth coordinate MLP trunk) learns the continuous residual velocity field directly from real experimental images **without ground-truth labels**.
3. **Physics-Informed Boundary & Near-Wall Losses** (No-Slip Wall Loss + 2D Vorticity Transport PDE residual) bridge the particle-sparse, laser-glare zone near solid obstacles.
4. **Mesh-Free Analytical Post-Processing** extracts high-order fluid mechanics diagnostics directly via `torch.autograd` and GPU-batched Runge-Kutta (RK4) integration:
   * **Wall Shear Stress ($\tau_w$)** along smooth curved boundaries.
   * **Finite-Time Lyapunov Exponents (FTLE)** & Lagrangian Coherent Structures (LCS).
   * **Residence Time / Washout Time ($\tau_{\text{res}}$)** distributions for fluid parcels.

---

## 2. System Architecture & Pipeline

```text
[Raw PIV Image Sequence] 
       │
       ▼
[1. OpenPIV & PIVPy Pre-Processing]
  ├─ Background subtraction (min-intensity) & solid geometry masking
  ├─ Multi-pass cross-correlation (64x64 -> 32x32) + SNR/median filtering
  ├─ Compute Signed Distance Function (SDF) from wall mask
  └─ Pre-warp Frame I_{t+1} -> \tilde{I}_{t+1} (reduces residual shift to < 2 px)
       │
       ▼
[2. Spatio-Temporal Hybrid Neural Operator Training (500-1000 frames)]
  ├─ Branch Network: Fourier Neural Operator (FNO) encodes image window
  ├─ Trunk Network: Smooth GELU/SiLU MLP takes continuous (x, y, t)
  └─ Composite Unsupervised + Physics Loss:
       ├─ L_photo : Masked Charbonnier warping loss (fluid domain only)
       ├─ L_div   : Exact incompressibility (\partial u/\partial x + \partial v/\partial y = 0)
       ├─ L_wall  : Native no-slip condition (\mathbf{u} = 0 at \phi(x,y) = 0)
       └─ L_NS    : 2D Vorticity Transport PDE in near-wall glare gap (0 < \phi < \delta)
       │
       ▼
[3. Amortized Inference & Direct Analytical Diagnostics (Remaining 19,500+ frames)]
  ├─ Wall Shear Stress (\tau_w = \mu \partial u_t / \partial n) via autograd
  ├─ Batched RK4 Pathline Integration with SDF wall-sliding/stopping
  ├─ Exact FTLE Fields via autograd through the RK4 flow map
  └─ Residence / Washout Time (\tau_{res}) via parallel particle escape tracking
```

---

## 3. Repository & Codebase Structure

```text
piv-neural-operator/
├── data/
│   ├── raw_images/               # Experimental PIV image pairs / time-resolved bursts
│   └── openpiv_preprocessed/     # Exported NetCDF (.nc) via PIVPy + SDF maps
├── src/
│   ├── preprocess_openpiv.py     # OpenPIV coarse pass, PIVPy NetCDF export, SDF generation
│   ├── model.py                  # FNO Branch + Coordinate Trunk + SDF Wall Wrapper
│   ├── losses.py                 # Masked Photometric, Divergence, No-Slip, and NS Vorticity Losses
│   ├── train.py                  # Unsupervised + Physics-Informed training loop
│   └── diagnostics.py            # Autograd WSS, RK4 Trajectories, Exact FTLE, Washout Time
└── notebooks/
    └── validation_pivpy.ipynb    # Compare coarse PIVPy fields vs. continuous operator outputs
```

---

## 4. Implementation Modules & Code Snippets

### Module A: OpenPIV, PIVPy & Signed Distance Function (`src/preprocess_openpiv.py`)
Use OpenPIV for bulk motion removal and PIVPу (`pivpy.io`, `pivpy.pivpy`) to manage structured `xarray` datasets and compute the smooth Signed Distance Function (SDF) for arbitrary experimental obstacles.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from openpiv import pyprocess, validation, filters, tools
from pivpy import pivpy, io

def compute_sdf_from_mask(fluid_mask_np, domain_scale=1.0):
    """
    Converts a binary mask (1 = fluid, 0 = solid obstacle) into a smooth SDF grid.
    phi > 0 in fluid | phi == 0 on wall | phi < 0 inside solid.
    """
    dist_fluid = distance_transform_edt(fluid_mask_np)
    dist_solid = distance_transform_edt(1 - fluid_mask_np)
    phi_px = dist_fluid - dist_solid
    # Normalize pixel distance to match [-1, 1] coordinate domain
    phi_norm = phi_px / (fluid_mask_np.shape[0] / (2.0 * domain_scale))
    return torch.tensor(phi_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

class GridSDF(nn.Module):
    """Differentiable SDF wrapper for arbitrary experimental masks."""
    def __init__(self, phi_grid):
        super().__init__()
        self.register_buffer("phi_grid", phi_grid) # [1, 1, H, W]

    def forward(self, xy):
        # xy: [N, 2] in [-1, 1]
        grid = xy.view(1, -1, 1, 2)
        phi = F.grid_sample(self.phi_grid, grid, mode='bicubic', align_corners=True)
        return phi.view(-1, 1)

    def get_normal(self, xy):
        xy_req = xy.clone().detach().requires_grad_(True)
        phi = self.forward(xy_req)
        grad_phi = torch.autograd.grad(phi.sum(), xy_req, create_graph=True)[0]
        return grad_phi / (torch.norm(grad_phi, dim=-1, keepdim=True) + 1e-12)
```

---

### Module B: Spatio-Temporal Hybrid Neural Operator (`src/model.py`)
Combines a spectral encoder branch with a $C^\infty$-smooth (`GELU`) coordinate trunk taking continuous $(x, y, t)$. **Avoid `ReLU`**, as piecewise-linear activations destroy second-order derivatives needed for Navier-Stokes residuals and FTLE.

```python
class SpatioTemporalPIVOperator(nn.Module):
    def __init__(self, in_frames=3, latent_dim=128):
        super().__init__()
        # Spectral / Convolutional Branch Encoder (replace/augment with FNO2d blocks)
        self.branch = nn.Sequential(
            nn.Conv2d(in_frames, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        # Continuous Coordinate Trunk: (x, y, t) -> latent_dim
        self.trunk = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim)
        )
        self.head = nn.Linear(latent_dim, 2) # Outputs dimensionless residual (du, dv)

    def encode_frames(self, image_burst):
        return self.branch(image_burst) # [B, latent_dim]

    def forward(self, xyt, z):
        """
        xyt: [N, 3] continuous coordinates normalized to [-1, 1]
        z:   [1, latent_dim] global flow encoding
        """
        return self.head(self.trunk(xyt) * z)
```

---

### Module C: Unsupervised + Physics-Informed Loss Functions (`src/losses.py`)
Includes:
1. **Masked Photometric Warping Loss:** Ignores solid interiors and laser glare buffers (`phi < buffer_width`).
2. **Native No-Slip Wall Loss:** Enforces $\mathbf{u}(x_w, y_w, t) = \mathbf{0}$ directly on $\phi = 0$.
3. **2D Navier-Stokes Vorticity Transport Residual:** Pressure-free PDE applied inside the particle-sparse near-wall gap ($0 < \phi < \delta$).

```python
def charbonnier_loss(diff, eps=1e-3):
    return torch.sqrt(diff * diff + eps * eps)

def sample_wall_and_band_points(sdf_model, num_points, band_width, device):
    """Projects random coordinates onto phi=0 (wall) and 0 < phi < band_width (glare gap)."""
    xy = torch.empty((num_points, 2), device=device).uniform_(-1.0, 1.0)
    for _ in range(3): # Newton projection to surface
        phi = sdf_model(xy)
        n = sdf_model.get_normal(xy)
        xy = xy - phi * n

    xy_wall = xy.detach()
    n_wall = sdf_model.get_normal(xy_wall).detach()
    d = torch.empty((num_points, 1), device=device).uniform_(1e-4, band_width)
    xy_band = (xy_wall + d * n_wall).detach()

    t_rand = torch.empty((num_points, 1), device=device).uniform_(-1.0, 1.0)
    return torch.cat([xy_wall, t_rand], dim=-1), torch.cat([xy_band, t_rand], dim=-1)

def compute_vorticity_transport_loss(model, z, xyt_band, reynolds_number):
    """Pressure-free 2D Navier-Stokes residual in the particle-sparse near-wall gap."""
    xyt = xyt_band.clone().detach().requires_grad_(True)
    vel = model(xyt, z)
    u, v = vel[:, 0:1], vel[:, 1:2]

    grads_u = torch.autograd.grad(u.sum(), xyt, create_graph=True)[0]
    grads_v = torch.autograd.grad(v.sum(), xyt, create_graph=True)[0]
    du_dx, du_dy, _ = grads_u[:, 0:1], grads_u[:, 1:2], grads_u[:, 2:3]
    dv_dx, dv_dy, _ = grads_v[:, 0:1], grads_v[:, 1:2], grads_v[:, 2:3]

    loss_div = torch.mean((du_dx + dv_dy) ** 2)
    omega = dv_dx - du_dy

    grads_w = torch.autograd.grad(omega.sum(), xyt, create_graph=True)[0]
    dw_dx, dw_dy, dw_dt = grads_w[:, 0:1], grads_w[:, 1:2], grads_w[:, 2:3]
    d2w_dx2 = torch.autograd.grad(dw_dx.sum(), xyt, create_graph=True)[0][:, 0:1]
    d2w_dy2 = torch.autograd.grad(dw_dy.sum(), xyt, create_graph=True)[0][:, 1:2]

````

Use code with caution.

res_ns = dw_dt + (u * dw_dx + v * dw_dy) - (1.0 / reynolds_number) * (d2w_dx2 + d2w_dy2)  
return torch.mean(res_ns ** 2) + loss_div  
```

---

Module D: Direct Analytical Diagnostics (`src/diagnostics.py`)

Once trained on the first ~500 frames, run this module across all remaining frames to extract **Wall Shear Stress**, **Exact FTLE**, and **Residence / Washout Time**.

```python  
class PhysicalDiagnostics:  
def **init**(self, model, sdf_model, mu=1e-3, U_ref=1.0, L_ref=1.0):  
self.model = model  
self.sdf = sdf_model  
self.mu = mu  
self.U_ref = U_ref  
self.L_ref = L_ref

def compute_wall_shear_stress(self, z, wall_xy, t_val=0.0):  
"""  
Computes exact Wall Shear Stress tau_w = mu * (du_t / dn) along curved walls.  
"""  
N = wall_xy.shape[0]  
t_col = torch.full((N, 1), t_val, device=wall_xy.device)  
xyt = torch.cat([wall_xy, t_col], dim=-1).requires_grad_(True)

# Convert dimensionless velocity back to physical units  
vel_phys = self.model(xyt, z) * self.U_ref  
u, v = vel_phys[:, 0:1], vel_phys[:, 1:2]

# Spatial Jacobian scaled by physical domain half-length L_ref  
grad_u = torch.autograd.grad(u.sum(), xyt, create_graph=False, retain_graph=True)[0][:, :2] / self.L_ref  
grad_v = torch.autograd.grad(v.sum(), xyt, create_graph=False)[0][:, :2] / self.L_ref

# Outward unit normal n = (nx, ny) and tangent t = (-ny, nx)  
n = self.sdf.get_normal(wall_xy)  
nx, ny = n[:, 0:1], n[:, 1:2]  
tx, ty = -ny, nx

# Directional derivative of tangential velocity along wall normal  
du_dn = grad_u[:, 0:1] * nx + grad_u[:, 1:2] * ny  
dv_dn = grad_v[:, 0:1] * nx + grad_v[:, 1:2] * ny  
dut_dn = du_dn * tx + dv_dn * ty

tau_w = self.mu * dut_dn  
return tau_w # [N, 1] in Pascals

def integrate_rk4_bounded(self, z, init_xy, t_start, t_end, dt, enable_grad=False):  
"""  
Batched RK4 pathline integrator with differentiable SDF wall-penetration guard.  
"""  
pos = init_xy.clone().detach().requires_grad_(enable_grad)  
pos0 = pos  
t = t_start  
num_steps = int(round((t_end - t_start) / dt))  
paths = [pos]

def get_vel(xy, curr_t):  
t_col = torch.full((xy.shape[0], 1), curr_t, device=xy.device)  
return self.model(torch.cat([xy, t_col], dim=-1), z)

for _ in range(num_steps):  
k1 = get_vel(pos, t)  
k2 = get_vel(pos + 0.5 * dt * k1, t + 0.5 * dt)  
k3 = get_vel(pos + 0.5 * dt * k2, t + 0.5 * dt)  
k4 = get_vel(pos + dt * k3, t + dt)  
pos = pos + (dt / 6.0) * (k1 + 2_k2 + 2_k3 + k4)  
t += dt

# Soft projection guard prevents numerical drift into solid walls  
phi = self.sdf(pos)  
penetration = F.relu(-phi)  
if torch.any(penetration > 0):  
pos = pos + (penetration + 1e-5) * self.sdf.get_normal(pos)  
paths.append(pos)

return torch.stack(paths, dim=0), pos0

def compute_exact_ftle(self, z, seed_xy, t_start, t_end, dt):  
"""  
Computes Finite-Time Lyapunov Exponents (FTLE) via autograd through RK4.  
High FTLE ridges reveal Lagrangian Coherent Structures (vortex boundaries).  
"""  
paths, pos0 = self.integrate_rk4_bounded(z, seed_xy, t_start, t_end, dt, enable_grad=True)  
pos_end = paths[-1]

grad_x = torch.autograd.grad(pos_end[:, 0].sum(), pos0, retain_graph=True)[0]  
grad_y = torch.autograd.grad(pos_end[:, 1].sum(), pos0)[0]  
J = torch.stack([grad_x, grad_y], dim=1) # Flow map Jacobian [N, 2, 2]

# Right Cauchy-Green strain tensor C = J^T * J  
C = torch.bmm(J.transpose(1, 2), J)  
max_eig = torch.linalg.eigvalsh(C)[:, -1]  
T_phys = abs(t_end - t_start) * (self.L_ref / self.U_ref)  
ftle = (1.0 / (2.0 * T_phys)) * torch.log(torch.clamp(max_eig, min=1e-12))  
return ftle

@torch.no_grad()  
def compute_residence_washout_time(self, z_sequence, seed_xy, roi_bounds, dt_norm, dt_phys):  
"""  
Tracks 10,000+ virtual fluid parcels across sliding time windows to compute  
exact Residence / Washout Time (time until each parcel exits the Region of Interest).

roi_bounds: tuple (x_min, x_max, y_min, y_max) in normalized [-1, 1] coordinates  
"""  
N = seed_xy.shape[0]  
device = seed_xy.device  
pos = seed_xy.clone()  
residence_time = torch.zeros(N, device=device)  
active_mask = torch.ones(N, dtype=torch.bool, device=device)  
x_min, x_max, y_min, y_max = roi_bounds

for z in z_sequence:  
# Step across normalized window t in [-1, 1]  
paths, _ = self.integrate_rk4_bounded(z, pos, t_start=-1.0, t_end=1.0, dt=dt_norm)  
for step_pos in paths[1:]:  
inside = (  
(step_pos[:, 0] >= x_min) & (step_pos[:, 0] <= x_max) &  
(step_pos[:, 1] >= y_min) & (step_pos[:, 1] <= y_max)  
)  
still_in = active_mask & inside  
residence_time[still_in] += dt_phys  
active_mask = still_in

pos = paths[-1]  
if not torch.any(active_mask):  
break # All parcels have washed out

# Washout curve: fraction of original fluid parcels remaining vs. time  
return residence_time, active_mask  
```

---

5. Step-by-Step Execution Roadmap

Phase 1: Baseline & Pre-Warping (OpenPIV + PIVPу)

1. **Background & Masking:** Generate a minimum-intensity background image across your sequence to strip out static laser glare. Create a binary `fluid_mask` (`1` = fluid, `0` = solid).
2. **Coarse Displacement Field:** Run OpenPIV multi-pass cross-correlation (`64x64` $\rightarrow$ `32x32` windows, 50% overlap) and store the output in a PIVPу `xarray.Dataset` (`.nc`).
3. **Pre-Warp Images:** Interpolate OpenPIV's coarse velocity field onto the full pixel grid and backward-warp $I_{t+1} \rightarrow \tilde{I}_{t+1}$ so remaining displacements are $< 2$ pixels.
4. **Build GridSDF:** Pass `fluid_mask` into `compute_sdf_from_mask` to initialize `GridSDF`.

Phase 2: Training on Calibration Subset (~500 Image Bursts)

1. **Normalize Consistently:** Scale coordinates $(x, y)$ by domain half-length $L_{\text{ref}}$, time $t$ by $L_{\text{ref}} / U_{\text{ref}}$, and velocities by $U_{\text{ref}}$ so the Reynolds number $Re = U_{\text{ref}} L_{\text{ref}} / \nu$ matches your physical fluid.
2. **Curriculum Loss Schedule:**
    - **Epochs 1–20:** Train with `L_photo + 0.1 * L_div + 0.2 * L_wall` (locks bulk particle motion).
    - **Epochs 21–100:** Ramp `lambda_wall` to `2.0–5.0` and activate `0.05 * L_NS` inside the 3-pixel near-wall glare gap (`band_width = 0.03`).
3. **Sanity Check:** Verify that predicted residual corrections $|\Delta \mathbf{u}|$ stay within `0–3 pixels` and that wall velocity drops smoothly to $< 10^{-3} U_{\text{ref}}$ at $\phi = 0$.

Phase 3: Production Inference & Diagnostics (Full 20,000+ Frame Dataset)

1. **Wall Shear Stress ($\tau_w$):** Query `compute_wall_shear_stress` at 500 sub-pixel points along your curved obstacle across all frames to get instantaneous and phase-averaged $\tau_w(s, t)$ distributions (identifying flow separation/reattachment points where $\tau_w = 0$).
2. **FTLE & Vortex Structures:** Seed a dense `512x512` grid of virtual tracers and run `compute_exact_ftle` forward in time (repelling LCS) and backward in time (`dt < 0`, attracting LCS).
3. **Washout & Residence Time ($\tau_{\text{res}}$):** Seed 50,000 virtual parcels inside cavities, recirculation zones, or aneurysms/chambers, run `compute_residence_washout_time` across sliding windows, and plot the washout decay curve $N_{\text{remaining}}(t) / N_0$ and spatial residence-time maps.

```

<FollowUp>
Once you move to your development environment, let me know if you'd like:
* A **complete `train.py` script** wired to load a **PIVPу NetCDF (`.nc`) file** and raw TIFF/PNG images
* Help **calibrating the dimensionless normalization** (\(L_{\text{ref}}, U_{\text{ref}}, Re\)) for your specific camera magnification and frame rate (\(\Delta t\))
</FollowUp>
```