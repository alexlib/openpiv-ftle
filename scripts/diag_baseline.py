"""Reproduce CLI poiseuille case and log per-term losses + residual magnitudes."""
import numpy as np, torch, sys
from openpiv_ftle.benchmarks import PoiseuilleFlow, DoubleGyreFlow, SyntheticPIVGenerator
from openpiv_ftle.config import PreprocessConfig, TrainConfig
from openpiv_ftle.preprocess import interpolate_coarse_to_pixels, prewarp_frame_b, run_openpiv_multipass
from openpiv_ftle.sdf import GridSDF, compute_sdf_from_mask
from openpiv_ftle.train import PIVBurstDataset, train_operator, CoarseVelocityField
from openpiv_ftle.losses import vorticity_transport_loss, sample_wall_and_band_points

case = sys.argv[1] if len(sys.argv) > 1 else "poiseuille"
size = 256
if case == "poiseuille":
    flow = PoiseuilleFlow(); u_ref, dt = flow.u_max, 0.02
else:
    flow = DoubleGyreFlow(); u_ref, dt = flow.A*np.pi, 0.08
gen = SyntheticPIVGenerator(image_size=(size,size), density=0.03, glare_width_px=2.5, noise_std=1.5)
syn = gen.generate_sequence(flow, num_pairs=4, dt_phys=dt, u_ref=u_ref)
sc = syn.scaling
print("Re", sc.reynolds_number, "px per unit dimless vel", sc.vel_dimless_to_px_shift(1,0))
static = (syn.fluid_mask == 0) if np.any(syn.fluid_mask == 0) else None
wb, cd = [], []
for fa, fb in zip(syn.frames_a, syn.frames_b):
    x, y, u, v, chc = run_openpiv_multipass(fa, fb, PreprocessConfig(windowsizes=(64,32), overlap=(32,16)), static_mask=static)
    ud, vd = interpolate_coarse_to_pixels((size,size), x, y, u, v)
    wb.append(prewarp_frame_b(fb, ud, vd))
    k = 1/(sc.pixels_per_meter*dt*u_ref); cd.append((ud*k, vd*k))
print("coarse dimless u range", cd[0][0].min(), cd[0][0].max(), "v range", cd[0][1].min(), cd[0][1].max())
phi = compute_sdf_from_mask(syn.fluid_mask); sdf = GridSDF(phi)
print("phi range", float(phi.min()), float(phi.max()))
# NS residual of the COARSE field alone (model=0)
class Zero(torch.nn.Module):
    def forward(self, xyt, z): return 0*xyt[..., :2] + 0*xyt[..., :2].sum()*0
cf = CoarseVelocityField(*cd[0])
torch.manual_seed(0)
if static is not None:
    xw, xb = sample_wall_and_band_points(sdf, 1024, 0.03, torch.device("cpu"))
    print("wall-pt |phi| median", float(sdf(xw[:, :2]).abs().median()), " coarse |u| at wall rms", float(cf(xw[:, :2]).pow(2).mean().sqrt()))
else:
    xb = torch.cat([torch.empty(1024,2).uniform_(-.9,.9), torch.empty(1024,1).uniform_(-1,1)],1)
ns, div = vorticity_transport_loss(Zero(), None, xb, sc.reynolds_number, coarse_vel_fn=cf)
print("coarse-only NS residual^2", float(ns), " div^2", float(div))
ds = PIVBurstDataset(syn.frames_a, wb, cd)
model, h = train_operator(ds, sdf, sc, TrainConfig(total_epochs=15, warmup_epochs=3), device="cpu")
for k_, v_ in h.items(): print(k_, [f"{a:.3g}" for a in v_[::3]])
with torch.no_grad():
    z = model.encode_frames(ds[0]["burst"][None])
    g = torch.stack(torch.meshgrid(torch.linspace(-.6,.6,40), torch.linspace(-.9,.9,40), indexing="ij"), -1).reshape(-1,2)
    r = model(torch.cat([g, torch.zeros(len(g),1)],1), z)
print("residual |du| rms (dimless) at t=0:", float(r.pow(2).mean().sqrt()), "-> px", float(r.pow(2).mean().sqrt())*sc.vel_dimless_to_px_shift(1,0)[0])
