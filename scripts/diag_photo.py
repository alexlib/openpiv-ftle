"""Is the photometric objective minimised at the true residual? Oracle test."""
import numpy as np, torch
from openpiv_ftle.benchmarks import PoiseuilleFlow, SyntheticPIVGenerator
from openpiv_ftle.config import PreprocessConfig
from openpiv_ftle.preprocess import interpolate_coarse_to_pixels, prewarp_frame_b, run_openpiv_multipass
from openpiv_ftle.sdf import GridSDF, compute_sdf_from_mask
from openpiv_ftle.train import PIVBurstDataset
from openpiv_ftle.losses import photometric_warping_loss

flow = PoiseuilleFlow(); u_ref, dt = flow.u_max, 0.02; size=256
gen = SyntheticPIVGenerator(image_size=(size,size), density=0.03, glare_width_px=2.5, noise_std=1.5)
syn = gen.generate_sequence(flow, num_pairs=1, dt_phys=dt, u_ref=u_ref); sc = syn.scaling
fa, fb = syn.frames_a[0], syn.frames_b[0]
x, y, u, v, chc = run_openpiv_multipass(fa, fb, PreprocessConfig(windowsizes=(64,32), overlap=(32,16)), static_mask=syn.fluid_mask==0)
ud, vd = interpolate_coarse_to_pixels((size,size), x, y, u, v)
k = 1/(sc.pixels_per_meter*dt*u_ref)
uc = torch.tensor(ud*k)
wb = prewarp_frame_b(fb, ud, vd)
ds = PIVBurstDataset([fa],[wb],[(ud*k, vd*k)]); it = ds[0]
sdf = GridSDF(compute_sdf_from_mask(syn.fluid_mask))
# true dimless u on pixel grid (rows top->bottom)
yy = np.linspace(1, -1, size)*flow.l_ref
ut = flow.velocity_phys(np.zeros(size), yy)[0]/u_ref
ut_img = np.broadcast_to(ut[:,None], (size,size)).astype(np.float32)
res_true = ut_img - ud*k
print("true residual (px) rms in fluid:", np.sqrt(np.mean((res_true*12.8)[syn.fluid_mask>0]**2)), " max", np.abs(res_true*12.8)[syn.fluid_mask>0].max())
from openpiv_ftle.train import CoarseVelocityField
oracle_field = CoarseVelocityField(res_true, np.zeros_like(res_true))
class Oracle(torch.nn.Module):
    def __init__(s, a): super().__init__(); s.a=a
    def forward(s, xyt, z): return s.a*oracle_field(xyt[:, :2])
for a in [-1, 0, 0.5, 1.0, 1.5, 2.0]:
    torch.manual_seed(1)
    L = np.mean([float(photometric_warping_loss(Oracle(a), None, it["frame_a"][None], it["frame_b_warped"][None], sdf, sc, 4096, 0.03)) for _ in range(5)])
    print(f"residual scale {a:+.1f}: L_photo = {L:.5f}")
# Dense residual image check (no sampling noise): |I_a - Ib_warped| after pre-warp, in fluid
fl = syn.fluid_mask>0
print("dense mean|Ia-Ib| raw", np.abs(fa-fb)[fl].mean()/255, " after coarse prewarp", np.abs(fa-wb)[fl].mean()/255)
from openpiv_ftle.preprocess import prewarp_frame_b as pw
wt = pw(fb, ut_img/k, np.zeros_like(ut_img))
print("after TRUE-field prewarp", np.abs(fa-wt)[fl].mean()/255)
