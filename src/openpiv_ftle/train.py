"""Unsupervised + physics-informed curriculum training loop for SpatioTemporalPIVOperator."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import ScalingConfig, TrainConfig
from .losses import (
    no_slip_wall_loss,
    photometric_warping_loss,
    sample_wall_and_band_points,
    vorticity_transport_loss,
)
from .model import SpatioTemporalPIVOperator
from .sdf import GridSDF, phys_to_grid_sample


class CoarseVelocityField(nn.Module):
    """Differentiable bicubic wrapper around dense coarse OpenPIV velocity fields."""

    def __init__(self, u_dense_dimless: np.ndarray, v_dense_dimless: np.ndarray) -> None:
        super().__init__()
        uv = np.stack([u_dense_dimless, v_dense_dimless], axis=0).astype(np.float32)
        self.register_buffer("uv_grid", torch.from_numpy(uv).unsqueeze(0))  # [1, 2, H, W]

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """Query dimensionless coarse velocity (u, v) at physical [-1, 1]^2 coords xy: [N, 2]."""
        gs_xy = phys_to_grid_sample(xy).view(1, -1, 1, 2)
        sampled = F.grid_sample(
            self.uv_grid,
            gs_xy,
            mode="bicubic",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.view(2, -1).transpose(0, 1)


class PIVBurstDataset(Dataset):
    """Dataset of image bursts and pre-warped pairs for unsupervised operator training."""

    def __init__(
        self,
        frames_a: Sequence[np.ndarray],
        frames_b_warped: Sequence[np.ndarray],
        coarse_uv_dimless: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        if len(frames_a) != len(frames_b_warped):
            raise ValueError("frames_a and frames_b_warped must have equal length")
        if len(frames_a) == 0:
            raise ValueError("Dataset cannot be empty")

        self.frames_a = [self._norm_img(f) for f in frames_a]
        self.frames_b_warped = [self._norm_img(f) for f in frames_b_warped]
        self.coarse_uv = coarse_uv_dimless

    @staticmethod
    def _norm_img(img: np.ndarray) -> torch.Tensor:
        arr = np.asarray(img, dtype=np.float32)
        max_v = float(arr.max())
        if max_v > 1.0:
            arr = arr / max(max_v, 1e-6)
        return torch.from_numpy(arr)

    def __len__(self) -> int:
        return len(self.frames_a)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        prev_idx = max(0, idx - 1)
        burst = torch.stack(
            [self.frames_a[prev_idx], self.frames_a[idx], self.frames_b_warped[idx]],
            dim=0,
        )  # [3, H, W]
        item = {
            "burst": burst,
            "frame_a": self.frames_a[idx].unsqueeze(0),  # [1, H, W]
            "frame_b_warped": self.frames_b_warped[idx].unsqueeze(0),  # [1, H, W]
        }
        if self.coarse_uv is not None:
            u_c, v_c = self.coarse_uv[idx]
            uv = np.stack([u_c, v_c], axis=0).astype(np.float32)
            item["coarse_uv"] = torch.from_numpy(uv)
        return item


def train_operator(
    dataset: PIVBurstDataset,
    sdf_model: GridSDF,
    scaling: ScalingConfig,
    cfg: TrainConfig | None = None,
    device: torch.device | str | None = None,
) -> tuple[SpatioTemporalPIVOperator, dict[str, list[float]]]:
    """Train SpatioTemporalPIVOperator with the 2-phase physics-informed curriculum."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)

    if device is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    sdf_model = sdf_model.to(dev)
    model = SpatioTemporalPIVOperator(
        in_frames=cfg.in_frames,
        latent_dim=cfg.latent_dim,
        fno_width=cfg.fno_width,
        fno_modes=cfg.fno_modes,
        trunk_hidden_dim=cfg.trunk_hidden_dim,
        trunk_layers=cfg.trunk_layers,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.total_epochs, 1), eta_min=cfg.lr * 0.05
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    history: dict[str, list[float]] = {
        "total_loss": [],
        "photo_loss": [],
        "wall_loss": [],
        "div_loss": [],
        "ns_loss": [],
    }
    re_num = scaling.reynolds_number

    for epoch in range(1, cfg.total_epochs + 1):
        model.train()
        ep_total = ep_photo = ep_wall = ep_div = ep_ns = 0.0
        n_batches = 0

        if epoch <= cfg.warmup_epochs:
            lam_wall = cfg.lambda_wall_warmup
            lam_ns = 0.0
        else:
            progress = (epoch - cfg.warmup_epochs) / max(cfg.total_epochs - cfg.warmup_epochs, 1)
            lam_wall = cfg.lambda_wall_warmup + progress * (
                cfg.lambda_wall_final - cfg.lambda_wall_warmup
            )
            lam_ns = cfg.lambda_ns

        for batch in loader:
            burst = batch["burst"].to(dev)
            frame_a = batch["frame_a"].to(dev)
            frame_b_warped = batch["frame_b_warped"].to(dev)

            coarse_fn = None
            if "coarse_uv" in batch:
                uv_c = batch["coarse_uv"].squeeze(0).numpy()
                coarse_fn = CoarseVelocityField(uv_c[0], uv_c[1]).to(dev)

            optimizer.zero_grad()
            z = model.encode_frames(burst)

            l_photo = photometric_warping_loss(
                model=model,
                z=z,
                frame_a=frame_a,
                frame_b_warped=frame_b_warped,
                sdf_model=sdf_model,
                scaling=scaling,
                num_points=cfg.num_collocation,
                glare_buffer=cfg.glare_buffer,
            )

            has_walls = bool(torch.any(sdf_model.phi_grid <= 0).item())
            if has_walls:
                xyt_wall, xyt_band = sample_wall_and_band_points(
                    sdf_model=sdf_model,
                    num_points=cfg.num_wall_points,
                    band_width=cfg.band_width,
                    device=dev,
                )
                l_wall = no_slip_wall_loss(model, z, xyt_wall, coarse_vel_fn=coarse_fn)
            else:
                # No solid obstacles: apply physics residual across interior fluid points
                xy_int = torch.empty((cfg.num_wall_points, 2), device=dev).uniform_(-0.9, 0.9)
                t_int = torch.empty((cfg.num_wall_points, 1), device=dev).uniform_(-1.0, 1.0)
                xyt_band = torch.cat([xy_int, t_int], dim=-1)
                l_wall = torch.zeros((), device=dev)

            l_ns, l_div = vorticity_transport_loss(
                model, z, xyt_band, reynolds_number=re_num, coarse_vel_fn=coarse_fn
            )
            l_reg = torch.mean(model(xyt_band, z) ** 2)

            loss = (
                cfg.lambda_photo * l_photo
                + cfg.lambda_div * l_div
                + lam_wall * l_wall
                + lam_ns * l_ns
                + cfg.lambda_reg * l_reg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ep_total += float(loss.detach())
            ep_photo += float(l_photo.detach())
            ep_wall += float(l_wall.detach())
            ep_div += float(l_div.detach())
            ep_ns += float(l_ns.detach())
            n_batches += 1

        denom = max(n_batches, 1)
        history["total_loss"].append(ep_total / denom)
        history["photo_loss"].append(ep_photo / denom)
        history["wall_loss"].append(ep_wall / denom)
        history["div_loss"].append(ep_div / denom)
        history["ns_loss"].append(ep_ns / denom)
        scheduler.step()

    return model, history
