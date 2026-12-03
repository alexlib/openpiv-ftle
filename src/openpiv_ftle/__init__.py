"""Physics-Informed Hybrid Neural Operator for Continuous PIV & Lagrangian Diagnostics."""

from .benchmarks import (
    DoubleGyreFlow,
    PoiseuilleFlow,
    SyntheticPIVDataset,
    SyntheticPIVGenerator,
    TaylorCouetteFlow,
)
from .cli import main
from .compare import (
    BenchmarkMetrics,
    CoarsePIVDiagnostics,
    evaluate_lcs_iou,
    evaluate_velocity_metrics,
)
from .config import PreprocessConfig, ScalingConfig, TrainConfig
from .diagnostics import PhysicalDiagnostics
from .losses import (
    charbonnier_loss,
    no_slip_wall_loss,
    photometric_warping_loss,
    sample_wall_and_band_points,
    vorticity_transport_loss,
)
from .model import FNOBlock2d, SpatioTemporalPIVOperator, SpectralConv2d
from .preprocess import (
    compute_background,
    interpolate_coarse_to_pixels,
    load_pivpy_dataset,
    prewarp_frame_b,
    run_openpiv_multipass,
    save_pivpy_dataset,
    subtract_background,
    to_pivpy_dataset,
)
from .sdf import GridSDF, compute_sdf_from_mask, phys_to_grid_sample
from .train import CoarseVelocityField, PIVBurstDataset, train_operator

__all__ = [
    "BenchmarkMetrics",
    "CoarsePIVDiagnostics",
    "CoarseVelocityField",
    "DoubleGyreFlow",
    "FNOBlock2d",
    "GridSDF",
    "PIVBurstDataset",
    "PhysicalDiagnostics",
    "PoiseuilleFlow",
    "PreprocessConfig",
    "ScalingConfig",
    "SpatioTemporalPIVOperator",
    "SpectralConv2d",
    "SyntheticPIVDataset",
    "SyntheticPIVGenerator",
    "TaylorCouetteFlow",
    "TrainConfig",
    "charbonnier_loss",
    "compute_background",
    "compute_sdf_from_mask",
    "evaluate_lcs_iou",
    "evaluate_velocity_metrics",
    "interpolate_coarse_to_pixels",
    "load_pivpy_dataset",
    "main",
    "no_slip_wall_loss",
    "photometric_warping_loss",
    "phys_to_grid_sample",
    "prewarp_frame_b",
    "run_openpiv_multipass",
    "sample_wall_and_band_points",
    "save_pivpy_dataset",
    "subtract_background",
    "to_pivpy_dataset",
    "train_operator",
    "vorticity_transport_loss",
]
