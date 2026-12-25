"""Entrypoint for the BrainWeb MRI Denoising Module."""

from .bilateral_filter import denoise_bilateral
from .degradation_pipeline import (
    SYNTHETIC_CONDITIONS,
    degradation_comparison_figure,
    degrade_volume,
    degrade_volumes,
)
from .gaussian_filter import denoise_gaussian
from .io import load_nifti, save_processed_volume, volume_metadata
from .median_filter import denoise_median
from .metrics import measure_runtime, mse, psnr, ssim
from .nlm_filter import denoise_nl_means, estimate_noise_std, non_local_means_3d
from .registry import FILTERS, apply_filter, filter_names

__all__ = [
    "FILTERS",
    "SYNTHETIC_CONDITIONS",
    "apply_filter",
    "degradation_comparison_figure",
    "degrade_volume",
    "degrade_volumes",
    "denoise_bilateral",
    "denoise_gaussian",
    "denoise_median",
    "denoise_nl_means",
    "estimate_noise_std",
    "filter_names",
    "load_nifti",
    "measure_runtime",
    "mse",
    "non_local_means_3d",
    "psnr",
    "save_processed_volume",
    "ssim",
    "volume_metadata",
]
