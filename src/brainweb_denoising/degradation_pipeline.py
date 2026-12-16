"""Standard degradation pipeline for one clean volume.

The zero-noise, zero-INU volume is degraded with Gaussian (AWGN) and Rician
noise at the fixed conditions of :data:`SYNTHETIC_CONDITIONS`; each degraded
volume is saved as ``<stem>_<suffix>.nii.gz`` and a JSON manifest records the
degradation parameters and the output statistics for reproducibility.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from .degradation import add_awgn, add_rician_noise
from .io import save_processed_volume

DEFAULT_SEED = 2026


class SyntheticCondition(NamedTuple):
    """One synthetic degradation of a clean volume.

    ``model`` is the noise model ('awgn' for additive white Gaussian noise,
    'rician' for the Rician magnitude model), ``fraction`` the noise sigma as a
    fraction of the intensity maximum, ``label`` the display label, and
    ``suffix`` the file-name suffix of the saved volume.
    """

    label: str
    model: str
    fraction: float
    suffix: str


# Synthetic conditions benchmarked by the filter notebooks (03-07): Gaussian
# and Rician noise at 3% of the intensity maximum, plus Gaussian noise at 9%.
SYNTHETIC_CONDITIONS = (
    SyntheticCondition(label="awgn 3%", model="awgn", fraction=0.03, suffix="awgn"),
    SyntheticCondition(label="rician 3%", model="rician", fraction=0.03, suffix="rician"),
    SyntheticCondition(label="awgn 9%", model="awgn", fraction=0.09, suffix="awgn9"),
)

_NOISE_MODELS = {"awgn": add_awgn, "rician": add_rician_noise}


def degrade_volume(
    volume: np.ndarray,
    image: nib.Nifti1Image,
    source_path: str | Path,
    degraded_dir: str | Path,
    *,
    stem: str | None = None,
    conditions: tuple[SyntheticCondition, ...] = SYNTHETIC_CONDITIONS,
    seed: int = DEFAULT_SEED,
    manifest_path: str | Path | None = None,
    relative_root: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Degrade ``volume`` with every synthetic condition and save the results.

    Each degraded volume is written to ``degraded_dir`` as
    ``<stem>_<suffix>.nii.gz`` (``stem`` defaults to the source file stem). When
    ``manifest_path`` is given, a JSON manifest with the degradation parameters
    and the output statistics is written there; paths inside the manifest are
    relative to ``relative_root`` when given, absolute otherwise.

    Parameters
    ----------
    volume:
        Clean 3D volume in raw intensity units.
    image:
        NIfTI image of the clean volume; its header and affine are reused for
        the saved degraded volumes.
    source_path:
        Path of the clean NIfTI file, recorded in the manifest.
    degraded_dir:
        Output directory of the degraded NIfTI files.
    stem:
        File-name stem of the degraded volumes; defaults to the stem of
        ``source_path``.
    conditions:
        Synthetic conditions to apply; defaults to :data:`SYNTHETIC_CONDITIONS`.
    seed:
        Random seed of the stochastic noise models.
    manifest_path:
        Where to write the JSON manifest, if any.
    relative_root:
        Root for the relative paths inside the manifest.

    Returns
    -------
    tuple of dict
        The degraded volumes keyed by their display labels, and the manifest
        dictionary as written.
    """
    maximum = float(np.nanmax(volume))
    if stem is None:
        stem = Path(source_path).name.removesuffix(".nii.gz").removesuffix(".nii")
    degraded_dir = Path(degraded_dir)
    degraded_dir.mkdir(parents=True, exist_ok=True)

    degraded: dict[str, np.ndarray] = {}
    outputs = []
    for condition in conditions:
        add_noise = _NOISE_MODELS[condition.model]
        sigma = round(condition.fraction * maximum, 2)
        noisy = add_noise(volume, sigma, seed=seed)
        degraded[condition.label] = noisy
        output = save_processed_volume(
            noisy, image, degraded_dir / f"{stem}_{condition.suffix}.nii.gz", overwrite=True
        )
        outputs.append({
            "label": condition.label,
            "model": condition.model,
            "fraction": condition.fraction,
            "sigma": sigma,
            "output": _relative(output, relative_root),
            "source": _relative(Path(source_path), relative_root),
            "seed": seed,
            "intensity_range": [float(np.nanmin(noisy)), float(np.nanmax(noisy))],
            "mean_absolute_difference": float(np.mean(np.abs(noisy - volume))),
        })

    manifest = {
        "source": _relative(Path(source_path), relative_root),
        "seed": seed,
        "conditions": outputs,
    }
    if manifest_path is not None:
        manifest_path = Path(manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
    return degraded, manifest


def degrade_volumes(
    sources: Sequence[tuple[np.ndarray, nib.Nifti1Image, str | Path, str]],
    degraded_dir: str | Path,
    *,
    conditions: tuple[SyntheticCondition, ...] = SYNTHETIC_CONDITIONS,
    seed: int = DEFAULT_SEED,
    manifest_path: str | Path | None = None,
    relative_root: str | Path | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Degrade every clean volume in ``sources`` and save the results.

    ``sources`` holds one ``(volume, image, source_path, stem)`` tuple per
    clean volume; each degraded volume is written to ``degraded_dir`` as
    ``<stem>_<suffix>.nii.gz`` (see :func:`degrade_volume`). When
    ``manifest_path`` is given, one combined JSON manifest is written there,
    with one entry per source volume; paths inside the manifest are relative to
    ``relative_root`` when given, absolute otherwise.

    Parameters
    ----------
    sources:
        Clean volumes to degrade, as ``(volume, image, source_path, stem)``
        tuples in raw intensity units.
    degraded_dir:
        Output directory of the degraded NIfTI files.
    conditions:
        Synthetic conditions to apply to every volume; defaults to
        :data:`SYNTHETIC_CONDITIONS` (the noise sigma is a fraction of each
        volume's own intensity maximum).
    seed:
        Random seed of the stochastic noise models.
    manifest_path:
        Where to write the combined JSON manifest, if any.
    relative_root:
        Root for the relative paths inside the manifest.

    Returns
    -------
    tuple of dict
        The degraded volumes keyed by source stem and then by display label,
        and the combined manifest dictionary as written.
    """
    degraded: dict[str, dict[str, np.ndarray]] = {}
    volume_manifests = []
    for volume, image, source_path, stem in sources:
        volume_degraded, volume_manifest = degrade_volume(
            volume, image, source_path, degraded_dir,
            stem=stem, conditions=conditions, seed=seed,
            manifest_path=None, relative_root=relative_root,
        )
        degraded[stem] = volume_degraded
        volume_manifests.append(volume_manifest)

    manifest = {"seed": seed, "volumes": volume_manifests}
    if manifest_path is not None:
        manifest_path = Path(manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
    return degraded, manifest


def degradation_comparison_figure(
    volume: np.ndarray, degraded: dict[str, np.ndarray], suptitle: str
) -> plt.Figure:
    """Clean-vs-degraded overview on the axial mid-slice (one row).

    ``degraded`` holds the degraded volumes keyed by display label, in panel
    order after the clean volume; the caller saves or shows the returned figure.
    """
    fig, axes = plt.subplots(
        1, len(degraded) + 1, figsize=(3.2 * (len(degraded) + 1), 3.6), squeeze=False
    )
    axes = axes[0]
    axes[0].imshow(volume[:, :, volume.shape[2] // 2].T, cmap="gray", origin="lower")
    axes[0].set(title="Clean")
    for ax, (label, noisy) in zip(axes[1:], degraded.items()):
        ax.imshow(noisy[:, :, noisy.shape[2] // 2].T, cmap="gray", origin="lower")
        ax.set(title=label)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(suptitle)
    return fig


def _relative(path: Path, root: str | Path | None) -> str:
    path = Path(path)
    if root is None:
        return str(path)
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
