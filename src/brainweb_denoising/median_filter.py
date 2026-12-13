"""Median filter (library-based, scipy.ndimage).

Rank-order filter that replaces each voxel by the median of its
neighbourhood. The classical remedy against salt-and-pepper noise;
it preserves sharp edges but performs poorly against Gaussian or
Rician noise (median of a Gaussian sample is a biased, noisy estimate).
"""

import numpy as np
from scipy.ndimage import median_filter


def denoise_median(
    image: np.ndarray,
    size: int | tuple[int, ...] = 3,
    *,
    mode: str = "reflect",
) -> np.ndarray:
    """Denoise a 2D slice or 3D volume with a median filter.

    Parameters
    ----------
    image:
        2D or 3D array of intensities in raw units (not rescaled).
    size:
        Side length(s) of the neighbourhood window in voxels. Must be odd
        (a scalar or one value per axis) so the window is centred.
    mode:
        Boundary handling passed to :func:`scipy.ndimage.median_filter`.

    Returns
    -------
    numpy.ndarray
        Filtered array, float64, same shape as ``image``.
    """
    if np.ndim(size) == 0:
        size = int(size)
        if size < 1 or size % 2 == 0:
            raise ValueError(f"size must be odd and >= 1, got {size!r}")
        return median_filter(np.asarray(image, dtype=np.float64), size=size, mode=mode)
    sizes = tuple(int(value) for value in size)
    if any(value < 1 or value % 2 == 0 for value in sizes):
        raise ValueError(f"size must be odd and >= 1 per axis, got {size!r}")
    return median_filter(np.asarray(image, dtype=np.float64), size=sizes, mode=mode)
