"""Gaussian smoothing filter (library-based, scipy.ndimage).

Isotropic linear filtering by convolution with a Gaussian kernel
(Buades et al., 2005, Section 2.1): the denoised image is Gh * u with
Gh(x) = 1/(4*pi*h^2) * exp(-|x|^2 / (4h^2)). Optimal in flat image
regions but blurs edges, where its method noise -h^2 * Laplacian(u)
is large.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def denoise_gaussian(
    image: np.ndarray,
    sigma: float | tuple[float, ...],
    *,
    truncate: float = 4.0,
    mode: str = "reflect",
) -> np.ndarray:
    """Denoise a 2D slice or 3D volume with a Gaussian filter.

    Parameters
    ----------
    image:
        2D or 3D array of intensities in raw units (not rescaled).
    sigma:
        Standard deviation(s) of the Gaussian kernel in voxels. A single
        value is used for every axis; a tuple sets one sigma per axis.
    truncate:
        Kernel radius in multiples of ``sigma`` (scipy convention).
        The kernel size is ``2 * ceil(truncate * sigma) + 1`` per axis.
    mode:
        Boundary handling passed to :func:`scipy.ndimage.gaussian_filter`.

    Returns
    -------
    numpy.ndarray
        Filtered array, float64, same shape as ``image``.
    """
    if np.any(np.asarray(sigma) <= 0):
        raise ValueError("sigma must be positive")
    if truncate <= 0:
        raise ValueError("truncate must be positive")
    return gaussian_filter(
        np.asarray(image, dtype=np.float64), sigma=sigma, truncate=truncate, mode=mode
    )
