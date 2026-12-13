"""Bilateral filter (library-based, skimage.restoration).

Combined domain and range filtering (Tomasi & Manduchi, 1998):

    BF[x] = (1 / k(x)) * sum_xi c(xi, x) * s(f(xi), f(x)) * f(xi)

with the Gaussian geometric spread c(xi, x) = exp(-|xi - x|^2 / (2 sigma_d^2))
and the photometric similarity s = exp(-(f(xi) - f(x))^2 / (2 sigma_r^2)).
Pixels with intensities much closer than sigma_r are mixed, values much
more distant are not, so edges survive while flat regions are smoothed.
sigma_d is the *spatial* spread, sigma_r the *photometric* spread.
"""

import numpy as np
from skimage.restoration import denoise_bilateral as _skimage_bilateral


def denoise_bilateral(
    image: np.ndarray,
    *,
    sigma_spatial: float = 3.0,
    sigma_color: float | None = None,
    win_size: int | None = None,
    bins: int = 10_000,
    mode: str = "constant",
) -> np.ndarray:
    """Denoise a 2D image with a bilateral filter.

    Parameters
    ----------
    image:
        2D array of intensities in raw units (not rescaled).
    sigma_spatial:
        Geometric spread sigma_d of the domain filter, in voxels.
    sigma_color:
        Photometric spread sigma_r of the range filter, in intensity
        units. Defaults to 5% of the image intensity range.
    win_size:
        Square window side in voxels. Defaults to
        ``max(5, 2 * ceil(3 * sigma_spatial) + 1)`` (skimage rule).
    bins:
        Number of bins used to discretise the range-kernel weights.
    mode:
        Out-of-bounds handling: {'constant', 'edge', 'symmetric',
        'reflect', 'wrap'}.

    Returns
    -------
    numpy.ndarray
        Filtered array, float64, same shape as ``image``.

    Notes
    -----
    skimage implements the bilateral filter for 2D images only, so a 3D
    volume raises ``NotImplementedError``. Slice-wise 3D filtering can be
    composed by applying this function plane by plane.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2:
        raise NotImplementedError(
            f"bilateral filtering supports 2D images only, got ndim={image.ndim}"
        )
    if sigma_spatial <= 0:
        raise ValueError("sigma_spatial must be positive")
    if sigma_color is None:
        sigma_color = 0.05 * float(np.nanmax(image) - np.nanmin(image))
    if sigma_color <= 0:
        raise ValueError("sigma_color must be positive")
    return _skimage_bilateral(
        image,
        win_size=win_size,
        sigma_color=float(sigma_color),
        sigma_spatial=float(sigma_spatial),
        bins=bins,
        mode=mode,
    )
