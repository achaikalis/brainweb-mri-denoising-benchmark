"""Non-local means filters.

Two complementary implementations:

``denoise_nl_means``
    Library-based (skimage.restoration) voxelwise NL-means for 2D slices
    and 3D volumes, following Buades et al. (2005): the restored value is
    the weighted average NL[v](i) = sum_j w(i,j) v(j) of voxels in a
    search window, with weights w(i,j) = exp(-d(i,j)^2 / h^2) decaying
    with the Euclidean patch distance d and h the degree of filtering.

``non_local_means_3d``
    Optimized blockwise NL-means for 3D MRI following Coupe et al. (2008),
    eqs. (3)-(4) and (7)-(10): blockwise restoration with overlapping
    blocks, automatic tuning of the smoothing parameter h^2 = 2*beta*sigma^2
    from the noise standard deviation estimated via pseudo-residuals, and
    preselection of candidate blocks by local mean/variance ratio tests.
"""

import numpy as np
import scipy.ndimage as ndi
from skimage.restoration import denoise_nl_means as _skimage_nl_means


def estimate_noise_std(image: np.ndarray) -> float:
    """Estimate the additive noise standard deviation via pseudo-residuals.

    Implements Coupe et al. (2008), eqs. (3)-(4): with P_i the
    2*ndim-neighbourhood of voxel x_i (6-neighbourhood in 3D),

        eps_i = sqrt(m / (m + 1)) * (u(x_i) - (1/m) * sum_{x_j in P_i} u(x_j))
        sigma^2 = (1 / |Omega|) * sum_i eps_i^2

    where m = 2*ndim and the factor sqrt(m/(m+1)) ensures E[eps_i^2] =
    sigma^2 in homogeneous areas. For Rician magnitude noise the estimate
    carries a small positive bias that decreases with SNR (Coupe et al.,
    2008, Section IV-A).

    Parameters
    ----------
    image:
        2D or 3D array of intensities in raw units.

    Returns
    -------
    float
        Estimated noise standard deviation in intensity units.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D image, got ndim={image.ndim}")
    neighbours = 2 * image.ndim
    padded = np.pad(image, 1, mode="reflect")
    accumulator = np.zeros(image.shape, dtype=np.float64)
    for axis in range(image.ndim):
        for shift in (-1, 1):
            index = [slice(1, -1) for _ in range(image.ndim)]
            index[axis] = slice(1 + shift, 1 + shift + image.shape[axis])
            accumulator += padded[tuple(index)]
    residual = np.sqrt(neighbours / (neighbours + 1)) * (image - accumulator / neighbours)
    return float(np.sqrt(np.mean(residual**2)))


def denoise_nl_means(
    image: np.ndarray,
    *,
    patch_size: int = 7,
    patch_distance: int = 10,
    h: float | None = None,
    sigma: float | None = None,
    fast_mode: bool = True,
) -> np.ndarray:
    """Denoise a 2D slice or 3D volume with voxelwise NL-means (skimage).

    Library-based implementation of the NL-means filter of Buades et al.
    (2005), Section 3: the restored value of every voxel is the weighted
    average of the voxels whose neighbourhoods are similar,
    w(i,j) = exp(-d(i,j)^2 / h^2), over a search window of radius
    ``patch_distance`` using patches of side ``patch_size``.

    Parameters
    ----------
    image:
        2D or 3D array of intensities in raw units (not rescaled).
    patch_size:
        Patch side length in voxels (Buades' square neighbourhood N_i).
    patch_distance:
        Maximal search distance in voxels; the search window spans
        (2 * patch_distance + 1) voxels per axis.
    h:
        Degree of filtering (weight decay), in intensity units. Following
        the skimage rule of thumb, defaults to 0.8 * sigma (fast mode) or
        1.0 * sigma (exact mode), with sigma estimated from
        pseudo-residuals when not supplied.
    sigma:
        Standard deviation of the Gaussian noise. When given, skimage
        corrects the patch weights for the expected noise variance
        (Buades et al., 2005: E[d^2] = d_u^2 + 2*sigma^2 for noisy
        patches). None disables the correction (skimage sigma=0).
    fast_mode:
        If True, use the integral-image approximation; if False, the
        original exact algorithm.

    Returns
    -------
    numpy.ndarray
        Filtered array, float64, same shape as ``image``.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D image, got ndim={image.ndim}")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError(f"patch_size must be odd and >= 1, got {patch_size}")
    if patch_distance < 1:
        raise ValueError("patch_distance must be >= 1")
    if h is None:
        noise_std = sigma if sigma is not None else estimate_noise_std(image)
        h = (0.8 if fast_mode else 1.0) * noise_std
    if h <= 0:
        raise ValueError("h must be positive")
    return _skimage_nl_means(
        image,
        patch_size=int(patch_size),
        patch_distance=int(patch_distance),
        h=float(h),
        fast_mode=fast_mode,
        sigma=0.0 if sigma is None else float(sigma),
        preserve_range=True,
    )


def _box_mean(image: np.ndarray, size: int) -> np.ndarray:
    return ndi.uniform_filter(image, size=size, mode="constant")


def non_local_means_3d(
    volume: np.ndarray,
    *,
    blockwise: bool = True,
    search_radius: int = 5,
    patch_radius: int = 1,
    block_radius: int = 3,
    stride: int = 1,
    beta: float = 1.0,
    sigma: float | None = None,
    preselect: bool = True,
    mean_ratio_limit: float = 0.95,
    var_ratio_limit: float = 0.5,
) -> np.ndarray:
    """Denoise a 3D volume with optimized (blockwise) NL-means.

    Faithful implementation of Coupe et al. (2008):

    - The noise standard deviation sigma is estimated from pseudo-residuals
      (eqs. (3)-(4)) unless ``sigma`` is given.
    - The smoothing parameter follows h^2 = 2 * beta * sigma^2 * |N_i|
      (Section V-A); with the mean-squared patch distance this gives the
      weights of eqs. (7) and (9):
        w(i, j) = exp( - ||u(N_i) - u(N_j)||^2 / (2 * beta * sigma^2 * |N_i|) )
      where |N_i| is the number of voxels of the comparison neighbourhood.
    - Candidates j in the search volume (2*search_radius+1)^3 are
      preselected with the mean and variance ratio tests of eq. (7):
        mean_ratio_limit < mu_i / mu_j < 1 / mean_ratio_limit and
        var_ratio_limit  < v_i / v_j  < 1 / var_ratio_limit,
      with mu and v the local mean and variance over the comparison
      neighbourhood (defaults 0.95 and 0.5, the optima of Fig. 8).
    - Blockwise mode restores overlapping blocks of side
      (2*block_radius+1)^3 centred every ``stride`` voxels (constraint
      2*block_radius >= stride, Section III-B-3) and averages, for every
      voxel, the estimates of all blocks containing it (eqs. (8)-(10)).
      Voxelwise mode (``blockwise=False``) restores each voxel directly
      from its (2*patch_radius+1)^3 neighbourhood, as in the classical
      filter (paper optimum: patch_radius = 1).

    Parameters
    ----------
    volume:
        3D array of intensities in raw units (not rescaled).
    blockwise:
        Use the blockwise restoration (default, recommended) or the
        classical voxelwise restoration.
    search_radius:
        Search volume half-size M; candidates lie in (2*M+1)^3 around each
        centre. The paper found M = 5 sufficient; larger values only add
        computational cost.
    patch_radius:
        Neighbourhood half-size d for voxelwise mode (paper optimum: 1).
    block_radius:
        Block half-size alpha for blockwise mode (paper default: 3, i.e.
        7x7x7 blocks).
    stride:
        Distance n between block centres (paper default: 1). Must satisfy
        1 <= stride <= 2 * block_radius so every voxel is covered by at
        least one block.
    beta:
        Tuning constant of the automatic smoothing parameter. The paper
        found beta = 1 optimal for high noise levels and close to 0.5 for
        low levels.
    sigma:
        Noise standard deviation; estimated via pseudo-residuals if None.
    preselect:
        Enable the mean/variance ratio preselection of candidates.
    mean_ratio_limit, var_ratio_limit:
        Selection limits mu_1 and sigma_1^2 of eq. (7).

    Returns
    -------
    numpy.ndarray
        Filtered volume, float64, same shape as ``volume``.
    """
    volume = np.asarray(volume, dtype=np.float64)
    if volume.ndim != 3:
        raise ValueError(f"expected a 3D volume, got ndim={volume.ndim}")
    if search_radius < 1:
        raise ValueError("search_radius must be >= 1")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if blockwise:
        half = int(block_radius)
        if half < 1:
            raise ValueError("block_radius must be >= 1")
        if not 1 <= int(stride) <= 2 * half:
            raise ValueError("stride must satisfy 1 <= stride <= 2 * block_radius")
    else:
        half = int(patch_radius)
        if half < 1:
            raise ValueError("patch_radius must be >= 1")
        stride = 1
    window = 2 * half + 1

    noise_std = float(sigma) if sigma is not None else estimate_noise_std(volume)
    # Exponent denominator 2*beta*sigma^2*|N_i| of eqs. (7) and (9); the
    # box-mean patch distance below already normalises by |N_i|.
    exponent_scale = 2.0 * beta * noise_std**2

    shape = volume.shape
    # padded frame Pt covers original coordinates [-p, S+p); the working
    # frame F = Pt[m : |Pt|-m] covers [-mf, S+mf) with mf = p - m, large
    # enough for the search shift (N), the block/patch window (half) and
    # the box halo of the squared distances (half again).
    inset = search_radius + half          # m: Pt-to-frame inset
    halo = search_radius + 2 * half       # mf: frame halo around the core
    total_pad = inset + halo              # p
    padded = np.pad(volume, total_pad, mode="reflect")
    frame = padded[inset : padded.shape[0] - inset,
                   inset : padded.shape[1] - inset,
                   inset : padded.shape[2] - inset]
    core = (slice(halo, halo + shape[0]),
            slice(halo, halo + shape[1]),
            slice(halo, halo + shape[2]))

    # Local statistics over the comparison neighbourhood, computed on the
    # padded frame so that the shifted maps needed by eq. (7) stay in
    # bounds for every candidate offset.
    local_mean = _box_mean(padded, window)
    local_var = np.maximum(_box_mean(padded * padded, window) - local_mean**2, 0.0)
    eps = np.finfo(np.float64).eps
    self_mean = np.maximum(local_mean[inset : inset + frame.shape[0],
                                      inset : inset + frame.shape[1],
                                      inset : inset + frame.shape[2]], eps)
    self_var = np.maximum(local_var[inset : inset + frame.shape[0],
                                    inset : inset + frame.shape[1],
                                    inset : inset + frame.shape[2]], eps)

    block_grid = np.zeros(frame.shape, dtype=np.float64)
    block_grid[halo::stride, halo::stride, halo::stride] = 1.0

    accumulator = np.zeros(shape, dtype=np.float64)
    weights_sum = np.zeros(shape, dtype=np.float64)
    for dz in range(-search_radius, search_radius + 1):
        for dy in range(-search_radius, search_radius + 1):
            for dx in range(-search_radius, search_radius + 1):
                shifted = padded[inset + dz : inset + dz + frame.shape[0],
                                 inset + dy : inset + dy + frame.shape[1],
                                 inset + dx : inset + dx + frame.shape[2]]
                squared_distance = _box_mean((frame - shifted) ** 2, window)
                weight = np.exp(-squared_distance / exponent_scale) * block_grid
                if preselect and (dz or dy or dx):
                    other_mean = np.maximum(
                        local_mean[inset + dz : inset + dz + frame.shape[0],
                                   inset + dy : inset + dy + frame.shape[1],
                                   inset + dx : inset + dx + frame.shape[2]], eps)
                    other_var = np.maximum(
                        local_var[inset + dz : inset + dz + frame.shape[0],
                                  inset + dy : inset + dy + frame.shape[1],
                                  inset + dx : inset + dx + frame.shape[2]], eps)
                    weight *= (
                        (self_mean / other_mean > mean_ratio_limit)
                        & (other_mean / self_mean > mean_ratio_limit)
                        & (self_var / other_var > var_ratio_limit)
                        & (other_var / self_var > var_ratio_limit)
                    )
                if blockwise:
                    block_weight = _box_mean(weight, window)
                    accumulator += block_weight[core] * shifted[core]
                    weights_sum += block_weight[core]
                else:
                    accumulator += (weight * shifted)[core]
                    weights_sum += weight[core]
    return np.where(weights_sum > 0, accumulator / np.maximum(weights_sum, eps), volume)
