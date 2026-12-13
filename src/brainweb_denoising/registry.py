"""Registry of the classical denoising filters with parameter specs.

Every filter is described by a :class:`FilterSpec` carrying its callable,
its default parameters and a declarative widget specification per
parameter (kind, range, step, default). The specs drive both the
interactive parameter sweeping in the notebooks and the parameter grids
of the benchmark script, so every tunable parameter of every filter is
exposed in one place.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .bilateral_filter import denoise_bilateral
from .gaussian_filter import denoise_gaussian
from .median_filter import denoise_median
from .nlm_filter import denoise_nl_means, non_local_means_3d


@dataclass(frozen=True)
class ParamSpec:
    """Widget specification of a single filter parameter."""

    label: str
    kind: str  # 'float' | 'int' | 'choice' | 'bool'
    default: float | int | str | bool | None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple = ()
    # Numeric parameters with auto_at_zero pass 0.0 as "choose
    # automatically" (e.g. h from the estimated noise standard deviation).
    auto_at_zero: bool = False
    note: str = ""


@dataclass(frozen=True)
class FilterSpec:
    """Declarative description of one denoising filter."""

    name: str
    label: str
    function: Callable
    reference: str
    params: dict[str, ParamSpec] = field(default_factory=dict)
    # Constant keyword arguments passed to `function` on every call
    # (e.g. the blockwise switch shared by the 3D NL-means variants).
    fixed: dict = field(default_factory=dict)


FILTERS: dict[str, FilterSpec] = {
    "gaussian": FilterSpec(
        name="gaussian",
        label="Gaussian",
        function=denoise_gaussian,
        reference="Gabor/Buades et al. 2005, Sec. 2.1 (scipy.ndimage)",
        params={
            "sigma": ParamSpec("sigma (voxels)", "float", 1.5, 0.1, 8.0, 0.1,
                               note="Gaussian kernel standard deviation"),
            "truncate": ParamSpec("truncate (sigma radii)", "float", 4.0, 1.0, 6.0, 0.1,
                                  note="kernel radius in multiples of sigma"),
        },
    ),
    "median": FilterSpec(
        name="median",
        label="Median",
        function=denoise_median,
        reference="rank-order filter (scipy.ndimage)",
        params={
            "size": ParamSpec("size (voxels, odd)", "int", 3, 1, 15, 2,
                              note="side of the median window"),
        },
    ),
    "bilateral": FilterSpec(
        name="bilateral",
        label="Bilateral (2D)",
        function=denoise_bilateral,
        reference="Tomasi & Manduchi 1998 (skimage.restoration)",
        params={
            "sigma_spatial": ParamSpec("sigma_spatial sigma_d (voxels)", "float", 3.0, 0.5, 12.0, 0.1,
                                       note="geometric spread of the domain kernel"),
            "sigma_color": ParamSpec("sigma_color sigma_r (intensity)", "float", 36.0, 1.0, 180.0, 1.0,
                                     note="photometric spread of the range kernel"),
            "win_size": ParamSpec("win_size (0 = auto)", "int", 0, 0, 31, 2, auto_at_zero=True,
                                  note="square window side; 0 picks max(5, 2*ceil(3*sigma_d)+1)"),
        },
    ),
    "nlm_2d": FilterSpec(
        name="nlm_2d",
        label="NL-means 2D",
        function=denoise_nl_means,
        reference="Buades et al. 2005 (skimage.restoration)",
        params={
            "patch_size": ParamSpec("patch_size (voxels, odd)", "int", 7, 3, 15, 2,
                                    note="side of the compared neighbourhoods"),
            "patch_distance": ParamSpec("patch_distance (search radius)", "int", 10, 1, 20, 1,
                                        note="search window is (2*d+1)^2"),
            "h": ParamSpec("h (0 = auto)", "float", 0.0, 0.0, 200.0, 1.0, auto_at_zero=True,
                           note="degree of filtering; 0 picks 0.8*sigma (fast) or sigma (exact)"),
            "fast_mode": ParamSpec("fast_mode", "bool", True,
                                   note="integral-image approximation vs exact distances"),
        },
    ),
    "nlm_3d_blockwise": FilterSpec(
        name="nlm_3d_blockwise",
        label="NL-means 3D blockwise (Coupe)",
        function=non_local_means_3d,
        reference="Coupe et al. 2008, eqs. (3)-(4), (7)-(10)",
        fixed={"blockwise": True},
        params={
            "search_radius": ParamSpec("search_radius M", "int", 5, 2, 10, 1,
                                       note="search volume (2M+1)^3; paper limit M=5"),
            "block_radius": ParamSpec("block_radius alpha", "int", 3, 1, 5, 1,
                                      note="blocks of side (2*alpha+1)^3; paper default 3"),
            "stride": ParamSpec("stride n (<= 2*alpha)", "int", 1, 1, 7, 1,
                                note="distance between block centres"),
            "beta": ParamSpec("beta", "float", 1.0, 0.1, 2.0, 0.05,
                              note="smoothing constant, h^2 = 2*beta*sigma^2; "
                                   "paper: ~0.5 low noise, 1 high noise"),
            "sigma": ParamSpec("sigma (0 = auto)", "float", 0.0, 0.0, 200.0, 1.0, auto_at_zero=True,
                               note="noise std; 0 estimates it via pseudo-residuals"),
            "preselect": ParamSpec("preselect", "bool", True,
                                   note="mean/variance ratio tests of eq. (7)"),
        },
    ),
    "nlm_3d_voxelwise": FilterSpec(
        name="nlm_3d_voxelwise",
        label="NL-means 3D voxelwise (Coupe)",
        function=non_local_means_3d,
        reference="Coupe et al. 2008, classical voxelwise variant",
        fixed={"blockwise": False},
        params={
            "search_radius": ParamSpec("search_radius M", "int", 5, 2, 10, 1,
                                       note="search volume (2M+1)^3"),
            "patch_radius": ParamSpec("patch_radius d", "int", 1, 1, 4, 1,
                                      note="neighbourhood (2d+1)^3; paper optimum 1"),
            "beta": ParamSpec("beta", "float", 1.0, 0.1, 2.0, 0.05,
                              note="smoothing constant, h^2 = 2*beta*sigma^2"),
            "sigma": ParamSpec("sigma (0 = auto)", "float", 0.0, 0.0, 200.0, 1.0, auto_at_zero=True,
                               note="noise std; 0 estimates it via pseudo-residuals"),
            "preselect": ParamSpec("preselect", "bool", True,
                                   note="mean/variance ratio tests of eq. (7)"),
        },
    ),
}


def filter_names() -> tuple[str, ...]:
    """Names of all registered filters, in registry order."""
    return tuple(FILTERS)


def apply_filter(name: str, image: np.ndarray, **params) -> np.ndarray:
    """Apply the registered filter ``name`` with the given parameters.

    Numeric parameters flagged ``auto_at_zero`` translate a value of 0
    into the filter's automatic behaviour (None).
    """
    spec = FILTERS[name]
    kwargs = dict(spec.fixed)
    for key, value in params.items():
        parameter = spec.params.get(key)
        if parameter is not None and parameter.auto_at_zero and value == 0:
            value = None
        kwargs[key] = value
    return spec.function(image, **kwargs)
