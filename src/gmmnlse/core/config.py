from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

DeviceType = Literal["cpu", "gpu"]
ComputeBackend = Literal["numpy", "numba", "cupy"]
FFTBackend = Literal["numpy", "scipy", "pyfftw", "cupy"]
RamanModelType = Literal["blowwood", "holltrell", "linagrawal"]


@dataclass
class Fiber:
    SR: np.ndarray
    neff: np.ndarray
    lambdas: np.ndarray
    alpha: np.ndarray

    n0: float
    n2: float
    L0: float

    betas: np.ndarray | None = None


@dataclass
class Pulse:
    fields: np.ndarray
    dt: float


@dataclass
class SimulationConfig:
    # Required simulation parameters
    f0: float
    deltaZ: float
    save_period: float

    # Physics & solver controls
    nonlinear_model: Literal["gnlse", "envelope_uppe"] = "gnlse"
    solver: Literal["ssfm", "ssfm_adaptive", "rk4ip", "rk4ip_fixed", "mpa", "mpa_vectorized"] = "ssfm"
    sw: bool = True
    fr: float | None = None
    raman_model: RamanModelType = "blowwood"
    SK_factor: float = 1.0

    # Unified execution & hardware configuration
    device: DeviceType = "cpu"
    backend: ComputeBackend = "numpy"       # Kerr / Raman kernel backend
    fft_backend: FFTBackend = "numpy"

    # Adaptive & MPA controls
    M: int = 8
    tol: float = 1e-4
    n_tot_min: int = 2
    n_tot_max: int = 10

    # Adaptive step
    dz_min: float = 1e-7
    dz_max: float= None

    # Diagnostics
    verbose: bool = False
    check_nan: bool = True


@dataclass
class ModeInfo:

    nonzero_midx1234s: Any
    SR: Any
    SR_full: Any

    # Optional vectorial / anisotropic Raman tensors (for raman_model="polarisation")
    SR_raman_a: Any = None
    SR_raman_a_full: Any = None
    nonzero_midx1234s_a: Any = None
    SR_raman_b: Any = None
    SR_raman_b_full: Any = None
    nonzero_midx1234s_b: Any = None
    hrw_b: Any = None


@dataclass
class PropagationContext:

    omegas: np.ndarray
    nonlin_const: float
    mode_info: ModeInfo
    hrw: np.ndarray
    D: object
    fft: Any = None
    beta_full: Any = None


@dataclass
class MPAOperators:

    D_pos: np.ndarray
    D_neg: np.ndarray
    D_op: np.ndarray

