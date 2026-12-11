from dataclasses import dataclass

import numpy as np


@dataclass
class Fiber:
    SR: np.ndarray
    neff: np.ndarray
    lambdas: np.ndarray
    alpha: np.ndarray

    n0: float
    n2: float
    L0: float


@dataclass
class Pulse:
    fields: np.ndarray
    dt: float


@dataclass
class SimulationConfig:
    f0: float
    deltaZ: float

    save_period: float

    sw: bool = True
    verbose: bool = False
    check_nan: bool = True

    solver: str = "ssfm"
    fft_backend: str = "numpy"
    SK_factor: float = 1.0
    gpu_yes: bool = False
    fr: float = 0.18

    M: int = 8
    tol: float = 1e-4
    n_tot_min: int = 2
    n_tot_max: int = 10


@dataclass
class PropagationContext:

    omegas: np.ndarray
    nonlin_const: float
    mode_info: ModeInfo
    hrw: np.ndarray
    D: object


@dataclass
class ModeInfo:

    nonzero_midx1234s: np.ndarray
    SR: np.ndarray
    SR_full: np.ndarray


@dataclass
class MPAOperators:

    D_pos: np.ndarray
    D_neg: np.ndarray
    D_op: np.ndarray

