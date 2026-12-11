import numpy as np
import pytest

from gmmnlse.core.config import Pulse
from gmmnlse.core.constants import c
from gmmnlse.fiber.synthetic import make_synthetic_fiber


@pytest.fixture
def short_fiber():
    """2 mm synthetic fiber with 2 modes (mode 0 active, mode 1 zero-padded)."""
    fiber = make_synthetic_fiber(
        num_modes=2,
        num_lambda=500,
        lambda0=835e-9,
        fiber_length=2e-3,
    )
    fiber.n2 = 1.46e-20
    fiber.alpha = np.zeros((1, len(fiber.lambdas)))
    return fiber


@pytest.fixture
def sech_pulse():
    """50 fs, 2 kW sech pulse on an N=1024 grid."""
    N = 1024
    time_window = 5.0  # ps
    dt = time_window / N
    t = np.linspace(-time_window / 2, time_window / 2, N)

    tfwhm = 0.050
    peak_power = 2000.0
    t0 = tfwhm / (2 * np.log(1 + np.sqrt(2)))

    fields = np.zeros((N, 2), dtype=np.complex128)
    fields[:, 0] = np.sqrt(peak_power) / np.cosh(t / t0)
    return Pulse(fields=fields, dt=dt)


@pytest.fixture
def base_config(short_fiber):
    """Standard simulation configuration at 835 nm."""
    f0_thz = (c * 1e9) / 835.0
    return {
        "f0": f0_thz,
        "sw": True,
        "fr": 0.18,
        "save_period": short_fiber.L0 / 10,
        "check_nan": True,
        "verbose": False,
        "device": "cpu",
        "backend": "numpy",
        "fft_backend": "numpy",
        "SK_factor": 1.0,
    }
