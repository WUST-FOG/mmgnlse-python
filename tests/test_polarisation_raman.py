import numpy as np
import pytest

from gmmnlse.core.config import Fiber, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.metrics import relative_field_error
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse

try:
    import torch
    TORCH_AVAILABLE = True
    GPU_DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
except ImportError:
    TORCH_AVAILABLE = False
    GPU_DEVICE = None

try:
    import numba  # noqa: F401
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

ALL_6_SOLVERS = [
    "rk4ip_adaptive",
    "ssfm_adaptive",
    "rk4ip_fixed",
    "ssfm",
    "mpa",
    "mpa_vectorized",
]

def _make_birefringent_test_setup(N=256, fiber_length=0.20):
    """Build a 2-polarization birefringent fiber + 45-deg sech pulse with vectorial Raman."""
    f0 = c / 1560e-9
    w0 = 2.0 * np.pi * f0
    n2 = 2.6e-20
    gamma = 0.025
    S0 = gamma / (n2 * w0 / c)

    # Linear polarization Kerr tensor (x, y)
    SR = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR[0, 0, 0, 0] = S0
    SR[1, 1, 1, 1] = S0
    SR[0, 0, 1, 1] = (1.0 / 3.0) * S0
    SR[0, 1, 0, 1] = (1.0 / 3.0) * S0
    SR[1, 1, 0, 0] = (1.0 / 3.0) * S0
    SR[1, 0, 1, 0] = (1.0 / 3.0) * S0

    # Isotropic Raman tensor S^(a)
    SR_a = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR_a[0, 0, 0, 0] = S0
    SR_a[1, 1, 1, 1] = S0
    SR_a[0, 0, 1, 1] = S0
    SR_a[1, 1, 0, 0] = S0

    # Anisotropic / Orthogonal Raman tensor S^(b)
    SR_b = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR_b[0, 0, 0, 0] = S0
    SR_b[1, 1, 1, 1] = S0
    SR_b[0, 1, 0, 1] = 0.5 * S0
    SR_b[1, 0, 1, 0] = 0.5 * S0

    fiber = Fiber(
        SR=SR,
        neff=np.zeros((2, 2)),
        lambdas=np.array([800e-9, 1600e-9]),
        alpha=np.zeros((1, 2)),
        n0=1.45,
        n2=n2,
        L0=fiber_length,
    )
    fiber.SR_raman_a = SR_a
    fiber.SR_raman_b = SR_b
    fiber.betas = np.array([[-0.015, 0.0001], [-0.015, 0.0001]], dtype=np.float64)
    fiber.beta1_rel = np.array([0.0, 0.35], dtype=np.float64)

    pulse = build_pulse(
        shape="Sech",
        peak_power=350.0,
        tfwhm=0.12,
        time_window=4.0,
        num_modes=2,
        N=N,
        coeffs=np.array([np.sqrt(0.5), np.sqrt(0.5)], dtype=np.complex128),
    )
    return fiber, pulse, f0

def _build_solver_config(solver, f0, save_period, backend="numpy", fft_backend="scipy", device=None):
    M_mpa = 8
    if solver.startswith("mpa"):
        dz = save_period / M_mpa
    elif solver in ("rk4ip_fixed", "ssfm"):
        dz = save_period / 20.0
    else:
        dz = save_period

    cfg = SimulationConfig(
        f0=f0,
        fr=0.245,
        raman_model="polarisation",
        sw=True,
        solver=solver,
        backend=backend,
        fft_backend=fft_backend,
        M=M_mpa,
        n_tot_max=12,
        n_tot_min=1,
        save_period=save_period,
        deltaZ=dz,
        tol=1e-5,
    )
    if device is not None:
        cfg.device = device
    if backend == "torch" and device != "mps":
        cfg.precision = "double"
    return cfg

def test_all_6_solvers_polarisation_raman_agreement():
    """Verify all 6 solvers agree on raman_model='polarisation'."""
    fiber, pulse, f0 = _make_birefringent_test_setup(N=256, fiber_length=0.20)
    save_period = fiber.L0 / 4

    outputs = {}
    for solver in ALL_6_SOLVERS:
        cfg = _build_solver_config(solver, f0, save_period, backend="numpy", fft_backend="scipy")
        outputs[solver] = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg).run()["fields"][:, :, -1]

    ref = outputs["rk4ip_adaptive"]
    for solver in ALL_6_SOLVERS:
        if solver == "rk4ip_adaptive":
            continue
        err = relative_field_error(ref, outputs[solver])
        assert err < 1e-3, f"Solver {solver} diverged from rk4ip_adaptive (rel_err={err:.3e})"

def test_orthogonal_raman_energy_transfer():
    """Verify anisotropic Raman (h_b) transfers energy into the slower axis."""
    fiber, pulse, f0 = _make_birefringent_test_setup(N=256, fiber_length=0.40)
    save_period = fiber.L0 / 4

    cfg = _build_solver_config("rk4ip_adaptive", f0, save_period, backend="numpy", fft_backend="scipy")
    f_end = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg).run()["fields"][:, :, -1]

    energy_x = float(np.sum(np.abs(f_end[:, 0]) ** 2) * pulse.dt)
    energy_y = float(np.sum(np.abs(f_end[:, 1]) ** 2) * pulse.dt)
    assert energy_x != pytest.approx(energy_y, rel=1e-3)

@pytest.mark.parametrize("solver", ALL_6_SOLVERS)
@pytest.mark.parametrize(
    "backend,fft_backend,device",
    [
        pytest.param(
            "numba", "scipy", None,
            marks=pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba not installed"),
        ),
        pytest.param(
            "torch", "torch", "cpu",
            marks=pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed"),
        ),
        pytest.param(
            "torch", "torch", GPU_DEVICE,
            marks=pytest.mark.skipif(GPU_DEVICE is None, reason="No CUDA/MPS GPU available"),
        ),
    ],
)
def test_all_6_solvers_backend_parity(solver, backend, fft_backend, device):
    """Verify Numba, Torch CPU, and Torch GPU match NumPy across all 6 solvers."""
    fiber, pulse, f0 = _make_birefringent_test_setup(N=128, fiber_length=0.08)
    save_period = fiber.L0 / 2

    cfg_ref = _build_solver_config(solver, f0, save_period, backend="numpy", fft_backend="numpy")
    ref = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg_ref).run()["fields"][:, :, -1]

    cfg_test = _build_solver_config(solver, f0, save_period, backend=backend, fft_backend=fft_backend, device=device)
    res = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg_test).run()["fields"][:, :, -1]

    tol = 1e-4 if device == "mps" else 1e-11
    assert relative_field_error(ref, res) < tol
