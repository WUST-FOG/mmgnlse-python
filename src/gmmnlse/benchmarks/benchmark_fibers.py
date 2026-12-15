import time
from pathlib import Path

import numpy as np
import torch

from gmmnlse.core.config import Fiber, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.metrics import photon_number_error, relative_field_error
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.utils.io import load_wiselab_fiber_raw


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.synchronize()

def load_om4_6_setup(fiber_dir: Path, fiber_length: float = 0.05):
    """OM4_6 (1550 nm, 6 modes, anomalous dispersion, native [m, ps] units)."""
    wavelength_m = 1550e-9
    f0 = c / wavelength_m
    num_modes = 6

    raw = load_wiselab_fiber_raw(fiber_dir, num_modes=num_modes)
    betas_ps_m = raw["betas"][:, :num_modes]
    sr_key = "S_ijkl" if "S_ijkl" in raw else "SR"
    SR = raw[sr_key][:num_modes, :num_modes, :num_modes, :num_modes]

    fiber = Fiber(
        SR=SR,
        neff=np.zeros((2, num_modes)),
        lambdas=np.array([800e-9, 1600e-9]),
        alpha=np.zeros((1, 2)),
        n0=1.458,
        n2=2.6e-20,
        L0=fiber_length,
    )
    fiber.betas = betas_ps_m[2:, :].T

    N_grid = 2**13
    time_window = 10.0
    power_weights = np.array([0.35, 0.20, 0.20, 0.10, 0.10, 0.05])
    pulse = build_pulse(
        shape="Sech",
        peak_power=40000.0,
        tfwhm=0.10,
        time_window=time_window,
        num_modes=num_modes,
        N=N_grid,
        coeffs=np.sqrt(power_weights),
    )
    return fiber, pulse, f0

def load_grin10_setup(fiber_dir: Path, fiber_length: float = 0.02):
    """GRIN10 (1030 nm, 10 modes, normal dispersion, fs^n/mm -> ps^n/m converted)."""
    wavelength_m = 1030e-9
    f0 = c / wavelength_m
    num_modes = 10

    raw = load_wiselab_fiber_raw(fiber_dir, num_modes=num_modes)
    betas_raw = raw["betas"][:, :num_modes]
    orders = np.arange(betas_raw.shape[0])[:, None]
    betas_ps_m = betas_raw * ((0.001) ** (orders - 1))

    sr_key = "S_ijkl" if "S_ijkl" in raw else "SR"
    SR = raw[sr_key][:num_modes, :num_modes, :num_modes, :num_modes]

    fiber = Fiber(
        SR=SR,
        neff=np.zeros((2, num_modes)),
        lambdas=np.array([800e-9, 1600e-9]),
        alpha=np.zeros((1, 2)),
        n0=1.45,
        n2=2.6e-20,
        L0=fiber_length,
    )
    fiber.betas = betas_ps_m[2:, :].T

    N_grid = 2**13
    time_window = 8.0
    power_weights = np.array([0.40, 0.15, 0.15, 0.08, 0.08, 0.04, 0.04, 0.02, 0.02, 0.02])
    pulse = build_pulse(
        shape="Gaussian",
        peak_power=100000.0,
        tfwhm=0.15,
        time_window=time_window,
        num_modes=num_modes,
        N=N_grid,
        coeffs=np.sqrt(power_weights),
    )
    return fiber, pulse, f0

def benchmark_fiber_6_solvers(name: str, fiber: Fiber, pulse, f0: float, z_saves: int = 20):
    """Run all 6 solvers on GPU (Torch) and compare runtime + accuracy."""
    save_period = fiber.L0 / z_saves
    omegas = 2 * np.pi * np.fft.fftfreq(pulse.fields.shape[0], d=pulse.dt)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    M_mpa = 4
    fixed_dz = save_period / 25.0  # 500 total fixed steps

    solver_specs = [
        ("rk4ip_adaptive", {"deltaZ": save_period, "tol": 1e-4}),
        ("ssfm_adaptive",  {"deltaZ": save_period, "tol": 1e-4}),
        ("rk4ip_fixed",    {"deltaZ": fixed_dz}),
        ("ssfm",           {"deltaZ": fixed_dz}),
        ("mpa",            {"deltaZ": save_period / M_mpa, "M": M_mpa, "n_tot_max": 10, "n_tot_min": 1, "tol": 1e-4}),
        ("mpa_vectorized", {"deltaZ": save_period / M_mpa, "M": M_mpa, "n_tot_max": 10, "n_tot_min": 1, "tol": 1e-4}),
    ]

    print("=" * 98)
    print(
        f"{name} 6-SOLVER BENCHMARK | Device: {device} | "
        f"N={pulse.fields.shape[0]}, modes={pulse.fields.shape[1]}, L={fiber.L0*100:.1f} cm"
    )
    print("=" * 98)
    header = (
        f"{'Solver':<16} | {'Runtime (s)':<12} | {'vs rk4ip_adap':<14} | "
        f"{'Rel Field Err':<15} | {'Photon Err'}"
    )
    print(header)
    print("-" * len(header))

    ref_field = None
    ref_time = None

    for solver_name, params in solver_specs:
        cfg = SimulationConfig(
            f0=f0,
            fr=0.18,
            sw=True,
            solver=solver_name,
            backend="torch",
            fft_backend="torch",
            save_period=save_period,
            **params,
        )
        cfg.device = device

        solver_obj = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg)

        _sync()
        t0 = time.perf_counter()
        out = solver_obj.run()
        _sync()
        elapsed = time.perf_counter() - t0

        f_final = out["fields"][:, :, -1]
        if ref_field is None:
            ref_field = f_final
            ref_time = elapsed
            rel_str = "reference"
            ratio_str = "1.00x"
        else:
            rel_err = relative_field_error(ref_field, f_final)
            rel_str = f"{rel_err:.3e}"
            ratio_str = f"{elapsed / ref_time:.2f}x slower" if elapsed > ref_time else f"{ref_time / elapsed:.2f}x faster"

        ph_err = photon_number_error(pulse.fields, f_final, omegas, f0)
        print(
            f"{solver_name:<16} | {elapsed:<12.3f} | {ratio_str:<14} | "
            f"{rel_str:<15} | {ph_err:.3e}"
        )
    print()

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent

    # Update paths if your OM4_6 / GRIN10 folders live elsewhere
    om4_dir = (script_dir / "../../../data/OM4_6").resolve()
    grin10_dir = (script_dir / "../../../data/GRIN10").resolve()

    fiber_om4, pulse_om4, f0_om4 = load_om4_6_setup(om4_dir, fiber_length=0.05)
    benchmark_fiber_6_solvers("OM4_6 (1550 nm)", fiber_om4, pulse_om4, f0_om4, z_saves=20)

    fiber_grin, pulse_grin, f0_grin = load_grin10_setup(grin10_dir, fiber_length=0.02)
    benchmark_fiber_6_solvers("GRIN10 (1030 nm)", fiber_grin, pulse_grin, f0_grin, z_saves=20)
