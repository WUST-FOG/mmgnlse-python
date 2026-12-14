import time

import numpy as np

from gmmnlse.core.config import ModeInfo, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.metrics import photon_number_error, relative_field_error
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.fiber.synthetic import make_synthetic_fiber
from gmmnlse.nonlinear.rhs import get_dA_dz_freq
from gmmnlse.nonlinear.shock import build_shock_prefactor


def build_multimode_setup(N=4096, num_modes=13, fiber_length=2e-3):
    """Create a 13-mode synthetic fiber and multimode sech pulse."""
    wavelength_nm = 835.0
    f0_thz = (c * 1e9) / wavelength_nm
    time_window = 5.0  # ps

    fiber = make_synthetic_fiber(
        num_modes=num_modes,
        num_lambda=500,
        lambda0=wavelength_nm * 1e-9,
        fiber_length=fiber_length,
    )
    fiber.n2 = 1.46e-20
    fiber.alpha = np.zeros((1, len(fiber.lambdas)))

    # Distribute pulse energy across first 5 modes to trigger full intermodal Kerr + Raman
    weights = np.zeros(num_modes, dtype=np.complex128)
    weights[:5] = np.array([0.70, 0.45, 0.35, 0.30, 0.25])
    weights /= np.linalg.norm(weights)

    pulse = build_pulse(
        shape="Sech",
        peak_power=3000.0,
        tfwhm=0.050,
        time_window=time_window,
        num_modes=num_modes,
        N=N,
        coeffs=weights,
    )

    return fiber, pulse, f0_thz


def benchmark_rhs_kernel(fiber, pulse, f0_thz, n_runs=25):
    """Benchmark raw `get_dA_dz_freq` (Kerr + Raman + Shock) for NumPy vs. Numba."""
    N, num_modes = pulse.fields.shape
    nz = np.nonzero(fiber.SR)
    mode_info = ModeInfo(
        SR=fiber.SR[nz],
        SR_full=fiber.SR,
        nonzero_midx1234s=np.vstack(nz),
    )

    omegas = 2 * np.pi * np.fft.fftfreq(N, d=pulse.dt)
    hrw = np.exp(-np.linspace(0, 10, N)).astype(np.complex128)

    sim_numpy = SimulationConfig(f0=f0_thz, deltaZ=1e-5, save_period=1e-3, backend="numpy", fr=0.18, sw=True)
    sim_numba = SimulationConfig(f0=f0_thz, deltaZ=1e-5, save_period=1e-3, backend="numba", fr=0.18, sw=True)
    prefactor = build_shock_prefactor(1.0, sim_numpy, omegas)

    # Warm-up Numba JIT compilation
    _ = get_dA_dz_freq(pulse.fields, pulse.dt, sim_numba, mode_info, hrw, prefactor, fft=np.fft)

    times_np, times_nb = [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        rhs_np = get_dA_dz_freq(pulse.fields, pulse.dt, sim_numpy, mode_info, hrw, prefactor, fft=np.fft)
        times_np.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        rhs_nb = get_dA_dz_freq(pulse.fields, pulse.dt, sim_numba, mode_info, hrw, prefactor, fft=np.fft)
        times_nb.append(time.perf_counter() - t0)

    t_np = float(np.mean(times_np))
    t_nb = float(np.mean(times_nb))
    rel_err = float(np.linalg.norm(rhs_np - rhs_nb) / np.linalg.norm(rhs_np))

    print("=" * 78)
    print(f"PART 1: Isolated RHS Kernel Benchmark (N={N}, num_modes={num_modes}, {len(mode_info.SR)} SR terms)")
    print("=" * 78)
    print(f"NumPy mean time : {t_np * 1e3:.3f} ms")
    print(f"Numba mean time : {t_nb * 1e3:.3f} ms")
    print(f"Kernel Speedup  : {t_np / t_nb:.2f}x")
    print(f"Relative Error  : {rel_err:.3e}\n")

def benchmark_all_solvers(fiber, pulse, f0_thz):
    """Benchmark full multimode propagation across all 6 solvers (NumPy vs. Numba)."""
    z_saves = 10
    save_period = fiber.L0 / z_saves
    omegas = 2 * np.pi * np.fft.fftfreq(pulse.fields.shape[0], d=pulse.dt)

    solver_specs = [
        ("ssfm", {"deltaZ": 2e-5}),
        ("ssfm_adaptive", {"deltaZ": save_period, "tol": 1e-4}),
        ("rk4ip_fixed", {"deltaZ": 2e-5}),
        ("rk4ip_adaptive", {"deltaZ": save_period, "tol": 1e-4}),
        ("mpa", {"deltaZ": 5e-6, "M": 4, "n_tot_max": 10, "n_tot_min": 1, "tol": 1e-4}),
        ("mpa_vectorized", {"deltaZ": 5e-6, "M": 4, "n_tot_max": 10, "n_tot_min": 1, "tol": 1e-4}),
    ]

    print("=" * 94)
    print(f"PART 2: End-to-End 6-Solver Multimode Benchmark (N={pulse.fields.shape[0]}, modes={pulse.fields.shape[1]}, L={fiber.L0*1e3:.1f} mm)")
    print("=" * 94)
    header = (
        f"{'Solver':<16} | {'NumPy (s)':<10} | {'Numba (s)':<10} | "
        f"{'Speedup':<8} | {'NumPy vs Numba Err':<18} | {'Photon Err (Numba)'}"
    )
    print(header)
    print("-" * len(header))

    for solver_name, params in solver_specs:
        base = {
            "f0": f0_thz,
            "save_period": save_period,
            "sw": True,
            "fr": 0.18,
            "solver": solver_name,
            **params,
        }

        cfg_np = SimulationConfig(**base, backend="numpy")
        cfg_nb = SimulationConfig(**base, backend="numba")

        t0 = time.perf_counter()
        out_np = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg_np).run()
        t_np = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_nb = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg_nb).run()
        t_nb = time.perf_counter() - t0

        f_np = out_np["fields"][:, :, -1]
        f_nb = out_nb["fields"][:, :, -1]

        diff_err = relative_field_error(f_np, f_nb)
        ph_err = photon_number_error(pulse.fields, f_nb, omegas, f0_thz)

        print(
            f"{solver_name:<16} | {t_np:<10.3f} | {t_nb:<10.3f} | "
            f"{t_np / t_nb:<7.2f}x | {diff_err:<18.3e} | {ph_err:.3e}"
        )

if __name__ == "__main__":
    fiber, pulse, f0_thz = build_multimode_setup(N=4096, num_modes=13, fiber_length=2e-3)
    benchmark_rhs_kernel(fiber, pulse, f0_thz, n_runs=25)
    benchmark_all_solvers(fiber, pulse, f0_thz)
