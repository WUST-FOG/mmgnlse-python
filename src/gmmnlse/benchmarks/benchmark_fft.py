import os
import time

import numpy as np

from gmmnlse.core.config import ModeInfo, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.fft_backend import available_backends, get_fft_backend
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


def benchmark_fft_and_rhs_kernel(fiber, pulse, f0_thz, n_runs=50):
    """Benchmark batched FFT round-trips and `get_dA_dz_freq` across FFT backends."""
    N, num_modes = pulse.fields.shape
    backends = available_backends()

    nz = np.nonzero(fiber.SR)
    mode_info = ModeInfo(
        SR=fiber.SR[nz],
        SR_full=fiber.SR,
        nonzero_midx1234s=np.vstack(nz),
    )

    omegas = 2 * np.pi * np.fft.fftfreq(N, d=pulse.dt)
    hrw = np.exp(-np.linspace(0, 10, N)).astype(np.complex128)

    sim_ref = SimulationConfig(
        f0=f0_thz, deltaZ=1e-5, save_period=1e-3, backend="numba", fr=0.18, sw=True
    )
    prefactor = build_shock_prefactor(1.0, sim_ref, omegas)

    # Warm-up Numba JIT compilation
    _ = get_dA_dz_freq(pulse.fields, pulse.dt, sim_ref, mode_info, hrw, prefactor, fft=np.fft)

    print("=" * 94)
    print(
        f"PART 1: Isolated FFT & RHS Kernel Benchmark "
        f"(N={N}, num_modes={num_modes}, {len(mode_info.SR)} SR terms, workers={os.cpu_count()})"
    )
    print("=" * 94)
    header = (
        f"{'FFT Backend':<14} | {'FFT+IFFT (ms)':<14} | {'FFT Speedup':<12} | "
        f"{'RHS Kernel (ms)':<16} | {'RHS Speedup':<12} | {'RHS Rel Err'}"
    )
    print(header)
    print("-" * len(header))

    t_fft_base = None
    t_rhs_base = None
    rhs_ref = None

    for fft_name in backends:
        fft_mod = get_fft_backend(fft_name)
        sim_cfg = SimulationConfig(
            f0=f0_thz, deltaZ=1e-5, save_period=1e-3, backend="numba", fr=0.18, sw=True
        )
        sim_cfg.fft_backend = fft_name

        # Warm-up FFT plans (critical for pyfftw) and RHS calls
        for _ in range(5):
            _ = fft_mod.ifft(fft_mod.fft(pulse.fields, axis=0), axis=0)
            _ = get_dA_dz_freq(pulse.fields, pulse.dt, sim_cfg, mode_info,
                               hrw, prefactor, fft=fft_mod)

        times_fft, times_rhs = [], []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = fft_mod.ifft(fft_mod.fft(pulse.fields, axis=0), axis=0)
            times_fft.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            rhs_out = get_dA_dz_freq(pulse.fields, pulse.dt, sim_cfg, mode_info,
                                     hrw, prefactor, fft=fft_mod)
            times_rhs.append(time.perf_counter() - t0)

        t_fft = float(np.mean(times_fft))
        t_rhs = float(np.mean(times_rhs))

        if t_fft_base is None:
            t_fft_base = t_fft
            t_rhs_base = t_rhs
            rhs_ref = rhs_out

        rel_err = float(np.linalg.norm(rhs_out - rhs_ref) / np.linalg.norm(rhs_ref))
        print(
            f"{fft_name:<14} | {t_fft * 1e3:<14.3f} | {t_fft_base / t_fft:<11.2f}x | "
            f"{t_rhs * 1e3:<16.3f} | {t_rhs_base / t_rhs:<11.2f}x | {rel_err:.3e}"
        )
    print()


def benchmark_rk4ip_adaptive(fiber, pulse, f0_thz):
    """Benchmark end-to-end `rk4ip_adaptive` (Numba) across available FFT backends."""
    z_saves = 10
    save_period = fiber.L0 / z_saves
    omegas = 2 * np.pi * np.fft.fftfreq(pulse.fields.shape[0], d=pulse.dt)
    backends = available_backends()

    print("=" * 94)
    print(
        f"PART 2: End-to-End `rk4ip_adaptive` FFT Benchmark "
        f"(N={pulse.fields.shape[0]}, modes={pulse.fields.shape[1]}, L={fiber.L0*1e3:.1f} mm, backend='numba')"
    )
    print("=" * 94)
    header = (
        f"{'FFT Backend':<14} | {'Runtime (s)':<12} | {'Speedup':<10} | "
        f"{'vs NumPy FFT Err':<18} | {'Photon Err'}"
    )
    print(header)
    print("-" * len(header))

    t_base = None
    f_ref = None

    for fft_name in backends:
        cfg = SimulationConfig(
            f0=f0_thz,
            save_period=save_period,
            deltaZ=save_period,
            tol=1e-4,
            sw=True,
            fr=0.18,
            solver="rk4ip_adaptive",
            backend="numba",
        )
        cfg.fft_backend = fft_name

        # Warm up pyFFTW plan wisdom on a tiny 2-save run so plan compilation isn't timed
        if fft_name == "pyfftw":
            cfg_warm = SimulationConfig(
                f0=f0_thz,
                save_period=save_period / 2.0,
                deltaZ=save_period / 2.0,
                tol=1e-4,
                sw=True,
                fr=0.18,
                solver="rk4ip_adaptive",
                backend="numba",
            )
            cfg_warm.fft_backend = fft_name
            _ = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg_warm).run()

        t0 = time.perf_counter()
        out = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg).run()
        elapsed = time.perf_counter() - t0

        f_out = out["fields"][:, :, -1]
        if t_base is None:
            t_base = elapsed
            f_ref = f_out

        diff_err = relative_field_error(f_ref, f_out)
        ph_err = photon_number_error(pulse.fields, f_out, omegas, f0_thz)

        print(
            f"{fft_name:<14} | {elapsed:<12.3f} | {t_base / elapsed:<9.2f}x | "
            f"{diff_err:<18.3e} | {ph_err:.3e}"
        )


if __name__ == "__main__":
    fiber, pulse, f0_thz = build_multimode_setup(N=4096, num_modes=13, fiber_length=2e-3)
    benchmark_fft_and_rhs_kernel(fiber, pulse, f0_thz, n_runs=50)
    benchmark_rk4ip_adaptive(fiber, pulse, f0_thz)
