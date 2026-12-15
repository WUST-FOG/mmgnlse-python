import time

import numpy as np
import torch

from gmmnlse.core.config import ModeInfo, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.fft_backend import _TorchFFT
from gmmnlse.core.metrics import photon_number_error, relative_field_error
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.fiber.synthetic import make_synthetic_fiber
from gmmnlse.nonlinear.rhs import get_dA_dz_freq
from gmmnlse.nonlinear.shock import build_shock_prefactor


def detect_gpu_device() -> str | None:
    """Return 'cuda' or 'mps' if a PyTorch GPU is available, else None."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return None


def print_hardware_report(gpu_device: str | None):
    print("=" * 96)
    print("HARDWARE & PYTORCH DIAGNOSTICS")
    print("=" * 96)
    print(f"PyTorch version      : {torch.__version__}")
    print(f"CUDA available       : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device          : {torch.cuda.get_device_name(0)}")
    mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    print(f"Apple MPS available  : {mps_avail}")
    print(f"Selected GPU target  : {gpu_device if gpu_device else 'NONE (CPU ONLY)'}")
    print("=" * 96 + "\n")


def _sync_gpu(device_str: str | None):
    """Synchronize GPU execution before reading perf_counter()."""
    if device_str == "cuda":
        torch.cuda.synchronize()
    elif device_str == "mps":
        torch.mps.synchronize()


def build_multimode_setup(N=4096, num_modes=10, fiber_length=2e-3):
    """Create a 10-mode synthetic fiber and multimode sech pulse."""
    wavelength_nm = 1030.0
    f0_thz = (c * 1e9) / wavelength_nm
    time_window = 5.0  # ps

    fiber = make_synthetic_fiber(
        num_modes=num_modes,
        num_lambda=500,
        lambda0=wavelength_nm * 1e-9,
        fiber_length=fiber_length,
    )
    fiber.n2 = 2.6e-20
    fiber.alpha = np.zeros((1, len(fiber.lambdas)))

    weights = np.linspace(1.0, 0.2, num_modes).astype(np.complex128)
    weights /= np.linalg.norm(weights)

    pulse = build_pulse(
        shape="Sech",
        peak_power=10000.0,
        tfwhm=0.050,
        time_window=time_window,
        num_modes=num_modes,
        N=N,
        coeffs=weights,
    )
    return fiber, pulse, f0_thz


def benchmark_rhs_kernel(fiber, pulse, f0_thz, gpu_device: str | None, n_runs=40):
    """Benchmark isolated `get_dA_dz_freq` across NumPy, Numba, Torch-CPU, and Torch-GPU."""
    N, num_modes = pulse.fields.shape
    nz = np.nonzero(fiber.SR)
    mode_info_np = ModeInfo(
        SR=fiber.SR[nz],
        SR_full=fiber.SR,
        nonzero_midx1234s=np.vstack(nz),
    )

    omegas_np = 2 * np.pi * np.fft.fftfreq(N, d=pulse.dt)
    hrw_np = np.exp(-np.linspace(0, 10, N)).astype(np.complex128)

    configs = [
        ("numpy", "numpy", None),
        ("numba", "numba", None),
        ("torch (cpu)", "torch", "cpu"),
    ]
    if gpu_device:
        configs.append((f"torch ({gpu_device})", "torch", gpu_device))

    print("=" * 96)
    print(f"PART 1: Isolated RHS Kernel Benchmark (N={N}, modes={num_modes}, {len(mode_info_np.SR)} SR terms)")
    print("=" * 96)
    header = f"{'Backend':<16} | {'Actual Device':<14} | {'Mean Time (ms)':<15} | {'vs Numba':<10} | {'Rel Err vs NumPy'}"
    print(header)
    print("-" * len(header))

    rhs_ref = None
    t_numba = None

    for label, backend, dev in configs:
        sim = SimulationConfig(
            f0=f0_thz, deltaZ=1e-5, save_period=1e-3, backend=backend, fr=0.18, sw=True
        )
        if dev is not None:
            sim.device = dev

        if backend == "torch":
            device = torch.device(dev)
            cdtype = torch.complex64 if device.type == "mps" else torch.complex128
            rdtype = torch.float32 if device.type == "mps" else torch.float64

            A_in = torch.as_tensor(pulse.fields, dtype=cdtype, device=device)
            hrw_in = torch.as_tensor(hrw_np, dtype=cdtype, device=device)
            omegas_in = torch.as_tensor(omegas_np, dtype=rdtype, device=device)
            mode_info_in = ModeInfo(
                SR=torch.as_tensor(mode_info_np.SR, dtype=rdtype, device=device),
                SR_full=torch.as_tensor(mode_info_np.SR_full, dtype=rdtype, device=device),
                nonzero_midx1234s=torch.as_tensor(mode_info_np.nonzero_midx1234s, dtype=torch.long, device=device),
            )
            fft_mod = _TorchFFT
            actual_dev = str(A_in.device)
        else:
            A_in = pulse.fields
            hrw_in = hrw_np
            omegas_in = omegas_np
            mode_info_in = mode_info_np
            fft_mod = np.fft
            actual_dev = "cpu (numpy)"

        prefactor = build_shock_prefactor(1.0, sim, omegas_in)

        # Warm-up (JIT compilation / CUDA context init)
        for _ in range(3):
            out = get_dA_dz_freq(A_in, pulse.dt, sim, mode_info_in, hrw_in, prefactor, fft=fft_mod)
        _sync_gpu(dev)

        times = []
        for _ in range(n_runs):
            _sync_gpu(dev)
            t0 = time.perf_counter()
            out = get_dA_dz_freq(A_in, pulse.dt, sim, mode_info_in, hrw_in, prefactor, fft=fft_mod)
            _sync_gpu(dev)
            times.append(time.perf_counter() - t0)

        mean_t = float(np.mean(times))
        out_np = out.detach().cpu().numpy() if backend == "torch" else out

        if rhs_ref is None:
            rhs_ref = out_np
        if backend == "numba":
            t_numba = mean_t

        speed_vs_nb = f"{t_numba / mean_t:.2f}x" if t_numba else "-"
        rel_err = float(np.linalg.norm(out_np - rhs_ref) / np.linalg.norm(rhs_ref))
        print(f"{label:<16} | {actual_dev:<14} | {mean_t * 1e3:<15.3f} | {speed_vs_nb:<10} | {rel_err:.3e}")
    print()


def benchmark_all_solvers(fiber, pulse, f0_thz, gpu_device: str | None):
    """Benchmark all 6 solvers across Numba, Torch-CPU, and Torch-GPU."""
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

    backends = [
        ("numba", "numba", "scipy", None),
        ("torch_cpu", "torch", "torch", "cpu"),
    ]
    if gpu_device:
        backends.append((f"torch_{gpu_device}", "torch", "torch", gpu_device))

    print("=" * 112)
    print(f"PART 2: End-to-End 6-Solver Benchmark (N={pulse.fields.shape[0]}, modes={pulse.fields.shape[1]}, L={fiber.L0*1e3:.1f} mm)")
    print("=" * 112)
    cols = " | ".join([f"{b[0] + ' (s)':<14}" for b in backends])
    header = f"{'Solver':<16} | {cols} | {'GPU Speedup':<12} | {'GPU Rel Err':<13} | {'Photon Err'}"
    print(header)
    print("-" * len(header))

    for solver_name, params in solver_specs:
        timings = {}
        fields_out = {}

        for label, backend, fft_b, dev in backends:
            cfg = SimulationConfig(
                f0=f0_thz,
                save_period=save_period,
                sw=True,
                fr=0.18,
                solver=solver_name,
                backend=backend,
                fft_backend=fft_b,
                **params,
            )
            if dev is not None:
                cfg.device = dev

            solver_obj = MMGNLSE(fiber=fiber, pulse=pulse, config=cfg)

            # Verify tensor device inside MMGNLSE on first solver
            if solver_name == "ssfm" and backend == "torch":
                print(f"  [Verify {label}] ctx.D device = {solver_obj.ctx.D.device}, dtype = {solver_obj.ctx.D.dtype}")

            _sync_gpu(dev)
            t0 = time.perf_counter()
            out = solver_obj.run()
            _sync_gpu(dev)
            timings[label] = time.perf_counter() - t0
            fields_out[label] = out["fields"][:, :, -1]

        t_nb = timings["numba"]
        f_nb = fields_out["numba"]

        if gpu_device:
            gpu_label = f"torch_{gpu_device}"
            speedup_str = f"{t_nb / timings[gpu_label]:.2f}x"
            rel_err = relative_field_error(f_nb, fields_out[gpu_label])
            ph_err = photon_number_error(pulse.fields, fields_out[gpu_label], omegas, f0_thz)
        else:
            speedup_str = "N/A"
            rel_err = relative_field_error(f_nb, fields_out["torch_cpu"])
            ph_err = photon_number_error(pulse.fields, fields_out["torch_cpu"], omegas, f0_thz)

        time_str = " | ".join([f"{timings[b[0]]:<14.3f}" for b in backends])
        print(f"{solver_name:<16} | {time_str} | {speedup_str:<12} | {rel_err:<13.3e} | {ph_err:.3e}")


if __name__ == "__main__":
    gpu_dev = detect_gpu_device()
    print_hardware_report(gpu_dev)
    fiber, pulse, f0_thz = build_multimode_setup(N=4096, num_modes=10, fiber_length=2e-3)
    benchmark_rhs_kernel(fiber, pulse, f0_thz, gpu_dev, n_runs=40)
    benchmark_all_solvers(fiber, pulse, f0_thz, gpu_dev)
