from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from gmmnlse.core.config import Fiber, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse


def build_circular_birefringent_fiber(
    f0_thz: float,
    fiber_length: float,
    gamma: float = 0.025,           # Nonlinearity [1 / (W * m)]
    n2: float = 2.6e-20,            # Silica n2 [m^2 / W]
    delta_beta1_ps_m: float = 0.0,  # Differential group delay between circular modes [ps/m]
    beta2: float = 0.015,           # Normal dispersion (> 0) [ps^2 / m]
    beta3: float = 0.00004,         # Third-order dispersion [ps^3 / m]
) -> Fiber:
    """
    Build a 2-mode circularly polarized (A_+, A_-) fiber with both Kerr SR
    and vectorial Raman tensors (SR_raman_a, SR_raman_b).
    """
    num_modes = 2
    w0 = 2.0 * np.pi * f0_thz
    nonlin_const = n2 * w0 / c
    S0 = gamma / nonlin_const

    # Kerr overlap tensor in circular basis: SPM = 2/3, XPM = 4/3
    SR = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR[0, 0, 0, 0] = (2.0 / 3.0) * S0
    SR[1, 1, 1, 1] = (2.0 / 3.0) * S0
    SR[0, 0, 1, 1] = (2.0 / 3.0) * S0
    SR[0, 1, 0, 1] = (2.0 / 3.0) * S0
    SR[1, 1, 0, 0] = (2.0 / 3.0) * S0
    SR[1, 0, 1, 0] = (2.0 / 3.0) * S0

    # Isotropic Raman tensor S^(a)_ijkl in circular basis
    SR_a = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR_a[0, 0, 0, 0] = 1.0 * S0
    SR_a[1, 1, 1, 1] = 1.0 * S0
    SR_a[0, 0, 1, 1] = 1.0 * S0
    SR_a[1, 1, 0, 0] = 1.0 * S0

    # Anisotropic Raman tensor S^(b)_ijkl in circular basis
    SR_b = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR_b[0, 0, 0, 0] = 0.5 * S0
    SR_b[1, 1, 1, 1] = 0.5 * S0
    SR_b[0, 0, 1, 1] = 0.5 * S0
    SR_b[1, 1, 0, 0] = 0.5 * S0
    SR_b[0, 1, 0, 1] = 0.5 * S0
    SR_b[1, 0, 1, 0] = 0.5 * S0

    fiber = Fiber(
        SR=SR,
        neff=np.zeros((2, num_modes)),
        lambdas=np.array([800e-9, 1600e-9]),
        alpha=np.zeros((1, 2)),
        n0=1.45,
        n2=n2,
        L0=fiber_length,
    )
    fiber.SR_raman_a = SR_a
    fiber.SR_raman_b = SR_b
    fiber.betas = np.array([
        [beta2, beta3],
        [beta2, beta3],
    ], dtype=np.float64)
    fiber.beta1_rel = np.array([0.0, delta_beta1_ps_m], dtype=np.float64)
    return fiber

def compute_analytical_mi_gain(Omega_rad_ps: np.ndarray, beta2: float, gamma: float, P_x: float, P_y: float):
    """Analytical pure-Kerr vector MI gain g(Omega) [1/m] in normal dispersion."""
    gamma_spm = (2.0 / 3.0) * gamma
    gamma_xpm = (4.0 / 3.0) * gamma

    k2 = 0.5 * beta2 * (Omega_rad_ps ** 2)
    fx = k2 * (k2 + 2.0 * gamma_spm * P_x)
    fy = k2 * (k2 + 2.0 * gamma_spm * P_y)
    coupling_sq = (2.0 * k2 * gamma_xpm) ** 2 * P_x * P_y

    discriminant = np.sqrt((fx - fy) ** 2 + 4.0 * coupling_sq)
    K_sq_minus = 0.5 * (fx + fy - discriminant)
    K_sq_plus = 0.5 * (fx + fy + discriminant)

    gx = 2.0 * np.sqrt(np.maximum(-K_sq_minus, 0.0))
    gy = 2.0 * np.sqrt(np.maximum(-K_sq_plus, 0.0))
    return gx, gy

def main():
    script_dir = Path(__file__).resolve().parent

    wavelength_nm = 1064.0
    f0 = c / (wavelength_nm * 1e-9)  # ~281.76 THz
    fiber_length = 2.0               # 2.0 m

    gamma = 0.025
    beta2 = 0.015
    beta3 = 0.00004

    fiber = build_circular_birefringent_fiber(
        f0_thz=f0,
        fiber_length=fiber_length,
        gamma=gamma,
        delta_beta1_ps_m=0.0,
        beta2=beta2,
        beta3=beta3,
    )

    N_grid = 2**13
    time_window = 40.0
    tfwhm = 15.0
    P_total = 600.0

    coeffs = np.array([np.sqrt(0.5), np.sqrt(0.5)], dtype=np.complex128)
    base_pulse = build_pulse(
        shape="Gaussian",
        peak_power=P_total,
        tfwhm=tfwhm,
        time_window=time_window,
        num_modes=2,
        N=N_grid,
        coeffs=coeffs,
    )

    # Identical noise seed for fair comparison between Pure Kerr and Vectorial Raman
    rng = np.random.default_rng(42)
    noise = 1e-3 * (rng.standard_normal(base_pulse.fields.shape) + 1j * rng.standard_normal(base_pulse.fields.shape))
    base_pulse.fields = base_pulse.fields + noise

    z_saves = 100
    save_period = fiber_length / z_saves

    cases = [
        ("Pure Kerr (fr=0.0)", {"fr": 0.0, "raman_model": "blowwood"}),
        ("Vectorial Raman (fr=0.245)", {"fr": 0.245, "raman_model": "polarisation"}),
    ]

    outputs = {}
    for label, raman_opts in cases:
        sim = SimulationConfig(
            f0=f0,
            sw=True,
            solver="rk4ip_adaptive",
            backend="torch",
            fft_backend="torch",
            save_period=save_period,
            deltaZ=save_period,
            tol=1e-4,
            **raman_opts,
        )
        out = MMGNLSE(fiber=fiber, pulse=base_pulse, config=sim).run()
        print(f"{label:<28} completed in {out['seconds']:.2f} s")
        outputs[label] = out["fields"]

    # Frequency & wavelength Grids
    t = np.linspace(-time_window / 2, time_window / 2, N_grid)
    V = np.linspace(-N_grid / 2, N_grid / 2 - 1, N_grid) / (N_grid * base_pulse.dt)
    f_abs = f0 + V
    lambdas = np.where(f_abs > 10.0, (c / np.maximum(f_abs, 10.0)) * 1e9, np.nan)

    Px = float(np.max(np.abs(base_pulse.fields[:, 0]) ** 2))
    Py = float(np.max(np.abs(base_pulse.fields[:, 1]) ** 2))
    gx, gy = compute_analytical_mi_gain(2.0 * np.pi * V, beta2=beta2, gamma=gamma, P_x=Px, P_y=Py)


    # Visualization
    plt.figure(figsize=(11, 12))

    # Panel 1: Input vs Output Temporal Modulation (Vectorial Raman)
    f_ram = outputs["Vectorial Raman (fr=0.245)"]
    plt.subplot(4, 1, 1)
    plt.title("Vector Modulation Instability: Pure Kerr vs. Vectorial Raman ($h_a + h_b$)")
    plt.plot(t, np.abs(f_ram[:, 0, 0]) ** 2, "k--", label=r"$|A_+|^2$ Input")
    plt.plot(t, np.abs(f_ram[:, 0, -1]) ** 2, alpha=0.85, label=r"$|A_+|^2$ Output (z = 2 m)")
    plt.xlim([-15, 15])
    plt.xlabel("t [ps]")
    plt.ylabel(r"$|A|^2$ [W]")
    plt.legend()

    # Panel 2: Pure Kerr Spectrum (fr = 0)
    f_kerr = outputs["Pure Kerr (fr=0.0)"]
    AWx_k = np.fft.fftshift(np.fft.ifft(f_kerr[:, 0, -1]))
    AWy_k = np.fft.fftshift(np.fft.ifft(f_kerr[:, 1, -1]))
    plt.subplot(4, 1, 2)
    plt.semilogy(lambdas, np.abs(AWx_k) ** 2, label=r"$|\tilde{A}_+|^2$ (Pure Kerr)")
    plt.semilogy(lambdas, np.abs(AWy_k) ** 2, "--", label=r"$|\tilde{A}_-|^2$ (Pure Kerr)")
    plt.xlim([950, 1200])
    plt.ylim([1e-10, 1e2])
    plt.xlabel(r"$\lambda$ [nm]")
    plt.ylabel("Pure Kerr\nIntensity [a.u.]")
    plt.legend()

    # Panel 3: Vectorial Raman Spectrum (fr = 0.245, raman_model = "polarisation")
    AWx_r = np.fft.fftshift(np.fft.ifft(f_ram[:, 0, -1]))
    AWy_r = np.fft.fftshift(np.fft.ifft(f_ram[:, 1, -1]))
    plt.subplot(4, 1, 3)
    plt.semilogy(lambdas, np.abs(AWx_r) ** 2, label=r"$|\tilde{A}_+|^2$ (Vectorial Raman)")
    plt.semilogy(lambdas, np.abs(AWy_r) ** 2, "--", label=r"$|\tilde{A}_-|^2$ (Vectorial Raman)")
    plt.xlim([950, 1200])
    plt.ylim([1e-10, 1e2])
    plt.xlabel(r"$\lambda$ [nm]")
    plt.ylabel("Vectorial Raman\nIntensity [a.u.]")
    plt.legend()

    # Panel 4: Analytical Pure-Kerr MI Gain Curves
    plt.subplot(4, 1, 4)
    plt.plot(V, gx, label=r"$g_+(\Omega)$ (Analytical Pure-Kerr MI)")
    plt.plot(V, gy, "--", label=r"$g_-(\Omega)$")
    plt.xlim([-50, 50])
    plt.xlabel(r"$\Omega$ [THz]")
    plt.ylabel("Gain [1/m]")
    plt.legend()

    plt.tight_layout()
    plt.savefig(script_dir / "results/vector_mi_compare.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
