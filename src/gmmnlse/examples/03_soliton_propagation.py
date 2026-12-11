import numpy as np
from matplotlib import pyplot as plt

from gmmnlse.core.config import SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.metrics import (
    relative_energy_error,
    relative_field_error,
    relative_spectrum_error,
)
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.fiber.synthetic import make_synthetic_fiber

if __name__ == "__main__":
    # Numerical & physical parameters - N_sol = 1
    N = 2048
    num_modes = 1
    time_window = 10.0        # ps
    wavelength_nm = 1550.0    # nm
    f0_thz = (c * 1e9) / wavelength_nm
    w0 = 2.0 * np.pi * f0_thz

    beta2 = -0.020            # ps^2/m (anomalous GVD: -20 ps^2/km)
    gamma = 0.005             # 1/W/m  (5 1/W/km)
    n2_val = (gamma * c) / w0

    # Sech pulse with T0 = 0.10 ps -> FWHM = 2 * ln(1 + sqrt(2)) * T0 ≈ 0.1763 ps
    t0 = 0.10                 # ps
    tfwhm = 2.0 * np.log(1.0 + np.sqrt(2.0)) * t0

    # Fundamental soliton condition: N_sol^2 = (gamma * P0 * T0^2) / |beta2| = 1
    peak_power = abs(beta2) / (gamma * (t0**2))  # P0 = 400.0 W

    dispersion_length = (t0**2) / abs(beta2)     # L_D = 0.50 m
    soliton_period = 0.5 * np.pi * dispersion_length  # z0 = (pi / 2) * L_D ≈ 0.7854 m
    num_periods = 5.0
    fiber_length = num_periods * soliton_period  # Propagate over 5 soliton periods (~3.927 m)
    z_saves = 200

    # Sech Pulse (Pure GVD + SPM)
    fiber = make_synthetic_fiber(
        num_modes=1,
        lambda0=wavelength_nm * 1e-9,
        fiber_length=fiber_length,
    )
    fiber.n2 = n2_val
    fiber.betas = np.array([beta2])                 # Pure second-order dispersion
    fiber.alpha = np.zeros((1, len(fiber.lambdas))) # Lossless fiber

    pulse = build_pulse(
        shape="Sech",
        peak_power=peak_power,
        tfwhm=tfwhm,
        time_window=time_window,
        num_modes=1,
        N=N,
    )

    # Adaptive RK4IP Simulation (fr=0, sw=False)
    save_period = fiber_length / z_saves
    sim = SimulationConfig(
        f0=f0_thz,
        deltaZ=save_period,
        save_period=save_period,
        solver="rk4ip_adaptive",
        tol=1e-7,
        fr=0.0,     # Pure Kerr SPM (no Raman self-frequency shift)
        sw=False,   # Pure NLSE (no self-steepening)
    )

    result = MMGNLSE(fiber=fiber, pulse=pulse, config=sim).run()
    fields = result["fields"][:, 0, :]  # shape: (N, z_saves + 1)
    dt = result["dt"]

    t = np.linspace(-time_window / 2, time_window / 2, N)
    z_grid = np.linspace(0.0, fiber_length, fields.shape[1])
    z_sol_norm = z_grid / soliton_period

    # Analytical soliton verification

    # Exact N=1 soliton accumulates a uniform nonlinear phase phi(z) = z / (2 * L_D):
    # A(z, t) = sqrt(P0) * sech(t / T0) * exp(i * z / (2 * L_D))
    soliton_phase = fiber_length / (2.0 * dispersion_length)
    field_analytical = fields[:, 0] * np.exp(1j * soliton_phase)

    field_err = relative_field_error(field_analytical, fields[:, -1])
    spec_err = relative_spectrum_error(fields[:, 0], fields[:, -1])
    energy_err = relative_energy_error(fields[:, 0], fields[:, -1])

    print(f"Soliton peak power P0     : {peak_power:.2f} W")
    print(f"Dispersion length L_D     : {dispersion_length:.3f} m")
    print(f"Soliton period z0         : {soliton_period:.3f} m")
    print(f"Complex field error       : {field_err:.3e}")
    print(f"Spectral profile error    : {spec_err:.3e}")
    print(f"Relative energy error     : {energy_err:.3e}")

    # Track peak power stability across all 5 soliton periods
    intensities = np.abs(fields) ** 2
    peak_power_z = np.max(intensities, axis=0) / peak_power

    # Plot figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor="w")

    # Panel 1: Invariant spatiotemporal propagation over 5 z0
    ax0 = axes[0]
    im = ax0.pcolormesh(
        t,
        z_sol_norm,
        (intensities / peak_power).T,
        shading="auto",
    )
    ax0.set_xlim([-0.8, 0.8])
    ax0.set_xlabel("Time (ps)")
    ax0.set_ylabel(r"Soliton Periods ($z / z_0$)")
    ax0.set_title(r"Fundamental Soliton ($N = 1$) Evolution")
    fig.colorbar(im, ax=ax0, label="Normalized Power")

    # Panel 2: Input vs. Output temporal profile at z = 5 z0
    ax1 = axes[1]
    ax1.plot(t, intensities[:, 0] / peak_power, "k-", lw=2.2, label=r"Input ($z = 0$)")
    ax1.plot(
        t,
        intensities[:, -1] / peak_power,
        "o",
        color="#d62728",
        markersize=4.0,
        markevery=12,
        label=r"Output ($z = 5\,z_0$)",
    )
    ax1.set_xlim([-0.8, 0.8])
    ax1.set_xlabel("Time (ps)")
    ax1.set_ylabel("Normalized Power")
    ax1.set_title(f"Shape Invariance (Field Err = {field_err:.1e})")
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(True, alpha=0.25)

    # Panel 3: Peak power stability P_peak(z) / P0 vs. z / z0
    ax2 = axes[2]
    ax2.plot(z_sol_norm, peak_power_z, color="#1f77b4", lw=2.0, label=r"$P_{\mathrm{peak}}(z) / P_0$")
    ax2.axhline(1.0, color="k", linestyle="--", lw=1.2, label="Ideal Soliton Balance (1.0)")
    ax2.set_ylim([0.98, 1.02])
    ax2.set_xlabel(r"Soliton Periods ($z / z_0$)")
    ax2.set_ylabel("Normalized Peak Power")
    ax2.set_title("GVD–SPM Balance Stability")
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig("fundamental_soliton_propagation.png", dpi=200)
    plt.show()

