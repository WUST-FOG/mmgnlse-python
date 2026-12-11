import numpy as np
from matplotlib import pyplot as plt

from gmmnlse.core.config import SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.metrics import relative_energy_error, relative_field_error
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.fiber.synthetic import make_synthetic_fiber

if __name__ == "__main__":

    # Numerical & physical parameters
    N = 2048
    num_modes = 1
    time_window = 10.0        # ps
    wavelength_nm = 1550.0    # nm
    f0_thz = (c * 1e9) / wavelength_nm

    beta2 = -0.020            # ps^2/m (anomalous dispersion: -20 ps^2/km)
    tfwhm = 0.1665            # ps -> 1/e intensity half-width T0 = tfwhm / 1.665 = 0.10 ps
    t0 = tfwhm / (2 * np.sqrt(np.log(2)))
    peak_power = 100.0        # W

    # Dispersion length L_D = T0^2 / |beta2| = 0.50 m
    dispersion_length = (t0**2) / abs(beta2)
    fiber_length = 3.0 * dispersion_length  # Propagate over 3 L_D (1.50 m)
    z_saves = 150

    # Fiber & Initial Gaussian Pulse
    fiber = make_synthetic_fiber(
        num_modes=num_modes,
        lambda0=wavelength_nm * 1e-9,
        fiber_length=fiber_length,
    )
    fiber.n2 = 0.0                                  # Pure linear dispersion (no SPM)
    fiber.betas = np.array([beta2])                 # Direct Taylor dispersion input
    fiber.alpha = np.zeros((1, len(fiber.lambdas))) # Lossless fiber

    pulse = build_pulse(
        shape="Gaussian",
        peak_power=peak_power,
        tfwhm=tfwhm,
        time_window=time_window,
        num_modes=1,
        N=N,
    )

    # Run adaptive RK4IP
    save_period = fiber_length / z_saves
    sim = SimulationConfig(
        f0=f0_thz,
        deltaZ=save_period,
        save_period=save_period,
        solver="rk4ip_adaptive",
        tol=1e-7,
        fr=0.0,
        sw=False,
    )

    result = MMGNLSE(fiber=fiber, pulse=pulse, config=sim).run()
    fields = result["fields"][:, 0, :]  # shape: (N, z_saves + 1)
    dt = result["dt"]

    t = np.linspace(-time_window / 2, time_window / 2, N)
    z_grid = np.linspace(0.0, fiber_length, fields.shape[1])
    z_norm = z_grid / dispersion_length


    # Analytical verification

    # Exact analytical complex field at z = L:
    # A(z, t) = A0 * sqrt(T0^2 / (T0^2 - i * beta2 * z)) * exp(-t^2 / (2 * (T0^2 - i * beta2 * z)))
    q_final = t0**2 - 1j * beta2 * fiber_length
    field_analytical = (
        np.sqrt(peak_power)
        * np.sqrt((t0**2) / q_final)
        * np.exp(-(t**2) / (2.0 * q_final))
    )

    field_err = relative_field_error(field_analytical, fields[:, -1])
    energy_err = relative_energy_error(fields[:, 0], fields[:, -1])
    print(f"Dispersion length L_D     : {dispersion_length:.3f} m")
    print(f"Relative field error      : {field_err:.3e}")
    print(f"Relative energy error     : {energy_err:.3e}")

    # Measure RMS temporal width along propagation distance z
    intensities = np.abs(fields) ** 2  # (N, z_saves + 1)
    rms_widths = np.sqrt(
        np.sum((t[:, None] ** 2) * intensities, axis=0) / np.sum(intensities, axis=0)
    )
    broadening_num = rms_widths / rms_widths[0]
    broadening_exact = np.sqrt(1.0 + z_norm**2)

    # Plot figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor="w")

    # Panel 1: Spatiotemporal intensity evolution |A(z, t)|^2
    ax0 = axes[0]
    im = ax0.pcolormesh(
        t,
        z_norm,
        (intensities / peak_power).T,
        shading="auto"
    )
    ax0.set_xlim([-1.2, 1.2])
    ax0.set_xlabel("Time (ps)")
    ax0.set_ylabel(r"Normalized Distance ($z / L_D$)")
    ax0.set_title("Temporal Broadening Evolution")
    fig.colorbar(im, ax=ax0, label="Normalized Power")

    # Panel 2: Input vs. Output at z = 3 L_D (Numerical vs. Analytical)
    ax1 = axes[1]
    ax1.plot(t, intensities[:, 0] / peak_power, "k--", lw=1.5, label=r"Input ($z = 0$)")
    ax1.plot(
        t,
        np.abs(field_analytical) ** 2 / peak_power,
        color="#1f77b4",
        lw=2.5,
        label=r"Analytical ($z = 3\,L_D$)",
    )
    ax1.plot(
        t,
        intensities[:, -1] / peak_power,
        "o",
        color="#d62728",
        markersize=3.5,
        markevery=14,
        label="MMGNLSE (RK4IP)",
    )
    ax1.set_xlim([-1.2, 1.2])
    ax1.set_xlabel("Time (ps)")
    ax1.set_ylabel("Normalized Power")
    ax1.set_title(f"Output Profile (Field Err = {field_err:.1e})")
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(True, alpha=0.25)

    # Panel 3: Broadening Factor tau(z) / tau_0 vs. z / L_D
    ax2 = axes[2]
    ax2.plot(
        z_norm,
        broadening_exact,
        color="#1f77b4",
        lw=2.2,
        label=r"Theory: $\sqrt{1 + (z/L_D)^2}$",
    )
    ax2.plot(
        z_norm[::6],
        broadening_num[::6],
        "o",
        color="#d62728",
        markersize=4.5,
        label="MMGNLSE Simulation",
    )
    ax2.set_xlabel(r"Normalized Distance ($z / L_D$)")
    ax2.set_ylabel(r"Pulse Broadening Factor ($\tau(z) / \tau_0$)")
    ax2.set_title("RMS Pulse Width Scaling")
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig("gvd_pulse_broadening.png", dpi=200)
    plt.show()

