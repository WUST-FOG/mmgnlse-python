"""
Synthetic multimode soliton propagation example.

Demonstrates:
    - Three-mode nonlinear propagation
    - Differential modal group delay (walk-off)
    - Mode-dependent dispersion
    - Kerr and Raman nonlinearities
    - Adaptive RK4IP propagation
    - Temporal and spectral evolution

Outputs:
    results/multimode_soliton.npz
    results/multimode_soliton.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gmmnlse.core.config import SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.fiber.synthetic import make_synthetic_fiber
from gmmnlse.utils.io import save_simulation

# Physical parameters
WAVELENGTH_M = 835e-9
c_m_ps = 2.99792458e-4           # m/ps
f0 = c_m_ps / WAVELENGTH_M       # ~359.03 THz

NUM_MODES = 3
N_GRID = 2**12
TIME_WINDOW_PS = 4.0

TFWHM_PS = 0.05
BETA2_REF = -0.024948815481502

P_TOTAL_W = 5500.0

POWER_FRACTIONS = np.array([0.60, 0.30, 0.10])

DELTA_BETA1_PS_M = np.array([0.0, 1.5, 3.0])
BETA2_MODES_PS2_M = np.array([-0.025, -0.026, -0.027])

N2 = 2.6e-20
GAMMA_TARGET = 0.11

Z_SAVES = 200

DB_FLOOR = -20.0


# Characteristic lengths
def characteristic_lengths():
    """Calculate dispersion length and soliton period."""
    t0 = TFWHM_PS / (2 * np.arccosh(np.sqrt(2)))
    L_D = t0**2 / abs(BETA2_REF)
    z0 = (np.pi / 2) * L_D
    fiber_length = 3 * z0
    return L_D, z0, fiber_length

# Synthetic fiber
def build_fiber(fiber_length, f0):
    """
    Construct synthetic three-mode fiber.

    Includes:
        - Mode-dependent beta0
        - Differential group delay
        - Mode-dependent beta2
        - Scaled nonlinear overlap tensor
    """

    fiber = make_synthetic_fiber(
        num_modes=NUM_MODES,
        fiber_length=fiber_length,
    )

    # Use effective-index dispersion instead of Taylor betas.
    fiber.betas = None

    fiber.lambdas = np.linspace(
        650e-9,
        1100e-9,
        2000,
    )

    c_m_s = 299792458.0

    omega = 2 * np.pi * c_m_s / fiber.lambdas
    omega0 = 2 * np.pi * f0 * 1e12
    d_omega = omega - omega0

    neff = np.empty(
        (fiber.lambdas.size, NUM_MODES),
        dtype=np.float64,
    )

    for mode in range(NUM_MODES):

        beta0 = (1.450 - mode * 0.002) * omega0 / c_m_s
        beta1 = 1.450 / c_m_s + DELTA_BETA1_PS_M[mode] * 1e-12

        beta2 = BETA2_MODES_PS2_M[mode] * 1e-24

        beta = (
            beta0
            + beta1 * d_omega
            + 0.5 * beta2 * d_omega**2
        )

        neff[:, mode] = beta * c_m_s / omega

    fiber.neff = neff
    fiber.alpha = np.zeros(
        (1, fiber.lambdas.size)
    )

    # Nonlinear parameters
    fiber.n2 = N2
    omega0_ps = 2 * np.pi * f0
    gamma_factor = fiber.n2 * omega0_ps / c

    SR_scale = GAMMA_TARGET / gamma_factor

    # Work on a copy to avoid modifying shared tensor data.
    SR = np.array(fiber.SR, copy=True)

    for mode in range(NUM_MODES):

        mode_area_factor = 1.0 / (1.0 + 0.25 * mode)
        SR[mode, mode, mode, mode] *= mode_area_factor

    fiber.SR = SR * SR_scale

    return fiber


# Initial pulse
def build_initial_pulse():
    """Create multimode sech pulse."""

    coeffs = np.sqrt(POWER_FRACTIONS)

    return build_pulse(
        shape="Sech",
        peak_power=P_TOTAL_W,
        tfwhm=TFWHM_PS,
        time_window=TIME_WINDOW_PS,
        num_modes=NUM_MODES,
        N=N_GRID,
        coeffs=coeffs,
    )


# Simulation configuration
def build_simulation_config(f0, fiber_length):
    """Configure adaptive RK4IP solver."""

    save_period = fiber_length / Z_SAVES

    sim = SimulationConfig(
        f0=f0,
        fr=0.18,
        solver="rk4ip_adaptive",
        backend="torch",
        fft_backend="torch",
        device="cuda",
        save_period=save_period,
        deltaZ=save_period / 40,
    )

    return sim


# Plotting utilities
def to_db(values, reference=None, floor_db=DB_FLOOR):
    """
    Convert nonnegative intensity/power values to dB.

    If reference is None, normalize by the maximum value.
    """

    values = np.asarray(values, dtype=np.float64)

    if reference is None:
        reference = np.max(values)

    if reference <= 0:
        return np.full_like(values, floor_db)

    normalized = values / reference

    floor_linear = 10 ** (floor_db / 10)

    return 10 * np.log10(
        np.maximum(normalized, floor_linear)
    )


def make_axes(pulse, fields, f0, fiber_length, z0):
    """Construct time, frequency, and propagation axes."""

    n = fields.shape[0]

    dt = pulse.dt

    t = (
        np.arange(n) - n // 2
    ) * dt

    f = (
        f0
        + np.fft.fftshift(
            np.fft.fftfreq(n, d=dt)
        )
    )

    z = np.linspace(
        0,
        fiber_length,
        fields.shape[2],
    )

    z_normalized = z / z0

    return t, f, z, z_normalized


# Visualization
def plot_results(
    fields,
    t,
    f,
    z_normalized,
    output_path,
):
    """
    Plot temporal and spectral evolution.
    Top:
        Temporal intensity evolution in dB.

    Bottom:
        Input and output spectra in dB.
    """

    fig, axes = plt.subplots(
        2,
        NUM_MODES,
        figsize=(15, 8),
        constrained_layout=True,
    )

    for mode in range(NUM_MODES):

        intensity = np.abs(
            fields[:, mode, :]
        ) ** 2

        intensity_db = to_db(intensity)

        ax = axes[0, mode]

        mesh = ax.pcolormesh(
            t,
            z_normalized,
            intensity_db.T,
            shading="auto",
            cmap="turbo",
            vmin=DB_FLOOR,
            vmax=0,
        )

        fig.colorbar(
            mesh,
            ax=ax,
            label="Relative intensity (dB)",
        )

        ax.set(
            xlabel="Time (ps)",
            ylabel=r"Distance ($z/z_0$)",
            title=(
                f"Mode {mode}: Temporal Evolution "
                f"({POWER_FRACTIONS[mode]:.0%} input power)"
            ),
            xlim=(-0.5, 1.0),
        )

        # Preserve the original solver FFT convention.
        spectrum_in = np.abs(
            np.fft.fftshift(
                np.fft.ifft(fields[:, mode, 0])
            )
        ) ** 2

        spectrum_out = np.abs(
            np.fft.fftshift(
                np.fft.ifft(fields[:, mode, -1])
            )
        ) ** 2

        spectrum_in_db = to_db(spectrum_in)
        spectrum_out_db = to_db(spectrum_out)

        ax = axes[1, mode]

        ax.plot(
            f,
            spectrum_in_db,
            "k--",
            linewidth=1.5,
            label="Input",
        )

        ax.plot(
            f,
            spectrum_out_db,
            linewidth=1.5,
            label="Output",
        )

        ax.set(
            xlabel="Frequency (THz)",
            ylabel="Normalized spectral intensity (dB)",
            title=f"Mode {mode}: Spectrum",
            xlim=(f0 - 40, f0 + 40),
            ylim=(DB_FLOOR, 0),
        )

        ax.legend()

    fig.suptitle(
        "Multimode Soliton Propagation",
        fontsize=15,
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.show()


def main():

    script_dir = Path(__file__).resolve().parent

    results_dir = script_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Physical scales
    f0 = c / WAVELENGTH_M
    L_D, z0, fiber_length = characteristic_lengths()

    print("\n=== Multimode Soliton Simulation ===")
    print(f"Modes:          {NUM_MODES}")
    print(f"Wavelength:     {WAVELENGTH_M * 1e9:.1f} nm")
    print(f"Peak power:     {P_TOTAL_W:.1f} W")
    print(f"Dispersion L_D: {L_D:.5f} m")
    print(f"Soliton z0:     {z0:.5f} m")
    print(f"Fiber length:   {fiber_length:.5f} m")

    # Fiber and pulse
    fiber = build_fiber(
        fiber_length=fiber_length,
        f0=f0,
    )

    pulse = build_initial_pulse()
    sim = build_simulation_config(
        f0=f0,
        fiber_length=fiber_length,
    )

    # Propagation
    output = MMGNLSE(
        fiber=fiber,
        pulse=pulse,
        config=sim,
    ).run()

    print(
        f"\nSimulation completed in "
        f"{output['seconds']:.2f} s"
    )

    fields = output["fields"]

    t, f, z, z_normalized = make_axes(
        pulse=pulse,
        fields=fields,
        f0=f0,
        fiber_length=fiber_length,
        z0=z0,
    )

    data_path = results_dir / "multimode_soliton.npz"

    save_simulation(
        data_path,
        output,
        extra_data={
            "t": t,
            "f": f,
            "z": z,
            "z_normalized": z_normalized,
            "power_fractions": POWER_FRACTIONS,
            "delta_beta1_ps_m": DELTA_BETA1_PS_M,
            "beta2_modes_ps2_m": BETA2_MODES_PS2_M,
        },
        metadata={
            "fiber": "synthetic_multimode",
            "wavelength_nm": WAVELENGTH_M * 1e9,
            "num_modes": NUM_MODES,
            "P0_W": P_TOTAL_W,
            "tfwhm_ps": TFWHM_PS,
            "fiber_length_m": fiber_length,
            "dispersion_length_m": L_D,
            "soliton_period_m": z0,
            "solver": "rk4ip_adaptive",
            "backend": "torch",
            "device": "cuda",
        },
    )

    print(f"Saved simulation: {data_path}")

    figure_path = results_dir / "multimode_soliton.png"

    plot_results(
        fields=fields,
        t=t,
        f=f,
        z_normalized=z_normalized,
        output_path=figure_path,
    )

    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
