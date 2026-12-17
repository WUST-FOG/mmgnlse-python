from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from gmmnlse.core.config import Fiber, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.utils.io import save_simulation


def build_birefringent_fiber(
    f0_thz: float,
    fiber_length: float,
    gamma: float = 0.025,           # Nonlinearity [1 / (W * m)]
    n2: float = 2.6e-20,            # Silica n2 [m^2 / W]
    delta_beta1_ps_m: float = 0.35, # Group birefringence (walk-off between x and y) [ps/m]
    beta2_x: float = -0.015,        # Anomalous GVD for slow axis (x) [ps^2/m]
    beta2_y: float = -0.015,        # Anomalous GVD for fast axis (y) [ps^2/m]
    beta3: float = 0.0001,          # Third-order dispersion [ps^3/m]
    coherent_fwm: bool = False,          # False for high-birefringence (averages out beat length)
) -> Fiber:
    """
    Construct a 2-mode (x, y) linearly birefringent Fiber for Coupled GNLSE (CGNLSE)
    with full vectorial Kerr and Lin-Agrawal anisotropic Raman (h_a + h_b) tensors.
    Mode 0 = Slow axis (x), Mode 1 = Fast axis (y).
    """
    num_modes = 2
    w0 = 2.0 * np.pi * f0_thz
    nonlin_const = n2 * w0 / c
    S0 = gamma / nonlin_const

    # 1. Kerr overlap tensor in linear polarization basis (x, y)
    SR = np.zeros((2, 2, 2, 2), dtype=np.float64)
    # SPM: |A_x|^2 A_x
    SR[0, 0, 0, 0] = 1.0 * S0
    SR[1, 1, 1, 1] = 1.0 * S0
    # XPM: (2/3) |A_y|^2 A_x  (split across (0,0,1,1) and (0,1,0,1) -> 1/3 + 1/3 = 2/3)
    SR[0, 0, 1, 1] = (1.0 / 3.0) * S0
    SR[0, 1, 0, 1] = (1.0 / 3.0) * S0
    SR[1, 1, 0, 0] = (1.0 / 3.0) * S0
    SR[1, 0, 1, 0] = (1.0 / 3.0) * S0
    # Coherent FWM: (1/3) A_y^2 A_x^* (only active in low-birefringence fibers)
    if coherent_fwm:
        SR[0, 1, 1, 0] = (1.0 / 3.0) * S0
        SR[1, 0, 0, 1] = (1.0 / 3.0) * S0

    # 2. Isotropic Raman tensor S^(a)_ijkl: parallel + cross-intensity density
    SR_a = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR_a[0, 0, 0, 0] = 1.0 * S0
    SR_a[1, 1, 1, 1] = 1.0 * S0
    SR_a[0, 0, 1, 1] = 1.0 * S0
    SR_a[1, 1, 0, 0] = 1.0 * S0

    # 3. Anisotropic / Orthogonal Raman tensor S^(b)_ijkl
    SR_b = np.zeros((2, 2, 2, 2), dtype=np.float64)
    SR_b[0, 0, 0, 0] = 1.0 * S0
    SR_b[1, 1, 1, 1] = 1.0 * S0
    # Orthogonal Raman exchange: 0.5 * h_b * (A_x A_y^* + A_y A_x^*) * A_y
    SR_b[0, 1, 0, 1] = 0.5 * S0
    SR_b[1, 0, 1, 0] = 0.5 * S0
    if coherent_fwm:
        SR_b[0, 1, 1, 0] = 0.5 * S0
        SR_b[1, 0, 0, 1] = 0.5 * S0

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
    fiber.betas = np.array(
        [
            [beta2_x, beta3],  # Mode 0 (Slow axis, x)
            [beta2_y, beta3],  # Mode 1 (Fast axis, y)
        ],
        dtype=np.float64,
    )
    fiber.beta1_rel = np.array([0.0, delta_beta1_ps_m], dtype=np.float64)
    return fiber


def compute_stokes_along_z(fields: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """
    Compute pulse-integrated Stokes parameters (S0, S1, S2, S3) and Degree of Polarization
    along propagation distance z from fields of shape (N, 2, num_saves).
    """
    Ax = fields[:, 0, :]
    Ay = fields[:, 1, :]

    Ix = np.sum(np.abs(Ax) ** 2, axis=0) * dt
    Iy = np.sum(np.abs(Ay) ** 2, axis=0) * dt
    cross = np.sum(Ax * np.conj(Ay), axis=0) * dt

    S0 = Ix + Iy
    S1 = Ix - Iy
    S2 = 2.0 * np.real(cross)
    S3 = 2.0 * np.imag(cross)
    dop = np.sqrt(S1**2 + S2**2 + S3**2) / np.maximum(S0, 1e-30)

    return {"S0": S0, "S1": S1, "S2": S2, "S3": S3, "DOP": dop, "Ex": Ix, "Ey": Iy}


def main():

    wavelength_m = 1560e-9
    f0 = c / wavelength_m          # ~192.17 THz
    fiber_length = 2.0             # 2.0 m fiber

    fiber = build_birefringent_fiber(
        f0_thz=f0,
        fiber_length=fiber_length,
        gamma=0.025,               # 25 W^-1 km^-1 = 0.025 W^-1 m^-1
        delta_beta1_ps_m=0.35,     # 0.35 ps/m walk-off -> 0.70 ps linear separation over 2 m
        beta2_x=-0.015,
        beta2_y=-0.015,
        beta3=0.0001,
        coherent_fwm=False,
    )

    # Initial pulse polarized at 45 Degrees (50% Slow Axis X, 50% Fast Axis Y)
    N_grid = 2**12                 # 4096 points
    time_window = 8.0              # ps
    tfwhm = 0.12                   # 120 fs pulse
    P_total = 350.0                # 350 W total peak power (above trapping threshold)

    coeffs = np.array([np.sqrt(0.5), np.sqrt(0.5)], dtype=np.complex128)
    pulse = build_pulse(
        shape="Sech",
        peak_power=P_total,
        tfwhm=tfwhm,
        time_window=time_window,
        num_modes=2,
        N=N_grid,
        coeffs=coeffs,
    )

    # Setup: vectorial Raman enabled via raman_model='polarisation', fr=0.245
    z_saves = 100
    save_period = fiber_length / z_saves
    sim = SimulationConfig(
        f0=f0,
        fr=0.245,
        raman_model="polarisation",
        sw=True,
        solver="rk4ip_adaptive",
        backend="torch",
        fft_backend="torch",
        save_period=save_period,
        deltaZ=save_period,
        tol=1e-4,
    )

    out = MMGNLSE(fiber=fiber, pulse=pulse, config=sim).run()
    print(f"Birefringent Soliton Trapping completed in {out['seconds']:.2f} s")

    fields = out["fields"]         # Shape: (N_grid, 2, z_saves + 1)
    t_grid = np.linspace(-time_window / 2, time_window / 2, N_grid)
    f_grid = f0 + np.linspace(-N_grid / 2, N_grid / 2 - 1, N_grid) / (N_grid * pulse.dt)
    z_axis = np.linspace(0, fiber_length, fields.shape[2])

    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "results"
    save_simulation(
        results_dir / "birefringent_soliton_trapping.npz",
        out,
        extra_data={"t": t_grid, "f": f_grid, "z": z_axis},
        metadata={
            "example": "birefringent_soliton_trapping",
            "wavelength_nm": 1560.0,
            "P_total_W": P_total,
            "delta_beta1_ps_m": 0.35,
            "raman_model": "polarisation",
        },
    )

    # Visualization: temporal evolution, spectra, and orthogonal Raman energy transfer
    stokes = compute_stokes_along_z(fields, pulse.dt)

    _fig, axes = plt.subplots(3, 2, figsize=(12, 10))

    for idx, axis_name in enumerate(["Slow Axis (X)", "Fast Axis (Y)"]):
        I_tz = np.abs(fields[:, idx, :]) ** 2
        im = axes[0, idx].pcolormesh(t_grid, z_axis, I_tz.T, shading="auto", cmap="inferno")
        plt.colorbar(im, ax=axes[0, idx], label="Intensity (W)")
        axes[0, idx].set_title(f"{axis_name} — Temporal Evolution")
        axes[0, idx].set_xlabel("Time (ps)")
        axes[0, idx].set_ylabel("Distance (m)")
        axes[0, idx].set_xlim([-0.8, 2.0])

    for idx, axis_name in enumerate(["Slow Axis (X)", "Fast Axis (Y)"]):
        spec_in = np.abs(np.fft.ifftshift(np.fft.ifft(fields[:, idx, 0]))) ** 2
        spec_out = np.abs(np.fft.ifftshift(np.fft.ifft(fields[:, idx, -1]))) ** 2
        axes[1, idx].plot(f_grid, spec_in / np.max(spec_in), "k--", label="Input (z = 0)")
        axes[1, idx].plot(f_grid, spec_out / np.max(spec_out), label=f"Output (z = {fiber_length:.1f} m)")
        axes[1, idx].set_title(f"{axis_name} — Spectrum")
        axes[1, idx].set_xlabel("Frequency (THz)")
        axes[1, idx].set_ylabel("Normalized Power")
        axes[1, idx].set_xlim([f0 - 15, f0 + 10])
        axes[1, idx].legend()

    axes[2, 0].plot(z_axis, stokes["Ex"] / stokes["S0"], label="Slow Axis (X) Fraction")
    axes[2, 0].plot(z_axis, stokes["Ey"] / stokes["S0"], "--", label="Fast Axis (Y) Fraction")
    axes[2, 0].set_title("Orthogonal Raman Energy Transfer ($h_b$)")
    axes[2, 0].set_xlabel("Distance (m)")
    axes[2, 0].set_ylabel("Energy Fraction")
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    axes[2, 1].plot(z_axis, stokes["S1"] / stokes["S0"], label="$S_1 / S_0$ (Linear X/Y)")
    axes[2, 1].plot(z_axis, stokes["S2"] / stokes["S0"], label="$S_2 / S_0$ (Diagonal)")
    axes[2, 1].plot(z_axis, stokes["S3"] / stokes["S0"], label="$S_3 / S_0$ (Circular)")
    axes[2, 1].plot(z_axis, stokes["DOP"], "k:", linewidth=1.5, label="DOP")
    axes[2, 1].set_title("Normalized Stokes Parameters")
    axes[2, 1].set_xlabel("Distance (m)")
    axes[2, 1].set_ylabel("Stokes Value")
    axes[2, 1].legend(fontsize=8)
    axes[2, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "birefringent_soliton_trapping.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
