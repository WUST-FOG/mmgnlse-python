from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from gmmnlse.core.config import Fiber, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.metrics import photon_number_error, relative_field_error
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.utils.io import load_wiselab_fiber_raw, save_simulation


def build_om4_fiber(fiber_dir: Path, num_modes: int, fiber_length: float, n2: float = 2.6e-20) -> Fiber:
    """
    Load OM4_6 files via io.py.
    Keys: ['betas', 'S_ijkl', 'sparse_indices', 'sparse_values']
    Units: already in [m] and [ps^n / m] (no unit conversion needed).
    """
    raw = load_wiselab_fiber_raw(fiber_dir, num_modes=num_modes)

    # Betas are already in [1/m, ps/m, ps^2/m, ps^3/m]
    betas_ps_m = raw["betas"][:, :num_modes]

    # Support both 'S_ijkl' (which I had in my mode solver) and 'SR' (WiseLabAEP)
    sr_key = "S_ijkl" if "S_ijkl" in raw else "SR"
    SR = raw[sr_key][:num_modes, :num_modes, :num_modes, :num_modes]

    fiber = Fiber(
        SR=SR,
        neff=np.zeros((2, num_modes)),
        lambdas=np.array([800e-9, 1600e-9]),
        alpha=np.zeros((1, 2)),
        n0=1.458,
        n2=n2,
        L0=fiber_length,
    )
    # Pass [beta_2, beta_3] in ps^n/m with shape (num_modes, 2)
    fiber.betas = betas_ps_m[2:, :].T
    fiber.beta1_rel = betas_ps_m[1, :] - betas_ps_m[1, 0]
    return fiber

def main():

    wavelength_m = 1550e-9
    f0 = c / wavelength_m          # ~193.41 THz
    num_modes = 6
    fiber_length = 1.0             # 1.0 m OM4 fiber

    script_dir = Path(__file__).resolve().parent
    fiber_dir = (script_dir / "../../../data/OM4_6").resolve()
    fiber = build_om4_fiber(fiber_dir, num_modes=num_modes, fiber_length=fiber_length, n2=2.6e-20)

    # Multimode sech pulse (100 fs, 40 kW)
    N_grid = 2**14                 # 16384 points (captures short-wavelength dispersive waves)
    time_window = 15.0             # ps
    tfwhm = 0.10                   # ps
    P0 = 40000.0                   # 40 kW

    power_weights = np.array([0.35, 0.20, 0.20, 0.10, 0.10, 0.05])
    coeffs = np.sqrt(power_weights)

    pulse = build_pulse(
        shape="Sech",
        peak_power=P0,
        tfwhm=tfwhm,
        time_window=time_window,
        num_modes=num_modes,
        N=N_grid,
        coeffs=coeffs,
    )

    z_saves = 200
    save_period = fiber_length / z_saves
    results = {}
    for model_name in ["gnlse", "envelope_uppe"]:
        sim = SimulationConfig(
            f0=f0,
            fr=0.18,
            sw=True,
            nonlinear_model=model_name,
            solver="rk4ip_adaptive",
            backend="torch",
            fft_backend="torch",
            device="cuda",
            save_period=save_period,
            deltaZ=save_period,
            tol=2e-4,
        )

        out = MMGNLSE(fiber=fiber, pulse=pulse, config=sim).run()

        # Summed over all 6 modes
        t_grid = np.linspace(-time_window / 2, time_window / 2, N_grid)
        z_axis = np.linspace(0, fiber_length, out["fields"].shape[2])
        f_grid = f0 + np.linspace(-N_grid / 2, N_grid / 2 - 1, N_grid) / (N_grid * pulse.dt)
        omegas = 2 * np.pi * np.fft.fftfreq(pulse.fields.shape[0], d=pulse.dt)

        save_simulation(f"./results/om4_6_{model_name}.npz",
            out,
            extra_data={"t": t_grid, "f": f_grid, "z": z_axis},
            metadata={
                "fiber": "OM4_6",
                "nonlinear_model": model_name,
                "wavelength_nm": 1550.0,
                "P0_W": P0,
                "num_modes": num_modes,
                "seconds": out["seconds"],
            },
        )

        f_end = out["fields"][:, :, -1]
        ph_err = photon_number_error(pulse.fields, f_end, omegas, f0)
        print(f"[{model_name:<13}] Time: {out['seconds']:6.2f} s | Photon Err: {ph_err:.3e}")
        results[model_name] = f_end

    # Quantitative error comparison (GMMNLSE vs. Envelope-UPPE)
    f_gnlse = results["gnlse"]
    f_uppe = results["envelope_uppe"]

    rel_time_err = relative_field_error(f_gnlse, f_uppe)
    spec_gnlse = np.sum(np.abs(np.fft.ifftshift(np.fft.ifft(f_gnlse, axis=0), axes=0)) ** 2, axis=1)
    spec_uppe = np.sum(np.abs(np.fft.ifftshift(np.fft.ifft(f_uppe, axis=0), axes=0)) ** 2, axis=1)
    rel_spec_err = float(np.linalg.norm(spec_gnlse - spec_uppe) / np.linalg.norm(spec_gnlse))

    print("-" * 64)
    print(f"Relative Field Error (Time)     : {rel_time_err:.3e}")
    print(f"Relative Spectral Power Error   : {rel_spec_err:.3e}")
    print("-" * 64)

    # Two-Panel Plot: Overlaid spectra + spectral difference (dB)
    db_gnlse = 10 * np.log10(spec_gnlse / np.max(spec_gnlse) + 1e-12)
    db_uppe = 10 * np.log10(spec_uppe / np.max(spec_uppe) + 1e-12)

    _fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(f_grid, db_gnlse, label="Standard GMMNLSE", linewidth=1.5)
    ax1.plot(f_grid, db_uppe, "--", label="Envelope-UPPE", linewidth=1.5)
    ax1.set_ylabel("Normalized Spectral Intensity (dB)")
    ax1.set_title(f"OM4_6: GMMNLSE vs. Envelope-UPPE (Rel. Spectral Error = {rel_spec_err:.2e})")
    ax1.set_ylim([-55, 5])
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Bottom panel: point-by-point dB difference where signal is above -55 dB
    mask = np.maximum(db_gnlse, db_uppe) > -55.0
    diff_db = np.where(mask, db_uppe - db_gnlse, np.nan)
    ax2.plot(f_grid, diff_db, color="tab:red", linewidth=1.2)
    ax2.axhline(0.0, color="k", linestyle=":", linewidth=1)
    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel("Difference (dB)\n(UPPE - GMMNLSE)")
    ax2.set_xlim([120, 450])
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(script_dir / "results/om4_6_comparison.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
