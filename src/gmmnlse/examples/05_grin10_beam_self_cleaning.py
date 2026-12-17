from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from gmmnlse.core.config import Fiber, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.utils.io import load_wiselab_fiber_raw, save_simulation


def build_grin10_fiber(fiber_dir: Path, num_modes: int, fiber_length: float, n2: float = 2.6e-20) -> Fiber:
    """Load raw WiseLabAEP GRIN10 files via io.py and convert units (fs^n/mm -> ps^n/m)."""
    raw = load_wiselab_fiber_raw(fiber_dir, num_modes=num_modes)

    # Convert betas from fs^n/mm to ps^n/m: factor = 0.001^(n - 1) for n = 0, 1, 2, ...
    betas_raw = raw["betas"][:, :num_modes]
    orders = np.arange(betas_raw.shape[0])[:, None]
    betas_ps_m = betas_raw * ((0.001) ** (orders - 1))

    SR = raw["SR"][:num_modes, :num_modes, :num_modes, :num_modes]

    fiber = Fiber(
        SR=SR,
        neff=np.zeros((2, num_modes)),
        lambdas=np.array([800e-9, 1600e-9]),
        alpha=np.zeros((1, 2)),
        n0=1.45,
        n2=n2,
        L0=fiber_length,
    )
    # Pass [beta_2, beta_3, ...] in ps^n/m with shape (num_modes, num_orders - 2)
    fiber.betas = betas_ps_m[2:, :].T
    fiber.beta1_rel = betas_ps_m[1, :] - betas_ps_m[1, 0]
    return fiber

def main():
    # physical & grid parameters
    wavelength_m = 1030e-9
    f0 = c / wavelength_m          # ~291.06 THz
    num_modes = 10
    fiber_length = 0.20            # 20 cm

    script_dir = Path(__file__).resolve().parent
    fiber_dir = (script_dir / "../../../data/GRIN10").resolve()
    fiber = build_grin10_fiber(fiber_dir, num_modes=num_modes, fiber_length=fiber_length, n2=2.6e-20)

    # multimode gaussian pulse (150 fs, 150 kW)
    N_grid = 2**13                 # 8192 points
    time_window = 10.0             # ps
    tfwhm = 0.15                   # ps
    P0 = 150000.0                  # 150 kW

    power_weights = np.array([0.40, 0.15, 0.15, 0.08, 0.08, 0.04, 0.04, 0.02, 0.02, 0.02])
    coeffs = np.sqrt(power_weights)

    pulse = build_pulse(
        shape="Gaussian",
        peak_power=P0,
        tfwhm=tfwhm,
        time_window=time_window,
        num_modes=num_modes,
        N=N_grid,
        coeffs=coeffs,
    )

    # solver configuration
    z_saves = 100
    save_period = fiber_length / z_saves
    sim = SimulationConfig(
        f0=f0,
        fr=0.18,
        sw=True,
        solver="rk4ip_adaptive",
        backend="torch",
        fft_backend="torch",
        save_period=save_period,
        deltaZ=save_period,
        tol=1e-4,
    )

    # run simulation & save output
    out_grin10 = MMGNLSE(fiber=fiber, pulse=pulse, config=sim).run()
    print(f"GRIN10 completed in {out_grin10['seconds']:.2f} s")

    fields = out_grin10["fields"]
    t_grid = np.linspace(-time_window / 2, time_window / 2, N_grid)
    f_grid = f0 + np.linspace(-N_grid / 2, N_grid / 2 - 1, N_grid) / (N_grid * pulse.dt)
    z_axis = np.linspace(0, fiber_length, fields.shape[2])

    save_simulation(
        script_dir / "results/grin10_1030nm_torch.npz",
        out_grin10,
        extra_data={"t": t_grid, "f": f_grid, "z": z_axis},
        metadata={"fiber": "GRIN10", "wavelength_nm": 1030.0, "P0_W": P0, "num_modes": num_modes},
    )

    # Nonlinear mode energy redistribution (Beam Self-Cleaning)
    mode_energies = np.sum(np.abs(fields) ** 2, axis=0) * pulse.dt
    mode_fractions = mode_energies / np.sum(mode_energies, axis=0, keepdims=True)

    plt.figure(figsize=(10, 4))
    for m in range(num_modes):
        plt.plot(z_axis * 100, mode_fractions[m, :], label=f"Mode {m}")
    plt.xlabel("Propagation Distance (cm)")
    plt.ylabel("Fractional Mode Energy")
    plt.title("GRIN10 (1030 nm): Nonlinear Mode Energy Redistribution")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(script_dir / "results/grin10_modes_torch.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
