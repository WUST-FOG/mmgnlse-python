import time
import math
import numpy as np
from matplotlib import pyplot as plt

from src.gmmnlse.core.mmgnlse import MMGNLSE
from src.gmmnlse.core.config import SimulationConfig
from src.gmmnlse.core.constants import c
from src.gmmnlse.core.metrics import (
    relative_field_error,
    relative_energy_error,
    relative_spectrum_error,
    smoothed_spectrum_error,
    temporal_centroid_error_fs,
    photon_number_error,
)
from src.gmmnlse.fiber.synthetic import make_synthetic_fiber
from src.gmmnlse.fiber.pulse import build_pulse


# Numerical & Physical Parameters (Dudley et al., RMP 2006)
N = 2**14                 # Grid points
time_window = 12.5        # ps
z_saves = 200             # Number of saved z-slices
fiber_length = 0.15       # m (15 cm)
wavelength_nm = 835.0     # nm
gamma = 0.11              # 1/W/m
peak_power = 10000.0      # W
duration = 0.050          # ps (50 fs FWHM)

f0_thz = (c * 1e9) / wavelength_nm   # ~359.0329 THz
w0 = 2 * np.pi * f0_thz              # rad/ps
n2_val = (gamma * c) / w0            # ~1.4618e-20 m^2/W


# Tapered Taylor Dispersion (Prevents Edge Explosion in MPA)
betas = np.array([
    -11.830e-3,   # beta_2 [ps^2/m]
     8.1038e-5,   # beta_3 [ps^3/m]
    -9.5205e-8,   # beta_4 [ps^4/m]
     2.0737e-10,  # beta_5 [ps^5/m]
    -5.3943e-13,  # beta_6 [ps^6/m]
     1.3486e-15,  # beta_7 [ps^7/m]
    -2.5495e-18,  # beta_8 [ps^8/m]
     3.0524e-21,  # beta_9 [ps^9/m]
    -1.7140e-24   # beta_10 [ps^10/m]
])

lambdas_taylor = np.linspace(350e-9, 2200e-9, 5000)
w_taylor = 2 * np.pi * (c / lambdas_taylor)
dw = w_taylor - w0

# Smooth super-Gaussian frequency window prevents dw^10 blow-up at grid edges
taper = np.exp(-0.5 * (dw / 1200.0)**4)

beta_taylor = (1.45 * w_taylor / c)
for order_idx, beta_val in enumerate(betas):
    n = order_idx + 2
    weight = 1.0 if n == 2 else taper
    beta_taylor += weight * (beta_val / math.factorial(n)) * (dw**n)

num_modes = 1
neff_taylor = np.tile((beta_taylor * c / w_taylor).reshape(-1, 1), (1, num_modes))

fiber = make_synthetic_fiber(
    num_modes=num_modes,
    num_lambda=len(lambdas_taylor),
    lambda0=wavelength_nm * 1e-9,
    fiber_length=fiber_length,
)
fiber.n2 = n2_val
fiber.lambdas = lambdas_taylor
fiber.neff = neff_taylor
fiber.alpha = np.zeros((1, len(lambdas_taylor)))

# Initial Hyperbolic Secant (Sech) pulse
t = np.linspace(-time_window / 2, time_window / 2, N)
dt = time_window / N
initial_pulse = build_pulse('Sech', peak_power, duration, time_window, num_modes, N)

# Solver configurations (SSFM, RK4IP, MPA, MPA Vectorized)
common_cfg = {
    "f0": f0_thz,
    "sw": True,
    "fr": 0.18,
    "save_period": fiber_length / z_saves,
    "check_nan": True,
    "verbose": False,
    "gpu_yes": False,
    "fft_backend": "numpy",
    "SK_factor": 1.0,
}

solvers = {
    "SSFM": SimulationConfig(
        **common_cfg,
        solver="ssfm",
        deltaZ=1.5e-5,    # Matches MPA's internal sub-step spacing (10,000 steps over 0.15 m -> save_freq = 50)
        #deltaZ=7.5e-5,   # Matches MPA's macro-step M * deltaZ (2,000 steps over 0.15 m -> save_freq = 10)
    ),
    "SSFM Adaptive": SimulationConfig(
        **common_cfg,
        solver="ssfm_adaptive",
        deltaZ=fiber_length / z_saves,  # 7.5e-4 m (allows full step expansion up to save_period)
        tol=3e-4,                       # ~1e-7 photon error, 3-4x faster than tol=1e-5
    ),
    "RK4IP Adaptive": SimulationConfig(
        **common_cfg,
        solver="rk4ip_adaptive",
        deltaZ=fiber_length / z_saves,  # 7.5e-4 m macro-interval
        tol=3e-4,                       # setting tol = 3e-4 cuts while keeping Photon Err ~ 1e-7.
        #tol=1e-5,                       # Hult (2007) RK4IP local error tolerance
    ),
    "RK4IP Fixed": SimulationConfig(
        **common_cfg,
        solver="rk4ip_fixed",
        deltaZ=1.5e-5,
    ),
    "MPA": SimulationConfig(
        **common_cfg,
        solver="mpa",
        deltaZ=1.5e-5,
        M=5,
        n_tot_max=10,
        n_tot_min=2,
        tol=1e-4,
    ),
    "MPA Vectorized": SimulationConfig(
        **common_cfg,
        solver="mpa_vectorized",
        deltaZ=1.5e-5,
        M=5,
        n_tot_max=10,
        n_tot_min=2,
        tol=1e-4,
    ),
}

# Run solvers, compute metrics & plot 6-panel comparison
f_grid = f0_thz + np.fft.fftshift(np.fft.fftfreq(N, d=dt))
omegas_grid = 2 * np.pi * np.fft.fftfreq(N, d=dt) # Frequency grid (rad/ps) for photon number conservation check
valid = f_grid > 0
wl_grid = (c * 1e9) / f_grid[valid]

fig, axes = plt.subplots(2, 6, figsize=(24, 8), facecolor="w", edgecolor="k")
outputs = {}

header = (
    f"{'Solver':<16} | {'Time (s)':<8} | {'Field Err':<9} | {'Spec Err':<9} | "
    f"{'Env Err':<9} | {'dt_c (fs)':<9} | {'Energy Err':<10} | {'Photon Err'}"
)
print(header)
print("-" * len(header))

for i, (name, cfg) in enumerate(solvers.items()):
    t_start = time.perf_counter()
    res = MMGNLSE(fiber=fiber, pulse=initial_pulse, config=cfg).run()
    elapsed = time.perf_counter() - t_start

    fields = res["fields"][:, 0, :]  # Mode 0: shape (N, z_saves + 1)
    outputs[name] = fields
    z_grid = np.linspace(0, fiber_length, fields.shape[1])

    # Metrics relative to SSFM (and energy conservation vs t=0)
    ref_final = outputs["SSFM"][:, -1]
    cur_final = fields[:, -1]
    f_err = relative_field_error(ref_final, cur_final)
    s_err = relative_spectrum_error(ref_final, cur_final)
    env_err = smoothed_spectrum_error(ref_final, cur_final, smooth_bins=15)
    dtc_err = temporal_centroid_error_fs(ref_final, cur_final, dt)
    e_err = relative_energy_error(initial_pulse.fields[:, 0], cur_final)
    ph_err = photon_number_error(initial_pulse.fields[:, 0], cur_final, omegas_grid, f0_thz)

    print(
        f"{name:<16} | {elapsed:<8.3f} | {f_err:<9.3e} | {s_err:<9.3e} | "
        f"{env_err:<9.3e} | {dtc_err:<9.2f} | {e_err:<10.3e} | {ph_err:.3e}"
    )

    # Spectral evolution (dB, clipped at -40 dB)
    spec = np.abs(np.fft.fftshift(np.fft.ifft(fields, axis=0), axes=0)) ** 2
    spec_wl = spec[valid, :]
    spec_db = np.clip(10 * np.log10(spec_wl / np.max(spec_wl) + 1e-12), -40, 0)

    ax_spec = axes[0, i]
    im_s = ax_spec.pcolormesh(wl_grid, z_grid, spec_db.T, shading="auto", cmap="jet")
    ax_spec.set_title(f"{name} ({elapsed:.2f} s)")
    ax_spec.set_xlim([400, 1400])
    ax_spec.set_xlabel("Wavelength (nm)")
    ax_spec.set_ylabel("Distance (m)")
    fig.colorbar(im_s, ax=ax_spec, label="dB")

    # Temporal evolution (dB, clipped at -40 dB)
    temp = np.abs(fields) ** 2
    temp_db = np.clip(10 * np.log10(temp / np.max(temp) + 1e-12), -40, 0)

    ax_temp = axes[1, i]
    im_t = ax_temp.pcolormesh(t, z_grid, temp_db.T, shading="auto", cmap="jet")
    ax_temp.set_xlim([-0.5, 5.0])
    ax_temp.set_xlabel("Delay (ps)")
    ax_temp.set_ylabel("Distance (m)")
    fig.colorbar(im_t, ax=ax_temp, label="dB")

plt.tight_layout()
plt.savefig("dudley_supercontinuum_6solvers.png", dpi=200)
plt.show()
