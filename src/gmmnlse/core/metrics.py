import numpy as np
from scipy.ndimage import uniform_filter1d


def relative_field_error(field_ref, field):
    return np.linalg.norm(field_ref - field) / np.linalg.norm(field_ref)


def relative_energy_error(field_ref, field):
    energy_ref = np.sum(np.abs(field_ref) ** 2)
    energy = np.sum(np.abs(field) ** 2)
    return abs(energy_ref - energy) / energy_ref


def relative_spectrum_error(field_ref, field):
    spec_ref = np.abs(np.fft.ifft(field_ref, axis=0)) ** 2
    spec = np.abs(np.fft.ifft(field, axis=0)) ** 2
    return np.linalg.norm(spec_ref - spec) / np.linalg.norm(spec_ref)


def smoothed_spectrum_error(field_ref, field, smooth_bins=15):
    """
    Compare smoothed spectral envelopes (insensitive to high-frequency interference fringes).
    """
    spec_ref = np.abs(np.fft.ifft(field_ref, axis=0)) ** 2
    spec = np.abs(np.fft.ifft(field, axis=0)) ** 2

    env_ref = uniform_filter1d(spec_ref, size=smooth_bins, axis=0, mode="wrap")
    env = uniform_filter1d(spec, size=smooth_bins, axis=0, mode="wrap")

    return np.linalg.norm(env_ref - env) / np.linalg.norm(env_ref)


def temporal_centroid_error_fs(field_ref, field, dt):
    """
    Difference in power-weighted temporal center-of-mass (in femtoseconds).
    Directly measures Raman soliton deceleration accuracy.
    """
    N = field_ref.shape[0]
    t_fs = (np.arange(N) - N / 2.0) * dt * 1e3  # fs

    I_ref = np.sum(np.abs(field_ref) ** 2, axis=-1) if field_ref.ndim > 1 else np.abs(field_ref) ** 2
    I_test = np.sum(np.abs(field) ** 2, axis=-1) if field.ndim > 1 else np.abs(field) ** 2

    tc_ref = np.sum(t_fs * I_ref) / np.sum(I_ref)
    tc_test = np.sum(t_fs * I_test) / np.sum(I_test)

    return float(abs(tc_ref - tc_test))


def photon_number_error(field_init, field_final, omegas, f0):
    """
    Check conservation of total photon number N_ph = sum(|A(w)|^2 / (w0 + w)).
    Unlike pulse energy, photon number stays conserved even with Raman scattering (fr > 0).
    """
    w0 = 2.0 * np.pi * f0
    w_abs = w0 + omegas
    valid = w_abs > 1e-6

    spec_init = np.abs(np.fft.ifft(field_init, axis=0)) ** 2
    spec_final = np.abs(np.fft.ifft(field_final, axis=0)) ** 2

    # Broadcast w_abs across modes if 2D
    w_grid = w_abs[valid, None] if spec_init.ndim > 1 else w_abs[valid]

    n_init = np.sum(spec_init[valid] / w_grid)
    n_final = np.sum(spec_final[valid] / w_grid)

    return float(abs(n_init - n_final) / n_init)