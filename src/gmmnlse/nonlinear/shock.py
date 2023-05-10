import numpy as np


def build_shock_prefactor(nonlin_const, sim, omegas):
    w0 = 2.0 * np.pi * sim.f0
    # Clamp shock factor >= 0 so negative optical frequencies (w0 + omegas < 0)
    # Avoid creation of unphysical anti-damping / numerical blow-up
    shock_term = np.maximum(1.0 + sim.sw * (omegas / w0), 0.0)
    return 1j * nonlin_const * shock_term


def apply_self_steepening(prefactor, fft, Up):
    # Broadcast prefactor (N,) to (N, modes) or (N, modes, Mz)
    shape = (-1,) + (1,) * (Up.ndim - 1)
    return fft.fft(
        prefactor.reshape(shape) * fft.ifft(Up, axis=0),
        axis=0,
    )
