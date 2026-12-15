import numpy as np


def build_shock_prefactor(nonlin_const, sim, omegas):
    w0 = 2.0 * np.pi * sim.f0
    if getattr(sim, "backend", "numpy") == "torch":
        import torch
        omegas_t = torch.as_tensor(omegas)
        shock_term = torch.clamp(1.0 + sim.sw * (omegas_t / w0), min=0.0)
    else:
        shock_term = np.maximum(1.0 + sim.sw * (omegas / w0), 0.0)
    return 1j * nonlin_const * shock_term


def apply_self_steepening(prefactor, fft, Up):
    # Broadcast prefactor (N,) to (N, modes) or (N, modes, Mz)
    shape = (-1,) + (1,) * (Up.ndim - 1)
    return fft.fft(
        prefactor.reshape(shape) * fft.ifft(Up, axis=0),
        axis=0,
    )
