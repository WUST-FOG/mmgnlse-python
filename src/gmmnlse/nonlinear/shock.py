import numpy as np


def build_shock_prefactor(nonlin_const, sim, omegas, beta_full=None):
    w0 = 2.0 * np.pi * sim.f0
    model = getattr(sim, "nonlinear_model", "gnlse").lower()
    is_torch = getattr(sim, "backend", "numpy") == "torch"

    if is_torch:
        import torch
        omegas_t = torch.as_tensor(omegas)
        if model == "envelope_uppe" and beta_full is not None:
            w = w0 + omegas_t[:, None]
            idx0 = torch.argmin(torch.abs(omegas_t))
            beta_0 = beta_full[idx0 : idx0 + 1, :]  # (1, num_modes)

            # Prevent unphysical 1/beta blow-up when beta(w) approaches zero near DC
            beta_floor = 0.1 * torch.abs(beta_0)
            beta_safe = torch.maximum(beta_full, beta_floor)

            # Smoothly roll off unphysical negative optical frequencies (w <= 0.1 * w0)
            valid = w > 0.1 * w0
            w_safe = torch.clamp(w, min=0.1 * w0)

            factor = ((w_safe / w0) ** 2) * (beta_0 / beta_safe)
            factor = torch.where(valid, factor, torch.zeros_like(factor))
        else:
            factor = torch.clamp(1.0 + sim.sw * (omegas_t / w0), min=0.0)[:, None]
        return 1j * nonlin_const * factor

    if model == "envelope_uppe" and beta_full is not None:
        w = w0 + omegas[:, None]
        idx0 = int(np.argmin(np.abs(omegas)))
        beta_0 = beta_full[idx0 : idx0 + 1, :]

        beta_floor = 0.1 * np.abs(beta_0)
        beta_safe = np.maximum(beta_full, beta_floor)

        valid = w > 0.1 * w0
        w_safe = np.maximum(w, 0.1 * w0)

        factor = np.where(valid, ((w_safe / w0) ** 2) * (beta_0 / beta_safe), 0.0)
    else:
        factor = np.maximum(1.0 + sim.sw * (omegas / w0), 0.0)[:, None]

    return 1j * nonlin_const * factor


def apply_self_steepening(prefactor, fft, Up):
    pf = prefactor if Up.ndim == 2 else prefactor[:, :, None]
    return fft.fft(pf * fft.ifft(Up, axis=0), axis=0)
