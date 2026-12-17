import numpy as np

from gmmnlse.core.config import (
    ModeInfo,
    MPAOperators,
)
from gmmnlse.core.constants import c
from gmmnlse.fiber.dispersion import (
    calculate_beta,
    calculate_beta_from_taylor,
    extrapolate_loss,
)
from gmmnlse.nonlinear.raman import raman_blowwood, raman_holltrell, raman_linagrawal

_RAMAN_MODELS = {
    "blowwood": raman_blowwood,
    "holltrell": raman_holltrell,
    "linagrawal": raman_linagrawal,
}


def build_mode_info(fiber):

    nz = np.nonzero(fiber.SR)

    info = ModeInfo(
        nonzero_midx1234s=np.vstack(nz),
        SR=fiber.SR[nz],
        SR_full=fiber.SR,
    )

    sr_a = getattr(fiber, "SR_raman_a", None)
    if sr_a is not None:
        nz_a = np.nonzero(sr_a)
        info.SR_raman_a = sr_a[nz_a]
        info.SR_raman_a_full = sr_a
        info.nonzero_midx1234s_a = np.vstack(nz_a)

    sr_b = getattr(fiber, "SR_raman_b", None)
    if sr_b is not None:
        nz_b = np.nonzero(sr_b)
        info.SR_raman_b = sr_b[nz_b]
        info.SR_raman_b_full = sr_b
        info.nonzero_midx1234s_b = np.vstack(nz_b)

    return info


def build_frequency_grid(
    pulse,
    N,
):

    return (
        2 * np.pi
        * np.fft.ifftshift(
            np.linspace(
                -N / 2, N / 2 - 1, N,
            )
        ) / (N * pulse.dt)
    )


def build_nonlinearity(
    fiber,
    config,
):

    w0 = 2 * np.pi * config.f0

    return fiber.n2 * w0 / c


def build_dispersion(
    fiber,
    config,
    N,
    num_modes,
    omegas,
):
    w0 = 2.0 * np.pi * config.f0
    betas_attr = getattr(fiber, "betas", None)

    if betas_attr is not None:
        # Exact Taylor dispersion directly on the FFT frequency grid (no interpolation loss)
        beta_rel = calculate_beta_from_taylor(N, num_modes, w0, betas_attr, omegas)
        beta1_rel = getattr(fiber, "beta1_rel", None)
        if beta1_rel is not None:
            beta_rel = beta_rel + omegas[:, None] * np.asarray(beta1_rel)[None, :num_modes]
        beta0 = 0.0
        beta1 = 0.0
        beta = beta_rel
        beta_full = None
        if config.nonlinear_model == "envelope_uppe":
            # Reconstruct full propagation constant beta_m(w) [1/m] for Envelope-UPPE
            beta1_rel = getattr(fiber, "beta1_rel", None)
            walkoff = omegas[:, None] * np.asarray(beta1_rel)[None, :num_modes] if beta1_rel is not None else 0.0
            beta_full = (fiber.n0 * (w0 + omegas[:, None]) / c) + walkoff + beta_rel
    else:
        beta = calculate_beta(
            N,
            num_modes,
            w0,
            fiber.neff,
            fiber.lambdas,
            omegas,
        )
        idx0 = np.argmin(np.abs(omegas))
        dw = omegas[idx0 + 1] - omegas[idx0]
        beta1 = (beta[idx0 + 1, 0] - beta[idx0, 0]) / dw
        beta0 = beta[idx0, 0]
        beta_full = None
        if config.nonlinear_model == "envelope_uppe":
            beta_full = beta

    # Build frequency-dependent power loss [1/m] per mode (shape: (N, num_modes))
    alphaw = np.zeros((N, num_modes), dtype=np.float64)
    alpha_arr = np.asarray(fiber.alpha, dtype=np.float64)

    if alpha_arr.size > 0 and np.any(alpha_arr != 0):
        w_target = np.maximum(omegas + w0, 1e-6)
        if alpha_arr.ndim == 1:
            f_loss = extrapolate_loss(fiber.lambdas, alpha_arr)
            alphaw[:, :] = np.maximum(f_loss(w_target), 0.0)[:, None]
        elif alpha_arr.shape[0] == 1:
            f_loss = extrapolate_loss(fiber.lambdas, alpha_arr[0])
            alphaw[:, :] = np.maximum(f_loss(w_target), 0.0)[:, None]
        else:
            alpha_by_mode = alpha_arr if alpha_arr.shape[0] == num_modes else alpha_arr.T
            for mode in range(num_modes):
                f_loss = extrapolate_loss(fiber.lambdas, alpha_by_mode[mode])
                alphaw[:, mode] = np.maximum(f_loss(w_target), 0.0)

    D_op = np.zeros((N, num_modes), dtype=np.complex128)
    for mode in range(num_modes):
        D_op[:, mode] = -0.5 * alphaw[:, mode] + 1j * (
            beta[:, mode] - beta0 - beta1 * omegas
        )

    return D_op, beta_full


def build_mpa_operators(
    D_op,
    config,
    N,
    num_modes,
):

    D_pos = np.zeros((N, num_modes, config.M + 1), dtype=np.complex128)

    D_neg = np.zeros_like(D_pos)

    for zidx in range(config.M + 1):

        Dz = D_op * config.deltaZ * zidx
        D_pos[:, :, zidx] = np.exp(Dz)

        D_neg[:, :, zidx] = np.exp(-Dz)

    return MPAOperators(
        D_pos=D_pos,
        D_neg=D_neg,
        D_op=D_op,  # Store D_op in case of step-halving, it computes exact exp(D_op * dz * q)
    )


def build_raman(
    pulse,
    N,
    raman_model="blowwood",
    fr_override=None
):
    """Build frequency-domain Raman response `hrw` for the selected silica model."""
    model_key = raman_model.lower()
    if model_key not in _RAMAN_MODELS:
        raise ValueError(
            f"Unknown raman_model '{raman_model}'. Choose from {list(_RAMAN_MODELS.keys())}."
        )

    t = pulse.dt * np.arange(N)
    fr_default, hr = _RAMAN_MODELS[model_key](t)
    hrw = np.fft.ifft(hr) * N

    fr = fr_default if fr_override is None else fr_override
    return fr, hrw

