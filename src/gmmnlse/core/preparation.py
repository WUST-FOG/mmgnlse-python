import numpy as np

from gmmnlse.core.config import (
    ModeInfo,
    MPAOperators,
)
from gmmnlse.core.constants import c
from gmmnlse.fiber.dispersion import (
    calculate_beta,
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

    return ModeInfo(
        nonzero_midx1234s=np.vstack(nz),
        SR=fiber.SR[nz],
        SR_full=fiber.SR,
    )


def build_frequency_grid(
    pulse,
    N,
):

    return (
        2
        * np.pi
        * np.fft.ifftshift(
            np.linspace(
                -N / 2,
                N / 2 - 1,
                N,
            )
        )
        / (N * pulse.dt)
    )


def build_nonlinearity(
    fiber,
    config,
):

    w0 = 2 * np.pi * config.f0

    return (
        fiber.n2
        * w0
        / c
    )


def build_dispersion(
    fiber,
    config,
    N,
    num_modes,
    omegas,
):

    w0 = 2 * np.pi * config.f0

    beta = calculate_beta(
        N,
        num_modes,
        w0,
        fiber.neff,
        fiber.lambdas,
        omegas,
    )

    idx0 = np.argmin(
        np.abs(omegas)
    )

    dw = (
        omegas[idx0 + 1]
        - omegas[idx0]
    )

    if num_modes == 1:

        beta1 = (beta[idx0 + 1, 0] - beta[idx0, 0]) / dw
        beta0 = beta[idx0, 0]

    else:

        beta1 = (
            beta[idx0 + 1, 1]
            - beta[idx0, 1]
        ) / dw

        beta0 = beta[idx0, 1]

    ## TODO - loss -> currently switched off
    if fiber.alpha.any():
        f = extrapolate_loss(fiber.lambdas, fiber.alpha)
        alphaw = f(omegas + w0)
        # findnan = isnan(alphaw)
        # alphaw(findnan) = max(fiber['alpha'][0])
    # else:
    #    alphaw = 0
    alphaw = 0

    D_op = np.zeros(
        (N, num_modes),
        dtype=np.complex128,
    )

    for mode in range(num_modes):

        D_op[:, mode] = - alphaw / 2 + 1j * (
            beta[:, mode]
            - beta0
            - beta1 * omegas
        )

    return D_op


def build_mpa_operators(
    D_op,
    config,
    N,
    num_modes,
):

    D_pos = np.zeros(
        (
            N,
            num_modes,
            config.M + 1,
        ),
        dtype=np.complex128,
    )

    D_neg = np.zeros_like(
        D_pos
    )

    for zidx in range(
        config.M + 1
    ):

        Dz = (
            D_op
            * config.deltaZ
            * zidx
        )

        D_pos[:, :, zidx] = (
            np.exp(Dz)
        )

        D_neg[:, :, zidx] = (
            np.exp(-Dz)
        )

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

