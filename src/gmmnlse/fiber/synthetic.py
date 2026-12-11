import numpy as np

from gmmnlse.core.config import Fiber


def make_synthetic_fiber(
    num_modes=3,
    num_lambda=500,
    lambda0=850e-9,
    fiber_length=1e-3,
):
    """
    Simple synthetic multimode fiber for solver validation.

    Returns
    -------
    fiber : dict
    """

    lambdas = np.linspace(
        700e-9,
        1000e-9,
        num_lambda
    )

    neff = np.zeros((num_lambda, num_modes))

    # Simple dispersion model
    for mode in range(num_modes):

        n_base = 1.450 - mode * 0.002

        # weak wavelength dependence
        neff[:, mode] = (
            n_base
            - 1e-4 * ((lambdas - lambda0) / lambda0)
        )

    alpha = np.zeros((1, num_lambda))

    # Simple overlap tensor
    SR = np.zeros(
        (num_modes,
         num_modes,
         num_modes,
         num_modes)
    )

    # self-phase modulation
    for i in range(num_modes):
        SR[i, i, i, i] = 1.0

    # cross-phase modulation
    for i in range(num_modes):
        for j in range(num_modes):

            if i != j:
                SR[i, i, j, j] = 0.67
                SR[i, j, i, j] = 0.33

    fiber = Fiber(
        SR=SR,
        neff=neff,
        lambdas=lambdas,
        alpha=alpha,
        n0=1.45,
        n2=3.2e-20,
        L0=fiber_length,
    )

    return fiber

