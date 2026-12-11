import math

import numpy as np
import scipy.interpolate

from gmmnlse.core.constants import c


def calculate_beta(N, num_modes, w0, neff, lambdas, omegas):
    w = 2.0 * np.pi * (c / np.asarray(lambdas, dtype=np.float64))
    beta_calculation = np.zeros((N, num_modes), dtype=np.float64)
    w_target = np.maximum(omegas + w0, 1e-6)

    for mode_ii in range(num_modes):
        c_end = np.where(neff[:, mode_ii] > 0)[0][-1] + 1
        w_valid = w[:c_end]
        n_valid = neff[:c_end, mode_ii]

        # Sort by ascending angular frequency so boundary clamping is order-independent
        order = np.argsort(w_valid)
        w_sorted = w_valid[order]
        n_sorted = n_valid[order]

        f_neff = scipy.interpolate.interp1d(
            w_sorted,
            n_sorted,
            kind="linear",
            bounds_error=False,
            fill_value=(float(n_sorted[0]), float(n_sorted[-1])),
        )
        beta_calculation[:, mode_ii] = f_neff(w_target) * w_target / c

    return beta_calculation


def calculate_beta_from_taylor(N, num_modes, w0, betas, omegas, taper_width=1200.0):
    """
    Evaluate exact Taylor expansion beta(w0 + omegas) around w0 from [beta_2, beta_3, ...],
    with a super-Gaussian frequency taper on higher-order terms (n >= 3) to prevent
    polynomial blow-up at extreme FFT grid edges.
    """
    betas_arr = np.asarray(betas, dtype=np.float64)
    if betas_arr.ndim == 1:
        betas_2d = np.tile(betas_arr[None, :], (num_modes, 1))
    else:
        betas_2d = betas_arr if betas_arr.shape[0] == num_modes else betas_arr.T

    taper = np.exp(-0.5 * (omegas / taper_width) ** 4)
    beta_rel = np.zeros((N, num_modes), dtype=np.float64)

    for mode in range(num_modes):
        for order_idx, beta_val in enumerate(betas_2d[mode]):
            n = order_idx + 2  # starts at beta_2 [ps^2/m]
            weight = 1.0 if n == 2 else taper
            beta_rel[:, mode] += weight * (beta_val / math.factorial(n)) * (omegas**n)

    return beta_rel


def extrapolate_loss(lambdas, alpha_1d):
    """Interpolate 1D power loss alpha(w) [1/m] with order-independent boundary clamping."""
    w = 2.0 * np.pi * (c / np.asarray(lambdas, dtype=np.float64))
    alpha_arr = np.asarray(alpha_1d, dtype=np.float64)

    order = np.argsort(w)
    w_sorted = w[order]
    alpha_sorted = alpha_arr[order]

    return scipy.interpolate.interp1d(
        w_sorted,
        alpha_sorted,
        kind="linear",
        bounds_error=False,
        fill_value=(float(alpha_sorted[0]), float(alpha_sorted[-1])),
    )

