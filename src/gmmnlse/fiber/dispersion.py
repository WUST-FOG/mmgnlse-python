import numpy as np
import scipy

from gmmnlse.core.constants import c


def calculate_beta(N, num_modes, w0, neff, lambdas, omegas):
    w = 2 * np.pi * (c / lambdas)  # descending order if lambdas is ascending
    beta_calculation = np.zeros((N, num_modes))

    for mode_ii in range(num_modes):
        c_end = np.where(neff[:, mode_ii] > 0)[0][-1] + 1
        w_valid = w[:c_end]
        n_valid = neff[:c_end, mode_ii]

        # Interpolate neff(w) with constant boundary clamping instead of steep beta extrapolation
        f_neff = scipy.interpolate.interp1d(
            w_valid,
            n_valid,
            kind='linear',
            bounds_error=False,
            fill_value=(n_valid[-1], n_valid[0]),  # clamp to boundary n_eff
        )
        w_target = np.maximum(omegas + w0, 1e-6)  # prevent negative/zero frequencies
        beta_calculation[:, mode_ii] = f_neff(w_target) * w_target / c

    return beta_calculation


def extrapolate_loss(lambdas, alpha_1d):
    """Interpolate 1D power loss alpha(w) [1/m] with constant boundary clamping (no negative gain)."""
    w = 2.0 * np.pi * (c / lambdas)
    return scipy.interpolate.interp1d(
        w,
        alpha_1d,
        kind="linear",
        bounds_error=False,
        fill_value=(float(alpha_1d[-1]), float(alpha_1d[0])),
    )

