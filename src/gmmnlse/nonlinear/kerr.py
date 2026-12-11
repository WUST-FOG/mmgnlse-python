import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


def compute_kerr(
    A_t,
    sim,
    mode_info,
):
    """
    Select backend.
    """

    backend = getattr(sim,
        "backend",
        "reference"
    )

    mpa_alghoritm = getattr(sim,
        "solver",
        "ssfm"
    )

    SK = sim.SK_factor
    fr = sim.fr

    if mpa_alghoritm == "mpa_vectorized":

        Up = kerr_sparse_mpa_vectorized(
            A_t,
            sim,
            mode_info,
        )

    elif backend == "numba" and NUMBA_AVAILABLE:

        ur, ui = kerr_sparse_numba(
            A_t.real,
            A_t.imag,
            mode_info.SR,
            mode_info.nonzero_midx1234s,
            SK,
            fr,
        )

        return ur + 1j * ui
    else:

        # Reference sparse implementation - numpy
        Up = kerr_sparse(
            A_t,
            sim,
            mode_info,
        )

    return Up


# not much gain in comparison to numpy
@njit(cache=True)
def kerr_sparse_numba(
    A_real,
    A_imag,
    SR_values,
    indices,
    SK,
    fr,
):
    """
    Sparse Kerr accumulation.

    A shape:
        (N, num_modes)

    indices shape:
        (4, n_terms)

    SR_values shape:
        (n_terms,)
    """

    N = A_real.shape[0]
    num_modes = A_real.shape[1]

    Up_real = np.zeros((N, num_modes))
    Up_imag = np.zeros((N, num_modes))

    scale = SK * (1.0 - fr)

    n_terms = SR_values.shape[0]

    for nz_idx in range(n_terms):

        m1 = indices[0, nz_idx]
        m2 = indices[1, nz_idx]
        m3 = indices[2, nz_idx]
        m4 = indices[3, nz_idx]

        coeff = scale * SR_values[nz_idx]

        for t in range(N):

            a2 = complex(
                A_real[t, m2],
                A_imag[t, m2],
            )

            a3 = complex(
                A_real[t, m3],
                A_imag[t, m3],
            )

            a4 = complex(
                A_real[t, m4],
                -A_imag[t, m4],  # conjugate
            )

            tmp = coeff * a2 * a3 * a4

            Up_real[t, m1] += tmp.real
            Up_imag[t, m1] += tmp.imag

    return Up_real, Up_imag


def kerr_sparse(
    A_t,
    sim,
    mode_info,
):
    """
    Sparse Kerr accumulation.

    Up_i(t) =
        Σ S_ijkl A_j A_k conj(A_l)
    """

    Up = np.zeros_like(A_t)

    SR_values = mode_info.SR
    indices = mode_info.nonzero_midx1234s

    scale = (
        sim.SK_factor
        * (1.0 - sim.fr)
    )

    for nz_idx in range(len(SR_values)):

        m1, m2, m3, m4 = indices[:, nz_idx]

        Up[:, m1] += (
            scale
            * SR_values[nz_idx]
            * A_t[:, m2]
            * A_t[:, m3]
            * np.conj(A_t[:, m4])
        )

    return Up


def kerr_sparse_mpa_vectorized(
    A_t,
    sim,
    mode_info,
):
    """
    A_t:
        (N, modes, Mz)

    returns:
        (N, modes, Mz)
    """

    # N, num_modes, Mz = A_t.shape

    Up = np.zeros_like(A_t)

    SR_values = mode_info.SR

    indices = mode_info.nonzero_midx1234s

    scale = (
        sim.SK_factor
        * (1.0 - sim.fr)
    )

    for nz_idx in range(
        len(SR_values)
    ):

        m1,m2,m3,m4 = (
            indices[:, nz_idx]
        )

        Up[:, m1, :] += (
            scale
            * SR_values[nz_idx]
            * A_t[:, m2, :]
            * A_t[:, m3, :]
            * np.conj(
                A_t[:, m4, :]
            )
        )

    return Up

