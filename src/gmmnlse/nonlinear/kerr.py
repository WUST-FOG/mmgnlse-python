import importlib.util

import numpy as np

if importlib.util.find_spec("numba") is not None:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
else:
    NUMBA_AVAILABLE = False


def compute_kerr(
    A_t,
    sim,
    mode_info,
):
    """Select Kerr kernel backend based on array dimensionality and `sim.backend`."""
    backend = getattr(sim, "backend", "numpy")

    # 3D batched MPA array: shape (N, num_modes, Mz)
    if A_t.ndim == 3:
        if backend == "numba" and NUMBA_AVAILABLE:
            _, _, Mz = A_t.shape
            Up = np.empty_like(A_t)
            for q in range(Mz):
                Up[:, :, q] = kerr_sparse_numba(
                    A_t[:, :, q],
                    mode_info.SR,
                    mode_info.nonzero_midx1234s,
                    sim.SK_factor,
                    sim.fr,
                )
            return Up

        return kerr_sparse_mpa_vectorized(
            A_t,
            sim,
            mode_info,
        )

    # 2D single-slice array: shape (N, num_modes)
    if backend == "numba" and NUMBA_AVAILABLE:
        return kerr_sparse_numba(
            A_t,
            mode_info.SR,
            mode_info.nonzero_midx1234s,
            sim.SK_factor,
            sim.fr,
        )

    # Default - numpy
    return kerr_sparse(
        A_t,
        sim,
        mode_info,
    )


@njit(parallel=True, fastmath=True, cache=True)
def kerr_sparse_numba(
    A_t,
    SR_values,
    indices,
    SK,
    fr,
):
    """
    Parallel SIMD-friendly sparse Kerr kernel operating directly on complex128 arrays.
    """
    N, num_modes = A_t.shape
    Up = np.zeros((N, num_modes), dtype=np.complex128)

    scale = SK * (1.0 - fr)
    n_terms = SR_values.shape[0]
    coeffs = scale * SR_values

    # Parallelize over time samples (each thread owns disjoint rows `t` -> zero race conditions)
    for t in prange(N):
        for nz_idx in range(n_terms):
            m1 = indices[0, nz_idx]
            m2 = indices[1, nz_idx]
            m3 = indices[2, nz_idx]
            m4 = indices[3, nz_idx]

            Up[t, m1] += coeffs[nz_idx] * A_t[t, m2] * A_t[t, m3] * np.conj(A_t[t, m4])

    return Up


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

