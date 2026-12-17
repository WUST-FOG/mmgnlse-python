import numpy as np

from gmmnlse.nonlinear.kerr import compute_kerr
from gmmnlse.nonlinear.raman import (
    NUMBA_AVAILABLE,
    TORCH_AVAILABLE,
    _raman_contract_mpa_numba,
    _raman_contract_numba,
    compute_raman_sparse,
    compute_raman_sparse_mpa,
)
from gmmnlse.nonlinear.shock import apply_self_steepening

if TORCH_AVAILABLE:
    import torch


def _eval_raman_term(Up, A_t, fr, dt, fft, hrw, sr_sparse, sr_full, indices, backend):
    """Evaluate one Raman tensor contraction (isotropic h_a or anisotropic h_b) on any backend."""
    N, num_modes = A_t.shape
    if backend == "torch" and TORCH_AVAILABLE:
        Vpl = compute_raman_sparse(fr, dt, fft, hrw, None, sr_sparse, indices, A_t, backend="torch")
        return Up + torch.einsum("tij,tj->ti", Vpl, A_t)

    if backend == "numba" and NUMBA_AVAILABLE:
        Vpl = compute_raman_sparse(fr, dt, fft, hrw, None, sr_sparse, indices, A_t, backend="numba")
        _raman_contract_numba(Up, Vpl, A_t)
        return Up

    Vpl = np.zeros((N, num_modes, num_modes), dtype=np.complex128)
    Vpl = compute_raman_sparse(fr, dt, fft, hrw, Vpl, sr_sparse, indices, A_t, backend="numpy")
    Up += (Vpl @ A_t[:, :, None])[:, :, 0]
    return Up



def _build_nonlinear_polarization(A_t, dt, sim, mode_info, hrw, fft):
    """Compute time-domain nonlinear polarization P_NL(t) = Kerr + isotropic & anisotropic Raman."""
    fr = sim.fr
    backend = getattr(sim, "backend", "numpy")

    Up = compute_kerr(A_t, sim, mode_info)

    if fr > 0:
        # 1. Isotropic Raman (h_a)
        sr_a_sp = mode_info.SR_raman_a if mode_info.SR_raman_a is not None else mode_info.SR
        sr_a_fl = mode_info.SR_raman_a_full if mode_info.SR_raman_a_full is not None else mode_info.SR_full
        idx_a = mode_info.nonzero_midx1234s_a if mode_info.nonzero_midx1234s_a is not None else mode_info.nonzero_midx1234s
        Up = _eval_raman_term(Up, A_t, fr, dt, fft, hrw, sr_a_sp, sr_a_fl, idx_a, backend)

        # 2. Anisotropic / Orthogonal Raman (h_b) when raman_model == "polarisation"
        if mode_info.hrw_b is not None and mode_info.SR_raman_b is not None:
            Up = _eval_raman_term(
                Up, A_t, fr, dt, fft, mode_info.hrw_b,
                mode_info.SR_raman_b, mode_info.SR_raman_b_full, mode_info.nonzero_midx1234s_b,
                backend,
            )

    return Up


def get_dA_dz(
    A_t,
    dt,
    sim,
    mode_info,
    hrw,
    prefactor,
    fft=None,
):
    """
    Nonlinear RHS in the time domain (for SSFM solvers).
    """
    if fft is None:
        fft = np.fft
    Up = _build_nonlinear_polarization(A_t, dt, sim, mode_info, hrw, fft)
    return apply_self_steepening(prefactor, fft, Up)


def get_dA_dz_freq(A_t, dt, sim, mode_info, hrw,
                   prefactor, fft=None):
    """
    Evaluate nonlinear RHS directly in the FREQUENCY domain:
    dA_NL(w)/dz = prefactor(w) * IFFT(P_NL(t)),
    avoiding the redundant FFT -> IFFT round-trip in RK4IP and MPA.
    """
    Up = _build_nonlinear_polarization(A_t, dt, sim, mode_info, hrw, fft)
    return prefactor * fft.ifft(Up, axis=0)


def _eval_raman_term_mpa(Up, A_t, fr, dt, fft, hrw,
                         sr_sparse, sr_full, indices, backend, vectorized=False):
    """
    Evaluate one 3D batched Raman tensor contraction (isotropic h_a or anisotropic h_b)
    for MPA solvers across PyTorch, Numba, and NumPy backends.
    """
    N, num_modes, Mz = A_t.shape

    if backend == "torch" and TORCH_AVAILABLE:
        if vectorized:
            Vpl = compute_raman_sparse_mpa(
                fr, dt, fft, hrw, None, A_t, sr_full, indices=None, backend="torch"
            )
        else:
            Vpl = compute_raman_sparse_mpa(fr, dt, fft, hrw, None, A_t, sr_sparse,
                                           indices=indices, backend="torch")
        return Up + torch.einsum("tijq,tjq->tiq", Vpl, A_t)

    if backend == "numba" and NUMBA_AVAILABLE:
        Vpl = compute_raman_sparse_mpa(
            fr, dt, fft, hrw, None, A_t, sr_sparse, indices, backend="numba"
        )
        _raman_contract_mpa_numba(Up, Vpl, A_t)
        return Up

    Vpl = np.zeros((N, num_modes, num_modes, Mz), dtype=np.complex128)
    Vpl = compute_raman_sparse_mpa(
        fr, dt, fft, hrw, Vpl, A_t, sr_sparse, indices, backend="numpy"
    )
    Up += np.matmul(
        Vpl.transpose(0, 3, 1, 2),
        A_t.transpose(0, 2, 1)[..., None],
    )[..., 0].transpose(0, 2, 1)
    return Up


def _build_nonlinear_polarization_mpa(A_t, dt, sim, mode_info, hrw, fft):
    """Compute batched 3D nonlinear polarization P_NL(t, q) = Kerr + isotropic & anisotropic Raman."""
    fr = sim.fr
    backend = getattr(sim, "backend", "numpy")
    vectorized = getattr(sim, "solver", "ssfm").endswith("vectorized")

    Up = compute_kerr(A_t, sim, mode_info)

    if fr > 0:
        # 1. Isotropic Raman (h_a)
        sr_a_sp = mode_info.SR_raman_a if mode_info.SR_raman_a is not None else mode_info.SR
        sr_a_fl = mode_info.SR_raman_a_full if mode_info.SR_raman_a_full is not None else mode_info.SR_full
        idx_a = mode_info.nonzero_midx1234s_a if mode_info.nonzero_midx1234s_a is not None else mode_info.nonzero_midx1234s
        Up = _eval_raman_term_mpa(Up, A_t, fr, dt, fft, hrw, sr_a_sp, sr_a_fl, idx_a, backend, vectorized)

        # 2. Anisotropic / Orthogonal Raman (h_b) when raman_model == "polarisation"
        if mode_info.hrw_b is not None and mode_info.SR_raman_b is not None:
            Up = _eval_raman_term_mpa(
                Up,
                A_t,
                fr,
                dt,
                fft,
                mode_info.hrw_b,
                mode_info.SR_raman_b,
                mode_info.SR_raman_b_full,
                mode_info.nonzero_midx1234s_b,
                backend,
                vectorized
            )

    return Up


def get_dA_dz_mpa(A_t, dt, sim, mode_info, hrw, prefactor, fft=None):
    """Batched 3D nonlinear RHS in time domain for MPA."""
    if fft is None:
        fft = np.fft
    Up = _build_nonlinear_polarization_mpa(A_t, dt, sim, mode_info, hrw, fft)
    return apply_self_steepening(prefactor, fft, Up)


def get_dA_dz_mpa_freq(A_t, dt, sim, mode_info, hrw, prefactor, fft=None):
    """Batched 3D nonlinear RHS directly in frequency domain for MPA."""
    if fft is None:
        fft = np.fft
    Up = _build_nonlinear_polarization_mpa(A_t, dt, sim, mode_info, hrw, fft)
    pf = prefactor[:, None] if prefactor.ndim == 1 else prefactor
    return pf[:, :, None] * fft.ifft(Up, axis=0)
