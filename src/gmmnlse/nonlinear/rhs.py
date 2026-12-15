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
    Nonlinear RHS.
    """
    N, num_modes = A_t.shape
    fr = sim.fr

    # Kerr
    Up = compute_kerr(
        A_t,
        sim,
        mode_info,
    )

    # Raman
    if fr > 0:

        Vpl = np.zeros(
            (N, num_modes, num_modes),
            dtype=np.complex128,
        )

        SR_values = mode_info.SR

        indices = mode_info.nonzero_midx1234s

        Vpl = compute_raman_sparse(fr, dt, fft,
                                   hrw, Vpl, SR_values,
                                   indices, A_t, sim.backend)

        # final Raman sum
        Up += (Vpl @ A_t[:, :, None])[:, :, 0]

    # self steepening
    return apply_self_steepening(prefactor, fft, Up)


def get_dA_dz_mpa(
    A_t,
    dt,
    sim,
    mode_info,
    hrw,
    prefactor,
    fft=None,
):
    N, num_modes, Mz = A_t.shape
    fr = sim.fr

    # Kerr
    Up = compute_kerr(
        A_t,
        sim,
        mode_info,
    )

    # Raman
    if fr > 0:
        Vpl = np.zeros(
            (N, num_modes, num_modes, Mz),
            dtype=np.complex128,
        )

        SR_values = mode_info.SR

        indices = mode_info.nonzero_midx1234s
        if sim.solver.endswith('vectorized'):
            Vpl = compute_raman_sparse_mpa(fr, dt, fft,
                                           hrw, Vpl, A_t,
                                           mode_info.SR_full, backend=sim.backend)
        else:
            Vpl = compute_raman_sparse_mpa(fr, dt, fft,
                                           hrw, Vpl, A_t,
                                           SR_values, indices, sim.backend)

        # final Raman sum
        Up += np.matmul(
            Vpl.transpose(0, 3, 1, 2),
            A_t.transpose(0, 2, 1)[..., None],
        )[..., 0].transpose(0, 2, 1)

    # self steepening
    return apply_self_steepening(prefactor, fft, Up)


def _build_nonlinear_polarization(A_t, dt, sim, mode_info, hrw, fft):
    """Compute time-domain nonlinear polarization P_NL(t) = Kerr + Raman."""
    N, num_modes = A_t.shape
    fr = sim.fr
    backend = getattr(sim, "backend", "numpy")

    Up = compute_kerr(A_t, sim, mode_info)

    if fr > 0:
        if backend == "torch" and TORCH_AVAILABLE:
            Vpl = compute_raman_sparse(
                fr, dt, fft, hrw, None, mode_info.SR, mode_info.nonzero_midx1234s, A_t, backend="torch"
            )
            Up = Up + torch.bmm(Vpl, A_t.unsqueeze(-1)).squeeze(-1)
        elif backend == "numba" and NUMBA_AVAILABLE:
            Vpl = compute_raman_sparse(
                fr, dt, fft, hrw, None, mode_info.SR, mode_info.nonzero_midx1234s, A_t, backend="numba"
            )
            _raman_contract_numba(Up, Vpl, A_t)
        else:
            Vpl = np.zeros((N, num_modes, num_modes), dtype=np.complex128)
            Vpl = compute_raman_sparse(
                fr, dt, fft, hrw, Vpl, mode_info.SR, mode_info.nonzero_midx1234s, A_t, backend="numpy"
            )
            Up += (Vpl @ A_t[:, :, None])[:, :, 0]

    return Up



def get_dA_dz_freq(A_t, dt, sim, mode_info, hrw,
                   prefactor, fft=None):
    """
    Evaluate nonlinear RHS directly in the FREQUENCY domain:
    dA_NL(w)/dz = prefactor(w) * IFFT(P_NL(t)),
    avoiding the redundant FFT -> IFFT round-trip in RK4IP and MPA.
    """
    Up = _build_nonlinear_polarization(A_t, dt, sim, mode_info, hrw, fft)
    return prefactor[:, None] * fft.ifft(Up, axis=0)


def get_dA_dz_mpa_freq(A_t, dt, sim, mode_info, hrw,
                       prefactor, fft=None):
    """
    Evaluate batched 3D nonlinear RHS directly in the FREQUENCY domain for MPA.
    """
    N, num_modes, Mz = A_t.shape
    fr = sim.fr
    backend = getattr(sim, "backend", "numpy")

    Up = compute_kerr(A_t, sim, mode_info)

    if fr > 0:
        if backend == "torch" and TORCH_AVAILABLE:
            if sim.solver.endswith('vectorized'):
                Vpl = compute_raman_sparse_mpa(
                    fr, dt, fft, hrw, None, A_t, mode_info.SR_full, backend="torch"
                )
            else:
                Vpl = compute_raman_sparse_mpa(
                    fr, dt, fft, hrw, None, A_t, mode_info.SR, mode_info.nonzero_midx1234s, backend="torch"
                )
            # Vpl: (N, M, M, Mz), A_t: (N, M, Mz) -> batched matmul over (N, Mz)
            Vpl_perm = Vpl.permute(0, 3, 1, 2)  # (N, Mz, M, M)
            At_perm = A_t.permute(0, 2, 1).unsqueeze(-1)  # (N, Mz, M, 1)
            Up = Up + torch.matmul(Vpl_perm, At_perm).squeeze(-1).permute(0, 2, 1)
        elif backend == "numba" and NUMBA_AVAILABLE:
            Vpl = compute_raman_sparse_mpa(
                fr, dt, fft, hrw, None, A_t, mode_info.SR, mode_info.nonzero_midx1234s, backend="numba"
            )
            _raman_contract_mpa_numba(Up, Vpl, A_t)
        else:
            Vpl = np.zeros((N, num_modes, num_modes, Mz), dtype=np.complex128)
            Vpl = compute_raman_sparse_mpa(
                fr, dt, fft, hrw, Vpl, A_t, mode_info.SR, mode_info.nonzero_midx1234s, backend="numpy"
            )
            Up += np.matmul(
                Vpl.transpose(0, 3, 1, 2),
                A_t.transpose(0, 2, 1)[..., None],
            )[..., 0].transpose(0, 2, 1)

    return prefactor[:, None, None] * fft.ifft(Up, axis=0)
