import importlib.util

import numpy as np
from numpy.typing import ArrayLike, NDArray

if importlib.util.find_spec("numba") is not None:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
else:
    NUMBA_AVAILABLE = False

if importlib.util.find_spec("torch") is not None:
    import torch
    TORCH_AVAILABLE = True
else:
    TORCH_AVAILABLE = False


def _raman_build_vpl_torch(A_t, SR_values, indices, num_modes):
    """Vectorized PyTorch sparse assembly of Vpl[t, m1, m2]."""
    N = A_t.shape[0]
    m1, m2, m3, m4 = indices[0], indices[1], indices[2], indices[3]
    flat_idx = m1 * num_modes + m2

    terms = SR_values[None, :] * A_t[:, m3] * torch.conj(A_t[:, m4])
    Vpl_flat = torch.zeros((N, num_modes * num_modes), dtype=A_t.dtype, device=A_t.device)
    Vpl_flat.index_add_(1, flat_idx, terms)
    return Vpl_flat.view(N, num_modes, num_modes)


@njit(parallel=True, fastmath=True, cache=True)
def _raman_build_vpl_numba(A_t, SR_values,
                           indices, num_modes):
    """
    Parallel sparse assembly of Vpl[t, m1, m2] = sum S_ijkl * A_k(t) * conj(A_l(t)).
    Eliminates Python loops over `nz_idx` and temporary array allocations.
    """
    N = A_t.shape[0]
    n_terms = SR_values.shape[0]
    Vpl = np.zeros((N, num_modes, num_modes), dtype=np.complex128)

    for t in prange(N):
        for nz_idx in range(n_terms):
            m1 = indices[0, nz_idx]
            m2 = indices[1, nz_idx]
            m3 = indices[2, nz_idx]
            m4 = indices[3, nz_idx]

            Vpl[t, m1, m2] += SR_values[nz_idx] * A_t[t, m3] * np.conj(A_t[t, m4])

    return Vpl


@njit(parallel=True, fastmath=True, cache=True)
def _raman_contract_numba(Up, Vpl, A_t):
    """
    Parallel contraction Up[t, i] += sum_j Vpl[t, i, j] * A_t[t, j].
    """
    N, num_modes = A_t.shape
    for t in prange(N):
        for i in range(num_modes):
            acc = 0.0 + 0.0j
            for j in range(num_modes):
                acc += Vpl[t, i, j] * A_t[t, j]
            Up[t, i] += acc


def compute_raman_sparse(fr, dt, fft, hrw,
                         Vpl, SR_values, indices, A_t, backend="numpy"):
    """Compute sparse multimode Raman response tensor Vpl in the time domain."""
    if backend == "torch" and TORCH_AVAILABLE:
        Vpl = _raman_build_vpl_torch(A_t, SR_values, indices, A_t.shape[1])
    elif backend == "numba" and NUMBA_AVAILABLE:
        Vpl = _raman_build_vpl_numba(A_t, SR_values, indices, A_t.shape[1])
    else:
        for nz_idx in range(len(SR_values)):
            m1, m2, m3, m4 = indices[:, nz_idx]
            Vpl[:, m1, m2] += (
                SR_values[nz_idx]
                * A_t[:, m3]
                * np.conj(A_t[:, m4])
            )

    Vpl = (
        fr
        * dt
        * fft.fft(
            hrw[:, None, None] * fft.ifft(Vpl, axis=0),
            axis=0,
        )
    )
    return Vpl


@njit(parallel=True, fastmath=True, cache=True)
def _raman_build_vpl_mpa_numba(A_t, SR_values, indices, num_modes):
    """
    Parallel 3D sparse assembly of Vpl[t, m1, m2, q] = sum S_ijkl * A_k(t, q) * conj(A_l(t, q)).
    """
    N, _, Mz = A_t.shape
    n_terms = SR_values.shape[0]
    Vpl = np.zeros((N, num_modes, num_modes, Mz), dtype=np.complex128)

    for t in prange(N):
        for nz_idx in range(n_terms):
            m1 = indices[0, nz_idx]
            m2 = indices[1, nz_idx]
            m3 = indices[2, nz_idx]
            m4 = indices[3, nz_idx]
            coeff = SR_values[nz_idx]

            for q in range(Mz):
                Vpl[t, m1, m2, q] += coeff * A_t[t, m3, q] * np.conj(A_t[t, m4, q])

    return Vpl

@njit(parallel=True, fastmath=True, cache=True)
def _raman_contract_mpa_numba(Up, Vpl, A_t):
    """
    Parallel 3D contraction Up[t, i, q] += sum_j Vpl[t, i, j, q] * A_t[t, j, q].
    """
    N, num_modes, Mz = A_t.shape
    for t in prange(N):
        for q in range(Mz):
            for i in range(num_modes):
                acc = 0.0 + 0.0j
                for j in range(num_modes):
                    acc += Vpl[t, i, j, q] * A_t[t, j, q]
                Up[t, i, q] += acc


def _raman_build_vpl_mpa_torch(A_t, SR_values,
                               indices, num_modes):
    """Vectorized PyTorch 3D sparse assembly of Vpl[t, m1, m2, q]."""
    N, _, Mz = A_t.shape
    m1, m2, m3, m4 = indices[0], indices[1], indices[2], indices[3]
    flat_idx = m1 * num_modes + m2

    # terms shape: (N, n_terms, Mz)
    terms = SR_values[None, :, None] * A_t[:, m3, :] * torch.conj(A_t[:, m4, :])
    Vpl_flat = torch.zeros(
        (N, num_modes * num_modes, Mz),
        dtype=A_t.dtype,
        device=A_t.device,
    )
    Vpl_flat.index_add_(1, flat_idx, terms)
    return Vpl_flat.view(N, num_modes, num_modes, Mz)


def _raman_build_vpl_mpa_torch_vectorized(A_t, SR_full):
    """cuBLAS-accelerated 3D assembly of Vpl[t, i, j, q]."""
    SR_c = SR_full.to(dtype=A_t.dtype)
    return torch.einsum("ijkl,tkq,tlq->tijq", SR_c, A_t, torch.conj(A_t))


def compute_raman_sparse_mpa(fr, dt, fft, hrw,
                             Vpl, A_t, SR_values, indices=None, backend="numpy"):
    """Compute batched 3D sparse multimode Raman response tensor Vpl for MPA."""
    if backend == "torch" and TORCH_AVAILABLE:
        if indices is None:
            Vpl = _raman_build_vpl_mpa_torch_vectorized(A_t, SR_values)
        else:
            Vpl = _raman_build_vpl_mpa_torch(A_t, SR_values, indices, A_t.shape[1])
    elif backend == "numba" and NUMBA_AVAILABLE:
        Vpl = _raman_build_vpl_mpa_numba(A_t, SR_values, indices, A_t.shape[1])
    else:
        for nz_idx in range(len(SR_values)):
            m1, m2, m3, m4 = indices[:, nz_idx]
            Vpl[:, m1, m2, :] += (
                SR_values[nz_idx]
                * A_t[:, m3, :]
                * np.conj(A_t[:, m4, :])
            )

    Vpl = (
        fr
        * dt
        * fft.fft(
            hrw[:, None, None, None] * fft.ifft(Vpl, axis=0),
            axis=0,
        )
    )
    return Vpl


def raman_blowwood(T: ArrayLike) -> tuple[float, NDArray[np.float64]]:
    """
    Single-Lorentzian silica Raman response function based on the Blow-Wood model.

    Parameters
    ----------
    T : ArrayLike
        Time grid in picoseconds [ps].

    Returns
    -------
    fr : float
        Fractional Raman contribution (0.18).
    RT : NDArray[np.float64]
        Normalized Raman impulse response h_R(T) in [1/ps].

    References
    ----------
    K. J. Blow and D. Wood, "Theoretical description of transient stimulated Raman
    scattering in optical fibers," IEEE J. Quantum Electron. 25(12), 2665-2673 (1989).
    """
    t_arr = np.asarray(T, dtype=np.float64)
    fr = 0.18
    tau1 = 0.0122  # ps
    tau2 = 0.032   # ps

    ha = (
        ((tau1**2 + tau2**2) / (tau1 * tau2**2))
        * np.exp(-t_arr / tau2)
        * np.sin(t_arr / tau1)
    )
    RT = np.where(t_arr < 0.0, 0.0, ha)

    return fr, RT


def raman_holltrell(T: ArrayLike) -> tuple[float, NDArray[np.float64]]:
    """
    Multi-vibrational-mode silica Raman response function based on the
    Hollenbeck-Cantrell intermediate-broadening model (13 Gaussian-Lorentzian modes).

    Parameters
    ----------
    T : ArrayLike
        Uniformly spaced time grid in picoseconds [ps].

    Returns
    -------
    fr : float
        Fractional Raman contribution (0.20).
    RT : NDArray[np.float64]
        Area-normalized Raman impulse response h_R(T) in [1/ps].

    References
    ----------
    D. Hollenbeck and C. D. Cantrell, "Multiple-vibrational-mode model for fiber-optic
    Raman gain spectrum and response function," J. Opt. Soc. Am. B 19(12), 2886-2892 (2002).
    """
    t_arr = np.asarray(T, dtype=np.float64)
    fr = 0.2
    c_nm_ps = 299792458.0 * 1e-3  # Speed of light in [nm/ps]

    # Vibrational mode parameters: center frequency [1/cm], peak intensity,
    # Gaussian FWHM [1/cm], and Lorentzian FWHM [1/cm]
    component_pos = np.array([
        56.25, 100.0, 231.25, 362.5, 463.0, 497.0,
        611.5, 691.67, 793.67, 835.5, 930.0, 1080.0, 1215.0,
    ], dtype=np.float64)

    amplitudes = np.array([
        1.0, 11.40, 36.67, 67.67, 74.0, 4.5,
        6.8, 4.6, 4.2, 4.5, 2.7, 3.1, 3.0,
    ], dtype=np.float64)

    gauss_fwhm = np.array([
        52.10, 110.42, 175.00, 162.50, 135.33,
        24.5, 41.5, 155.00, 59.5, 64.3, 150.0, 91.0, 160.0,
    ], dtype=np.float64)

    lorentz_fwhm = np.array([
        17.37, 38.81, 58.33, 54.17, 45.11, 8.17,
        13.83, 51.67, 19.83, 21.43, 50.00, 30.33, 53.33,
    ], dtype=np.float64)

    # Convert spectroscopic wavenumbers [1/cm] to angular frequencies [rad/ps]
    w = 1e-7 * 2.0 * np.pi * c_nm_ps * component_pos
    L = 1e-7 * np.pi * c_nm_ps * gauss_fwhm
    gamma = 1e-7 * np.pi * c_nm_ps * lorentz_fwhm

    # Intermediate-broadening impulse response summed across all 13 modes
    t_exp = t_arr[..., None]
    modes = (
        amplitudes
        * np.exp(-gamma * t_exp)
        * np.exp(-(L**2) * (t_exp**2) / 4.0)
        * np.sin(w * t_exp)
    )
    RT = np.sum(modes, axis=-1)
    RT = np.where(t_arr < 0.0, 0.0, RT)

    # Normalize impulse response so integral(RT * dt) == 1
    dt = float(t_arr[1] - t_arr[0])
    integral = np.sum(RT) * dt
    if integral > 0.0:
        RT = RT / integral

    return fr, RT


def raman_linagrawal(T: ArrayLike) -> tuple[float, NDArray[np.float64]]:
    """
    Silica Raman response function including both anisotropic and isotropic
    (boson-peak) vibrational contributions based on the Lin-Agrawal model.

    Parameters
    ----------
    T : ArrayLike
        Time grid in picoseconds [ps].

    Returns
    -------
    fr : float
        Fractional Raman contribution (0.245).
    RT : NDArray[np.float64]
        Normalized Raman impulse response h_R(T) in [1/ps].

    References
    ----------
    Q. Lin and G. P. Agrawal, "Raman response function for silica fibers,"
    Opt. Lett. 31(21), 3086-3088 (2006).
    """
    t_arr = np.asarray(T, dtype=np.float64)
    fr = 0.245
    tau1 = 0.0122  # ps
    tau2 = 0.032   # ps
    taub = 0.096   # ps
    fb = 0.21
    fc = 0.04
    fa = 1.0 - fb - fc

    # Anisotropic (ha) and isotropic boson-peak (hb) responses
    ha = (
        ((tau1**2 + tau2**2) / (tau1 * tau2**2))
        * np.exp(-t_arr / tau2)
        * np.sin(t_arr / tau1)
    )
    hb = ((2.0 * taub - t_arr) / (taub**2)) * np.exp(-t_arr / taub)

    RT = (fa + fc) * ha + fb * hb
    RT = np.where(t_arr < 0.0, 0.0, RT)

    return fr, RT


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    t_width = 1.0  # ps
    n = 2**12
    t = np.linspace(-0.1, t_width, n)

    _, rb = raman_blowwood(t)
    _, rh = raman_holltrell(t)
    _, rl = raman_linagrawal(t)

    plt.figure(figsize=(8, 4))
    plt.plot(t, rb, label="Blow-Wood (fr=0.18)")
    plt.plot(t, rh, label="Hollenbeck-Cantrell (fr=0.20)")
    plt.plot(t, rl, label="Lin-Agrawal (fr=0.245)")
    plt.xlim([-0.05, 0.5])
    plt.xlabel("Time (ps)")
    plt.ylabel("Raman Response h_R(t) (1/ps)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def raman_polarisation(pulse, N, fr_override=None):
    """
    Vectorial Raman response for fused silica (Lin & Agrawal 2006 / cgnlse-python).
    Returns (fr, ha_w, hb_w) in the frequency domain.
    """
    dt = pulse.dt  # ps
    t = np.arange(N, dtype=np.float64) * dt

    # Constants from Lin & Agrawal (Opt. Lett. 31, 3086, 2006)
    fr = 0.245 if fr_override is None else fr_override
    tau1 = 0.0122   # 12.2 fs in ps
    tau2 = 0.0320   # 32.0 fs in ps
    taub = 0.0960   # 96.0 fs in ps

    fa = 0.75
    fb = 0.21
    fc = 0.04

    h1 = ((tau1**2 + tau2**2) / (tau1 * tau2**2)) * np.exp(-t / tau2) * np.sin(t / tau1)
    h2 = ((2.0 * taub - t) / (taub**2)) * np.exp(-t / taub)

    ha_t = fa * h1
    hb_t = fb * h2 + fc * h1

    # Normalize so integral(ha + hb) dt = 1
    norm = np.sum(ha_t + hb_t) * dt
    ha_t /= norm
    hb_t /= norm

    ha_w = np.fft.ifft(ha_t) * N
    hb_w = np.fft.ifft(hb_t) * N
    return fr, ha_w, hb_w
