import os
from functools import partial
from types import SimpleNamespace

import numpy as np

# ============================================================
# SciPy FFT Backend (Multi-threaded PocketFFT)
# ============================================================
try:
    import scipy.fft as sp_fft
    HAVE_SCIPY_FFT = True
except ImportError:
    HAVE_SCIPY_FFT = False

# ============================================================
# pyFFTW Backend (Multi-threaded FFTW3 with Plan Caching)
# ============================================================
try:
    import pyfftw
    import pyfftw.interfaces.numpy_fft as pyfftw_fft

    pyfftw.interfaces.cache.enable()
    pyfftw.interfaces.cache.set_keepalive_time(60.0)
    # Explicitly use all available CPU cores (0 defaults to single-threaded in some builds)
    pyfftw.config.NUM_THREADS = os.cpu_count() or 1
    pyfftw.config.PLANNER_EFFORT = "FFTW_MEASURE"

    HAVE_PYFFTW = True
except ImportError:
    HAVE_PYFFTW = False


def _build_scipy_backend(workers: int = -1) -> SimpleNamespace:
    """Wrap scipy.fft functions with default multi-threading (workers=-1)."""
    return SimpleNamespace(
        fft=partial(sp_fft.fft, workers=workers),
        ifft=partial(sp_fft.ifft, workers=workers),
        fft2=partial(sp_fft.fft2, workers=workers),
        ifft2=partial(sp_fft.ifft2, workers=workers),
        fftn=partial(sp_fft.fftn, workers=workers),
        ifftn=partial(sp_fft.ifftn, workers=workers),
        rfft=partial(sp_fft.rfft, workers=workers),
        irfft=partial(sp_fft.irfft, workers=workers),
        fftfreq=sp_fft.fftfreq,
        rfftfreq=sp_fft.rfftfreq,
        fftshift=sp_fft.fftshift,
        ifftshift=sp_fft.ifftshift,
    )


_SCIPY_BACKEND = _build_scipy_backend(workers=-1) if HAVE_SCIPY_FFT else None


def available_backends() -> list[str]:
    """Return list of installed and usable FFT backends."""
    backends = ["numpy"]
    if HAVE_SCIPY_FFT:
        backends.append("scipy")
    if HAVE_PYFFTW:
        backends.append("pyfftw")
    return backends


def get_fft_backend(name: str = "scipy", workers: int = -1):
    """
    Return an FFT backend namespace matching the `numpy.fft` API.

    Parameters
    ----------
    name : {'numpy', 'scipy', 'pyfftw'}
        Name of the FFT backend.
    workers : int, default -1
        Number of threads for 'scipy' or 'pyfftw' (-1 uses all CPU cores).
    """
    backend_name = name.lower().strip()

    if backend_name == "numpy":
        return np.fft

    if backend_name == "scipy":
        if not HAVE_SCIPY_FFT:
            raise RuntimeError("scipy.fft is not installed.")
        return _SCIPY_BACKEND if workers == -1 else _build_scipy_backend(workers=workers)

    if backend_name == "pyfftw":
        if not HAVE_PYFFTW:
            raise RuntimeError("pyFFTW is not installed.")
        num_threads = (os.cpu_count() or 1) if workers == -1 else max(1, workers)
        pyfftw.config.NUM_THREADS = num_threads
        return pyfftw_fft

    raise ValueError(
        f"Unknown FFT backend: '{name}'. Available backends: {available_backends()}"
    )


'''
def _fft(sim):
    """Return FFT backend object configured on `sim` (defaults to 'scipy' if available)."""
    default_backend = "scipy" if HAVE_SCIPY_FFT else "numpy"
    backend_name = getattr(sim, "fft_backend", default_backend)
    workers = getattr(sim, "fft_workers", -1)
    return get_fft_backend(backend_name, workers=workers)
'''

def _fft(sim):
    """Return FFT backend object configured on `sim` (defaults to 'numpy' as reference)."""
    backend_name = getattr(sim, "fft_backend", "numpy")
    workers = getattr(sim, "fft_workers", -1)
    return get_fft_backend(backend_name, workers=workers)
