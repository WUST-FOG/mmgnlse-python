import numpy as np

try:
    import pyfftw
    import pyfftw.interfaces.numpy_fft as pyfftw_fft

    pyfftw.interfaces.cache.enable()
    pyfftw.config.NUM_THREADS = 0

    HAVE_PYFFTW = True

except ImportError:

    HAVE_PYFFTW = False


def get_fft_backend(name="numpy"):

    if name == "numpy":
        return np.fft

    if name == "pyfftw":

        if not HAVE_PYFFTW:
            raise RuntimeError(
                "pyFFTW not installed"
            )

        return pyfftw_fft

    raise ValueError(
        f"Unknown FFT backend: {name}"
    )

def _fft(sim):
    """
    Return FFT backend object.
    """

    return get_fft_backend(
        getattr(sim, "fft_backend", "numpy")
    )
