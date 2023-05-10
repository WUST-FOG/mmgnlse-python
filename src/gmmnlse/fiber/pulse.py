import numpy as np

from src.gmmnlse.core.config import Pulse


def build_pulse(shape, peak_power, tfwhm, time_window,
                num_modes, N, coeffs = None):
    """
    Function that builds a multimode temporal pulse
    shape: ['Sech', 'Gaussian', 'Lorentzian']
    """
    dt = time_window / N  # ps
    t = np.linspace(-time_window / 2, time_window / 2, N)  # ps

    if shape == 'Sech':
        t0 = tfwhm / (2 * np.log(1 + np.sqrt(2)))
        profile = np.sqrt(peak_power) / np.cosh(t / t0)
    elif shape == 'Gaussian':
        t0 = tfwhm / (2 * np.sqrt(np.log(2)))
        profile = np.sqrt(peak_power) * np.exp(-0.5 * (t / t0)**2)
    elif shape == 'Lorentzian':
        # Intensity I(t) = P0 / (1 + (t/t0)^2)^2 -> FWHM = 2 * t0 * sqrt(sqrt(2) - 1)
        t0 = tfwhm / (2 * np.sqrt(np.sqrt(2) - 1))
        profile = np.sqrt(peak_power) / (1.0 + (t / t0)**2)
    else:
        raise ValueError(f"Unknown pulse shape: {shape}")

    field = np.zeros((N, num_modes), dtype='complex')
    if coeffs is None:
        field[:, 0] = profile  # 100% power in mode 0
    else:
        for idx in range(num_modes):
            field[:, idx] = coeffs[idx] * profile

    return Pulse(fields=field, dt=dt)

