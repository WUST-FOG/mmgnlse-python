import numpy as np

from gmmnlse.core.metrics import (
    photon_number_error,
    relative_energy_error,
    relative_field_error,
    smoothed_spectrum_error,
    temporal_centroid_error_fs,
)


def test_identical_fields_give_zero_error():
    t = np.linspace(-2.0, 2.0, 512)
    dt = t[1] - t[0]
    field = np.exp(-(t**2)) * np.exp(1j * 0.5 * t)
    omegas = 2 * np.pi * np.fft.fftfreq(len(t), d=dt)

    assert relative_field_error(field, field) == 0.0
    assert relative_energy_error(field, field) == 0.0
    assert smoothed_spectrum_error(field, field) == 0.0
    assert temporal_centroid_error_fs(field, field, dt) == 0.0
    assert photon_number_error(field, field, omegas, f0=359.0) == 0.0


def test_temporal_centroid_shift_accuracy():
    N = 2048
    time_window = 10.0  # ps
    dt = time_window / N
    t = (np.arange(N) - N / 2.0) * dt

    shift_ps = 0.025  # 25 fs shift
    f1 = np.exp(-((t / 0.1) ** 2))
    f2 = np.exp(-(((t - shift_ps) / 0.1) ** 2))

    measured_shift_fs = temporal_centroid_error_fs(f1, f2, dt)
    assert np.isclose(measured_shift_fs, 25.0, atol=1e-6)
