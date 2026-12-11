import numpy as np
import pytest

from gmmnlse.fiber.material import alpha_multimode, sellmeier
from gmmnlse.nonlinear.raman import raman_blowwood, raman_holltrell, raman_linagrawal


def test_sellmeier_pure_silica_at_1550nm():
    # Pure fused silica refractive index at 1.55 um is ~1.4440
    n = sellmeier(1.55e-6, doping_mol_frac=0.0)
    assert np.isclose(n, 1.4440, atol=5e-4)


def test_sellmeier_increases_with_germania_doping():
    n_pure = sellmeier(1.0e-6, doping_mol_frac=0.0)
    n_doped = sellmeier(1.0e-6, doping_mol_frac=0.2)
    assert n_doped > n_pure


def test_alpha_multimode_oh_peak():
    # Attenuation at the 1.383 um OH peak should exceed surrounding transparent window
    loss_1300 = alpha_multimode(1.300, doping_mol_frac=0.0)
    loss_1383 = alpha_multimode(1.383, doping_mol_frac=0.0)
    assert loss_1383 > loss_1300


@pytest.mark.parametrize(
    "raman_fn,expected_fr",
    [
        (raman_blowwood, 0.18),
        (raman_holltrell, 0.20),
        (raman_linagrawal, 0.245),
    ],
)
def test_raman_causality_and_normalization(raman_fn, expected_fr):
    t = np.linspace(-0.5, 5.0, 20000)
    dt = t[1] - t[0]
    fr, rt = raman_fn(t)

    assert np.isclose(fr, expected_fr)
    # Causal: response must vanish for T < 0
    assert np.all(rt[t < 0] == 0.0)
    # Area under impulse response should be ~1.0
    assert np.isclose(np.sum(rt) * dt, 1.0, atol=1e-2)
