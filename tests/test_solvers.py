import numpy as np
import pytest

from gmmnlse.core.config import SimulationConfig
from gmmnlse.core.metrics import (
    photon_number_error,
    relative_energy_error,
    relative_field_error,
)
from gmmnlse.core.mmgnlse import MMGNLSE


def test_linear_dispersion_conserves_energy_exactly(short_fiber, sech_pulse, base_config):
    """When nonlinearity n2=0 and loss=0, total pulse energy must be conserved to machine precision."""
    short_fiber.n2 = 0.0
    cfg = SimulationConfig(**base_config, solver="rk4ip_adaptive", deltaZ=short_fiber.L0 / 10, tol=1e-6)
    out = MMGNLSE(fiber=short_fiber, pulse=sech_pulse, config=cfg).run()

    f_in = sech_pulse.fields[:, 0]
    f_out = out["fields"][:, 0, -1]
    assert relative_energy_error(f_in, f_out) < 1e-12


@pytest.mark.parametrize("solver_name", ["ssfm", "ssfm_adaptive", "rk4ip_fixed", "rk4ip_adaptive", "mpa", "mpa_vectorized"])
def test_all_solvers_agree_and_conserve_photons(short_fiber, sech_pulse, base_config, solver_name):
    """All 6 solvers should run cleanly, conserve photon number, and agree on short propagation."""
    ref_cfg = SimulationConfig(**base_config, solver="rk4ip_adaptive", deltaZ=short_fiber.L0 / 10, tol=1e-6)
    f_ref = MMGNLSE(fiber=short_fiber, pulse=sech_pulse, config=ref_cfg).run()["fields"][:, 0, -1]

    extra = {"M": 4, "n_tot_max": 10, "n_tot_min": 1, "tol": 1e-5} if solver_name.startswith("mpa") else {}
    if solver_name in ("ssfm_adaptive", "rk4ip_adaptive"):
        extra["tol"] = 1e-5

    if solver_name in ("ssfm_adaptive", "rk4ip_adaptive"):
        dz = short_fiber.L0 / 10
    elif solver_name.startswith("mpa"):
        dz = 5e-6  # M * dz = 4 * 5e-6 = 2e-5 -> exact 100 outer steps & save_freq = 10
    else:
        dz = 2e-5

    cfg = SimulationConfig(**base_config, solver=solver_name, deltaZ=dz, **extra)
    f_out = MMGNLSE(fiber=short_fiber, pulse=sech_pulse, config=cfg).run()["fields"][:, 0, -1]

    omegas = 2 * np.pi * np.fft.fftfreq(len(f_out), d=sech_pulse.dt)
    assert photon_number_error(sech_pulse.fields[:, 0], f_out, omegas, base_config["f0"]) < 1e-4
    assert relative_field_error(f_ref, f_out) < 5e-3

@pytest.mark.parametrize(
    "model_name,expected_fr",
    [
        ("blowwood", 0.18),
        ("holltrell", 0.20),
        ("linagrawal", 0.245),
    ],
)

def test_raman_model_selection_and_default_fr(short_fiber, sech_pulse, base_config, model_name, expected_fr):
    """Verify `raman_model` selects the requested response and populates default `fr`."""
    cfg_dict = {k: v for k, v in base_config.items() if k != "fr"}
    cfg = SimulationConfig(
        **cfg_dict,
        solver="rk4ip_adaptive",
        deltaZ=short_fiber.L0 / 10,
        raman_model=model_name,
        fr=None,
        tol=1e-5,
    )
    solver = MMGNLSE(fiber=short_fiber, pulse=sech_pulse, config=cfg)
    assert np.isclose(solver.config.fr, expected_fr)

    out = solver.run()
    omegas = 2 * np.pi * np.fft.fftfreq(len(sech_pulse.fields), d=sech_pulse.dt)
    assert photon_number_error(sech_pulse.fields[:, 0], out["fields"][:, 0, -1], omegas, base_config["f0"]) < 1e-4


def test_invalid_raman_model_raises(short_fiber, sech_pulse, base_config):
    """Unknown `raman_model` names should raise a clear ValueError."""
    cfg = SimulationConfig(**base_config, deltaZ=1e-5, raman_model="unknown_model")
    with pytest.raises(ValueError, match="Unknown raman_model"):
        MMGNLSE(fiber=short_fiber, pulse=sech_pulse, config=cfg)

@pytest.mark.parametrize("solver_name", ["ssfm", "ssfm_adaptive", "rk4ip_fixed", "rk4ip_adaptive", "mpa", "mpa_vectorized"])
def test_fiber_loss_follows_beer_lambert_law(short_fiber, sech_pulse, base_config, solver_name):
    """When n2=0 and power loss alpha > 0 [1/m], pulse energy must decay as exp(-alpha * L)."""
    short_fiber.n2 = 0.0
    alpha_np_m = 250.0  # 1/m -> exp(-250 * 0.002) = exp(-0.5) ≈ 0.60653
    short_fiber.alpha = np.full((1, len(short_fiber.lambdas)), alpha_np_m)

    extra = {"M": 4, "n_tot_max": 10, "n_tot_min": 1, "tol": 1e-5} if solver_name.startswith("mpa") else {}
    if solver_name in ("ssfm_adaptive", "rk4ip_adaptive"):
        extra["tol"] = 1e-5

    if solver_name in ("ssfm_adaptive", "rk4ip_adaptive"):
        dz = short_fiber.L0 / 10
    elif solver_name.startswith("mpa"):
        dz = 5e-6
    else:
        dz = 2e-5

    cfg = SimulationConfig(**base_config, solver=solver_name, deltaZ=dz, **extra)
    out = MMGNLSE(fiber=short_fiber, pulse=sech_pulse, config=cfg).run()

    e_in = np.sum(np.abs(sech_pulse.fields[:, 0]) ** 2)
    e_out = np.sum(np.abs(out["fields"][:, 0, -1]) ** 2)
    expected_ratio = np.exp(-alpha_np_m * short_fiber.L0)

    assert np.isclose(e_out / e_in, expected_ratio, rtol=1e-4)

def test_per_mode_differential_loss(short_fiber, sech_pulse, base_config):
    """Verify per-mode attenuation applies distinct loss rates to Mode 0 and Mode 1."""
    short_fiber.n2 = 0.0
    alpha_0 = 100.0  # 1/m
    alpha_1 = 500.0  # 1/m
    short_fiber.alpha = np.vstack([
        np.full(len(short_fiber.lambdas), alpha_0),
        np.full(len(short_fiber.lambdas), alpha_1),
    ])

    # Put equal energy in Mode 0 and Mode 1
    pulse_2mode = sech_pulse
    pulse_2mode.fields[:, 1] = pulse_2mode.fields[:, 0].copy()

    cfg = SimulationConfig(**base_config, solver="rk4ip_adaptive", deltaZ=short_fiber.L0 / 10, tol=1e-6)
    out = MMGNLSE(fiber=short_fiber, pulse=pulse_2mode, config=cfg).run()

    e0_ratio = np.sum(np.abs(out["fields"][:, 0, -1]) ** 2) / np.sum(np.abs(pulse_2mode.fields[:, 0]) ** 2)
    e1_ratio = np.sum(np.abs(out["fields"][:, 1, -1]) ** 2) / np.sum(np.abs(pulse_2mode.fields[:, 1]) ** 2)

    assert np.isclose(e0_ratio, np.exp(-alpha_0 * short_fiber.L0), rtol=1e-4)
    assert np.isclose(e1_ratio, np.exp(-alpha_1 * short_fiber.L0), rtol=1e-4)

