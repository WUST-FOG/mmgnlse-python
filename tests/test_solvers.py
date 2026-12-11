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

