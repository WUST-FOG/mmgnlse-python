import sys
import time

import numpy as np

from gmmnlse.core.config import PropagationContext
from gmmnlse.core.fft_backend import _fft
from gmmnlse.core.preparation import (
    build_dispersion,
    build_frequency_grid,
    build_mode_info,
    build_mpa_operators,
    build_nonlinearity,
    build_raman,
)
from gmmnlse.nonlinear.raman import raman_polarisation
from gmmnlse.solvers.mpa import (
    mpa_step,
    mpa_step_vectorized,
)
from gmmnlse.solvers.rk4ip import rk4ip_adaptive_step, rk4ip_step
from gmmnlse.solvers.ssfm import ssfm_adaptive_macro_step, ssfm_step


class MMGNLSE:

    def __init__(
            self,
            fiber,
            pulse,
            config,
    ):

        self.fiber = fiber
        self.pulse = pulse
        self.config = config

        self._prepare()

    def _prepare(self):

        self.N, self.num_modes = self.pulse.fields.shape

        mode_info = build_mode_info(self.fiber)

        omegas = build_frequency_grid(self.pulse, self.N)

        nonlin_const = build_nonlinearity(self.fiber, self.config)

        D_op, beta_full = build_dispersion(
            self.fiber,
            self.config,
            self.N,
            self.num_modes,
            omegas,
        )

        if getattr(self.config, "raman_model", "blowwood") == "polarisation":
            fr, hrw, hrw_b = raman_polarisation(
                self.pulse,
                self.N,
                fr_override=self.config.fr if self.config.fr > 0 else None,
            )
            self.config.fr = fr
            mode_info.hrw_b = hrw_b
        else:
            fr, hrw = build_raman(
                self.pulse,
                self.N,
                raman_model=getattr(self.config, "raman_model", "blowwood"),
                fr_override=self.config.fr,
            )

        self.config.fr = fr

        if self.config.solver.startswith("mpa"):
            D = build_mpa_operators(
                D_op,
                self.config,
                self.N,
                self.num_modes,
            )
        else:
            D = (
                    D_op
                    * self.config.deltaZ
                    / 2
            )

        if self.config.backend == "torch":
            import torch

            from gmmnlse.core.config import MPAOperators
            from gmmnlse.core.fft_backend import get_torch_device

            device = get_torch_device(getattr(self.config, "device", None))
            use_single = (device.type == "mps") or (getattr(self.config, "precision", "double") == "single")
            cdtype = torch.complex64 if use_single else torch.complex128
            rdtype = torch.float32 if use_single else torch.float64

            if isinstance(D, MPAOperators):
                D = MPAOperators(
                    D_pos=torch.as_tensor(D.D_pos, dtype=cdtype, device=device),
                    D_neg=torch.as_tensor(D.D_neg, dtype=cdtype, device=device),
                    **({"D_op": torch.as_tensor(D.D_op, dtype=cdtype, device=device)} if hasattr(D,
                                                                                "D_op") and D.D_op is not None else {}),
                )
            else:
                D = torch.as_tensor(D, dtype=cdtype, device=device)

            if beta_full is not None:
                beta_full = torch.as_tensor(beta_full, dtype=rdtype, device=device)

            hrw = torch.as_tensor(hrw, dtype=cdtype, device=device)
            omegas = torch.as_tensor(omegas, dtype=rdtype, device=device)
            mode_info.SR = torch.as_tensor(mode_info.SR, dtype=rdtype, device=device)
            mode_info.SR_full = torch.as_tensor(mode_info.SR_full, dtype=rdtype, device=device)
            mode_info.nonzero_midx1234s = torch.as_tensor(
                mode_info.nonzero_midx1234s, dtype=torch.long, device=device
            )
            if mode_info.SR_raman_a_full is not None:
                mode_info.SR_raman_a = torch.as_tensor(mode_info.SR_raman_a, dtype=rdtype, device=device)
                mode_info.SR_raman_a_full = torch.as_tensor(mode_info.SR_raman_a_full, dtype=rdtype, device=device)
                mode_info.nonzero_midx1234s_a = torch.as_tensor(mode_info.nonzero_midx1234s_a, dtype=torch.long,
                                                                device=device)
            if mode_info.SR_raman_b_full is not None:
                mode_info.SR_raman_b = torch.as_tensor(mode_info.SR_raman_b, dtype=rdtype, device=device)
                mode_info.SR_raman_b_full = torch.as_tensor(mode_info.SR_raman_b_full, dtype=rdtype, device=device)
                mode_info.nonzero_midx1234s_b = torch.as_tensor(mode_info.nonzero_midx1234s_b, dtype=torch.long,
                                                                device=device)
            if mode_info.hrw_b is not None:
                mode_info.hrw_b = torch.as_tensor(mode_info.hrw_b, dtype=cdtype, device=device)
            self._torch_device = device
            self._torch_cdtype = cdtype


        fft = _fft(self.config)
        self.ctx = (
            PropagationContext(
                omegas=omegas,
                nonlin_const=nonlin_const,
                mode_info=mode_info,
                hrw=hrw,
                D=D,
                fft=fft,
                beta_full=beta_full,
            )
        )

    def _perform_step(self, field):

        solver = self.config.solver

        if solver == "ssfm":
            return ssfm_step(
                field,
                self.pulse.dt,
                self.config,
                self.ctx,
            )

        if solver == "ssfm_adaptive":
            return ssfm_adaptive_macro_step(
                field,
                self.pulse.dt,
                self.config,
                self.ctx,
            )

        if solver == "rk4ip_adaptive":
            return rk4ip_adaptive_step(
                field,
                self.pulse.dt,
                self.config,
                self.ctx,
            )

        if solver == "rk4ip_fixed":
            return rk4ip_step(
                field,
                self.pulse.dt,
                self.config,
                self.ctx,
            )

        if solver == "mpa":
            return mpa_step(
                field,
                self.pulse.dt,
                self.config,
                self.ctx,
            )

        if solver == "mpa_vectorized":
            return mpa_step_vectorized(
                field,
                self.pulse.dt,
                self.config,
                self.ctx,
            )

        raise ValueError(
            f"Unknown solver {solver}"
        )

    def run(self):

        if self.config.backend == "torch":
            import torch
            pulse_gpu = torch.as_tensor(self.pulse.fields,
                                        dtype=self._torch_cdtype,
                                        device=self._torch_device)
            current = self.ctx.fft.ifft(pulse_gpu,
                                        axis=0)
        else:
            current = self.ctx.fft.ifft(self.pulse.fields,
                                        axis=0)


        if self.config.solver.startswith("mpa"):

            step_size = (
                    self.config.deltaZ
                    * self.config.M
            )

        else:

            step_size = (
                self.config.deltaZ
            )

        n_steps = int(round(self.fiber.L0 / step_size))
        n_saves = self.fiber.L0 / self.config.save_period
        save_points = round(n_saves) + 1

        if n_steps < round(n_saves):
            raise ValueError(
                f"Macro step_size ({step_size:.3e} m) cannot exceed "
                f"save_period ({self.config.save_period:.3e} m). "
                f"For MPA, set deltaZ <= save_period / M."
            )

        save_freq = max(1, round(n_steps / n_saves))

        field_out = np.zeros(
            (
                self.N,
                self.num_modes,
                save_points,
            ),
            dtype=np.complex128,
        )
        # Start by saving the initial condition
        field_out[:, :, 0] = self.pulse.fields
        current_save = 1

        # Finally, setup a small matrix to track the number of iterations per step
        if self.config.solver.startswith("mpa"):
            iterations_hist = np.zeros((self.config.n_tot_max, 1))
            full_iterations_hist = np.zeros(
                (self.config.n_tot_max, save_points - 1)
            )

        t0 = time.time()
        for ii in range(n_steps):
            if self.config.verbose:
                t_in_loop = time.time()
                print(ii)

            if self.config.solver.startswith("mpa"):
                num_it, current = (
                    self._perform_step(
                        current
                    )
                )
                iterations_hist[num_it - 1] += 1
            else:
                current = (
                    self._perform_step(
                        current
                    )
                )

            # Check for any NaN elements, if desired
            if self.config.check_nan:
                if self.config.backend == "torch":
                    if torch.isnan(current).any():
                        sys.exit('NaN field encountered, aborting')
                elif np.isnan(current).any():
                    sys.exit('NaN field encountered, aborting')
            # If it's time to save, get the result from the GPU if needed,
            # transform to the time domain, and save it

            if current_save < save_points and ((ii + 1) % save_freq) == 0:

                field_out_ii = self.ctx.fft.fft(
                    current,
                    axis=0,
                )
                if self.config.backend == "torch":
                    field_out_ii = field_out_ii.detach().cpu().numpy()

                field_out[:, :, current_save] = field_out_ii

                if self.config.solver.startswith("mpa"):
                    full_iterations_hist[
                        :,
                        current_save - 1
                    ] = iterations_hist[:, 0]

                    iterations_hist[:] = 0

                current_save += 1

            # Also print the time per step if verbose
            if self.config.verbose:
                print(f'Elapsed time is {time.time() - t_in_loop} seconds.')

        fulltime = time.time() - t0

        ## Save the results
        output = {
            'fields': field_out,
            'dt': self.pulse.dt,
            'seconds': fulltime
        }

        if self.config.solver.startswith("mpa"):
            output['full_iterations_hist'] = full_iterations_hist

        return output
