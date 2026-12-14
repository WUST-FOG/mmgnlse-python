import sys
import time

import numpy as np

from gmmnlse.core.config import (
    PropagationContext,
)
from gmmnlse.core.fft_backend import _fft
from gmmnlse.core.preparation import (
    build_dispersion,
    build_frequency_grid,
    build_mode_info,
    build_mpa_operators,
    build_nonlinearity,
    build_raman,
)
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

        N, num_modes = (
            self.pulse.fields.shape
        )

        self.N = N
        self.num_modes = num_modes

        mode_info = build_mode_info(
            self.fiber
        )

        omegas = (
            build_frequency_grid(
                self.pulse,
                N,
            )
        )

        nonlin_const = (
            build_nonlinearity(
                self.fiber,
                self.config,
            )
        )

        D_op = build_dispersion(
            self.fiber,
            self.config,
            N,
            num_modes,
            omegas,
        )

        fr, hrw = build_raman(
            self.pulse,
            N,
            raman_model=getattr(self.config, "raman_model", "blowwood"),
            fr_override=self.config.fr,
        )

        self.config.fr = fr

        if (
                self.config.solver
                in (
                "mpa",
                "mpa_vectorized",
        )
        ):
            D = build_mpa_operators(
                D_op,
                self.config,
                N,
                num_modes,
            )
        else:
            D = (
                    D_op
                    * self.config.deltaZ
                    / 2
            )

        fft = _fft(self.config)
        self.ctx = (
            PropagationContext(
                omegas=omegas,
                nonlin_const=nonlin_const,
                mode_info=mode_info,
                hrw=hrw,
                D=D,
                fft=fft,
            )
        )

    def _perform_step(
            self,
            field,
    ):

        solver = (
            self.config.solver
        )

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

        current = self.ctx.fft.ifft(
            self.pulse.fields,
            axis=0,
        )

        if self.config.solver.startswith("mpa"):

            step_size = (
                    self.config.deltaZ
                    * self.config.M
            )

        else:

            step_size = (
                self.config.deltaZ
            )

        n_steps = int(
            round(
                self.fiber.L0
                / step_size
            )
        )

        n_saves = self.fiber.L0 / self.config.save_period
        save_points = round(n_saves) + 1
        save_freq = round(n_steps / n_saves)  # Number of large steps per save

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
            if self.config.check_nan and np.sum(np.isnan(current)):
                sys.exit('NaN field encountered, aborting')

            # If it's time to save, get the result from the GPU if needed,
            # transform to the time domain, and save it

            if current_save < save_points and ((ii + 1) % save_freq) == 0:

                field_out_ii = self.ctx.fft.fft(
                    current,
                    axis=0,
                )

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
