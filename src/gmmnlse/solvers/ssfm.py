import importlib.util

import numpy as np

NUMBA_AVAILABLE = importlib.util.find_spec("numba") is not None


from gmmnlse.nonlinear.rhs import get_dA_dz
from gmmnlse.nonlinear.shock import build_shock_prefactor
from gmmnlse.solvers.mpa import _is_torch


def _get_cached_prefactor(sim, ctx):
    prefactor = getattr(ctx, "_shock_prefactor", None)
    if prefactor is None:
        prefactor = build_shock_prefactor(ctx.nonlin_const, sim, ctx.omegas)
        ctx._shock_prefactor = prefactor
    return prefactor


def _ssfm_single(A0, dt, dz, exp_half_D, sim, ctx, prefactor):
    """Execute a single symmetric RK4-SSFM step of length `dz`."""
    A_t = ctx.fft.fft(A0 * exp_half_D, axis=0)

    k1 = dz * get_dA_dz(A_t, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)
    k2 = dz * get_dA_dz(A_t + 0.5 * k1, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)
    k3 = dz * get_dA_dz(A_t + 0.5 * k2, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)
    k4 = dz * get_dA_dz(A_t + k3, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)

    A_t_new = A_t + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    A_w = ctx.fft.ifft(A_t_new, axis=0)
    return A_w * exp_half_D


def _ssfm_rk4_embedded(A0, dt, dz, exp_half_D, sim, ctx, prefactor):
    """
    Single symmetric RK4-SSFM step with zero-cost embedded 3rd-order error estimate.
    Uses only 4 RHS evaluations total.
    """
    A_t = ctx.fft.fft(A0 * exp_half_D, axis=0)

    k1 = dz * get_dA_dz(A_t, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)
    k2 = dz * get_dA_dz(A_t + 0.5 * k1, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)
    k3 = dz * get_dA_dz(A_t + 0.5 * k2, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)
    k4 = dz * get_dA_dz(A_t + k3, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)

    A_t_new = A_t + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    # Embedded local truncation error vector: O(dz^4)
    err_vec = (k1 - 2.0 * k2 + 2.0 * k3 - k4) / 6.0

    if _is_torch(A_t_new):
        import torch
        norm_field = torch.linalg.vector_norm(A_t_new)
        if norm_field == 0.0 or not torch.isfinite(norm_field):
            err = float("inf")
        else:
            err = float(torch.linalg.vector_norm(err_vec) / norm_field)
    else:
        norm_field = np.linalg.norm(A_t_new)
        if norm_field == 0.0 or not np.isfinite(norm_field):
            err = np.inf
        else:
            err = float(np.linalg.norm(err_vec) / norm_field)

    A_w = ctx.fft.ifft(A_t_new, axis=0)
    return A_w * exp_half_D, err


def ssfm_step(A0, dt, sim, ctx):
    """Fixed-step symmetrized split-step Fourier method with RK4."""
    prefactor = _get_cached_prefactor(sim, ctx)

    exp_D = getattr(ctx, "_ssfm_exp_D", None)
    if exp_D is None:
        if _is_torch(ctx.D):
            import torch
            exp_D = torch.exp(ctx.D)
        else:
            exp_D = np.exp(ctx.D)
        ctx._ssfm_exp_D = exp_D

    A_next, _ = _ssfm_rk4_embedded(
        A0, dt, sim.deltaZ, exp_D, sim, ctx, prefactor
    )
    return A_next


def ssfm_adaptive_step(A0, dt, dz, sim, ctx,
                       tol=1e-4, dz_min=1e-7, dz_max=7.5e-4,
                       fft=None):
    """
    Single adaptive RK4(3)-SSFM step (4 RHS evaluations total).
    Returns (accepted, A_next, dz_used, dz_next).
    """
    prefactor = _get_cached_prefactor(sim, ctx)

    half_D_op = getattr(ctx, "_ssfm_half_D_op", None)
    if half_D_op is None:
        half_D_op = ctx.D / sim.deltaZ
        ctx._ssfm_half_D_op = half_D_op

    if _is_torch(half_D_op):
        import torch
        exp_half_D = torch.exp(half_D_op * dz)
    else:
        exp_half_D = np.exp(half_D_op * dz)

    A_next, err = _ssfm_rk4_embedded(
        A0, dt, dz, exp_half_D, sim, ctx, prefactor
    )

    if not np.isfinite(err):
        return False, A0, dz, max(0.25 * dz, dz_min)

    if err == 0.0:
        factor = 2.0
    else:
        factor = 0.9 * (tol / err) ** 0.25

    factor = float(np.clip(factor, 0.25, 2.0))
    dz_next = float(np.clip(dz * factor, dz_min, dz_max))

    if err <= tol or dz <= dz_min * 1.01:
        return True, A_next, dz, dz_next

    return False, A0, dz, dz_next

def ssfm_adaptive_macro_step(A0, dt, sim, ctx):
    """
    Advances one fixed macro-interval `sim.deltaZ` using adaptive RK4(3)-SSFM,
    persisting the optimal sub-step size on `ctx`.
    """
    tol = getattr(sim, "tol", 1e-4)
    dz_min = getattr(sim, "dz_min", 1e-7)
    if sim.dz_max is None:
        dz_max = sim.deltaZ
    else:
        dz_max = getattr(sim, "dz_max", sim.deltaZ)

    dz_sub = getattr(ctx, "_ssfm_dz_sub", None)
    if dz_sub is None:
        dz_sub = min(0.25 * sim.deltaZ, dz_max)

    z_curr = 0.0
    z_target = sim.deltaZ
    current = A0

    while z_curr < z_target - 1e-15:
        dz_try = min(dz_sub, z_target - z_curr)
        accepted, current_next, dz_used, dz_suggested = ssfm_adaptive_step(
            current,
            dt,
            dz_try,
            sim,
            ctx,
            tol=tol,
            dz_min=dz_min,
            dz_max=dz_max,
        )

        if accepted:
            current = current_next
            z_curr += dz_used
            if dz_try == dz_sub:
                dz_sub = dz_suggested
        else:
            dz_sub = dz_suggested

    ctx._ssfm_dz_sub = dz_sub
    return current

