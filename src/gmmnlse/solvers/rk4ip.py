import importlib.util

import numpy as np

if importlib.util.find_spec("torch") is not None:
    import torch
    TORCH_AVAILABLE = True
else:
    TORCH_AVAILABLE = False


from gmmnlse.nonlinear.rhs import get_dA_dz_freq
from gmmnlse.nonlinear.shock import build_shock_prefactor
from gmmnlse.solvers.mpa import _is_torch


def _get_cached_prefactor(sim, ctx):
    prefactor = getattr(ctx, "_shock_prefactor", None)
    if prefactor is None:
        prefactor = build_shock_prefactor(ctx.nonlin_const, sim, ctx.omegas)
        ctx._shock_prefactor = prefactor
    return prefactor


def _get_half_D_op(sim, ctx):
    half_D_op = getattr(ctx, "_rk4ip_half_D_op", None)
    if half_D_op is None:
        half_D_op = ctx.D / sim.deltaZ
        ctx._rk4ip_half_D_op = half_D_op
    return half_D_op


def _nl_op_freq(A_w, dt, sim, ctx, prefactor):
    """Evaluate nonlinear operator N(A) directly in frequency domain (1 FFT + 1 IFFT)."""
    A_t = ctx.fft.fft(A_w, axis=0)
    return get_dA_dz_freq(A_t, dt, sim, ctx.mode_info, ctx.hrw, prefactor, ctx.fft)


def _rk4ip_single(A_w, dt, dz, half_D_op, sim, ctx, prefactor, k1_cached=None):
    is_torch = _is_torch(A_w)
    exp_half_D = torch.exp(half_D_op * dz) if is_torch else np.exp(half_D_op * dz)
    A_I = A_w * exp_half_D

    N_start = _nl_op_freq(A_w, dt, sim, ctx, prefactor) if k1_cached is None else k1_cached
    k1 = dz * (exp_half_D * N_start)
    k2 = dz * _nl_op_freq(A_I + 0.5 * k1, dt, sim, ctx, prefactor)
    k3 = dz * _nl_op_freq(A_I + 0.5 * k2, dt, sim, ctx, prefactor)
    k4 = dz * _nl_op_freq(exp_half_D * (A_I + k3), dt, sim, ctx, prefactor)

    A_w_next = exp_half_D * (A_I + (k1 + 2.0 * k2 + 2.0 * k3) / 6.0) + k4 / 6.0
    err_vec = exp_half_D * ((k1 - 2.0 * k2 + 2.0 * k3) / 6.0) - k4 / 6.0

    if is_torch:
        norm_A = torch.linalg.vector_norm(A_w_next)
        err = float("inf") if (norm_A == 0.0 or not torch.isfinite(norm_A)) else float(torch.linalg.vector_norm(err_vec) / norm_A)
    else:
        norm_A = np.linalg.norm(A_w_next)
        err = np.inf if (norm_A == 0.0 or not np.isfinite(norm_A)) else float(np.linalg.norm(err_vec) / norm_A)

    return A_w_next, err


def _rk4ip_single(A_w, dt, dz, half_D_op, sim, ctx, prefactor, k1_cached=None):
    """
    Hult (2007) 4th-order RK4IP step with FSAL and embedded 3rd-order error estimate.
    """
    is_torch = _is_torch(A_w)
    if is_torch:
        import torch
        exp_half_D = torch.exp(half_D_op * dz)
    else:
        exp_half_D = np.exp(half_D_op * dz)

    A_I = A_w * exp_half_D

    N_start = _nl_op_freq(A_w, dt, sim, ctx, prefactor) if k1_cached is None else k1_cached
    k1 = dz * (exp_half_D * N_start)
    k2 = dz * _nl_op_freq(A_I + 0.5 * k1, dt, sim, ctx, prefactor)
    k3 = dz * _nl_op_freq(A_I + 0.5 * k2, dt, sim, ctx, prefactor)
    k4 = dz * _nl_op_freq(exp_half_D * (A_I + k3), dt, sim, ctx, prefactor)

    A_w_next = exp_half_D * (A_I + (k1 + 2.0 * k2 + 2.0 * k3) / 6.0) + k4 / 6.0

    # Embedded local error vector: O(dz^4)
    err_vec = exp_half_D * ((k1 - 2.0 * k2 + 2.0 * k3) / 6.0) - k4 / 6.0

    if is_torch:
        norm_A = torch.linalg.vector_norm(A_w_next)
        err = float("inf") if (norm_A == 0.0 or not torch.isfinite(norm_A)) else float(torch.linalg.vector_norm(err_vec) / norm_A)
    else:
        norm_A = np.linalg.norm(A_w_next)
        err = np.inf if (norm_A == 0.0 or not np.isfinite(norm_A)) else float(np.linalg.norm(err_vec) / norm_A)

    return A_w_next, err


def rk4ip_step(A0, dt, sim, ctx):
    """Fixed-step RK4IP solver (for solver='rk4ip_fixed')."""
    prefactor = _get_cached_prefactor(sim, ctx)
    half_D_op = _get_half_D_op(sim, ctx)

    k1_cached = getattr(ctx, "_rk4ip_fsal_N", None)
    A_next, _ = _rk4ip_single(
        A0, dt, sim.deltaZ, half_D_op, sim, ctx, prefactor, k1_cached=k1_cached
    )
    ctx._rk4ip_fsal_N = _nl_op_freq(A_next, dt, sim, ctx, prefactor)
    return A_next


def rk4ip_adaptive_step(A0, dt, sim, ctx):
    """
    Embedded RK4(3)-IP adaptive solver (4 RHS evaluations per accepted step).
    """
    is_torch = _is_torch(A0)
    prefactor = _get_cached_prefactor(sim, ctx)
    half_D_op = _get_half_D_op(sim, ctx)

    tol = getattr(sim, "tol", 3e-4)
    dz_min = getattr(sim, "dz_min", 1e-7)

    if sim.dz_max is None:
        dz_max = sim.deltaZ
    else:
        dz_max = getattr(sim, "dz_max", sim.deltaZ)

    dz_sub = getattr(ctx, "_rk4ip_dz_sub", None)
    if dz_sub is None:
        dz_sub = min(0.25 * sim.deltaZ, dz_max)

    # Cache exp(half_D_op * dz) when step size stays constant across consecutive sub-steps
    cached_dz, cached_exp = getattr(ctx, "_rk4ip_exp_cache", (None, None))

    z_curr = 0.0
    z_target = sim.deltaZ
    current = A0

    while z_curr < z_target - 1e-15:
        dz_try = min(dz_sub, z_target - z_curr)

        if dz_try == cached_dz:
            exp_half_D = cached_exp
        else:
            if is_torch:
                import torch
                exp_half_D = torch.exp(half_D_op * dz_try)
            else:
                exp_half_D = np.exp(half_D_op * dz_try)
            cached_dz, cached_exp = dz_try, exp_half_D

        A_I = current * exp_half_D
        k1 = dz_try * (exp_half_D * _nl_op_freq(current, dt, sim, ctx, prefactor))
        k2 = dz_try * _nl_op_freq(A_I + 0.5 * k1, dt, sim, ctx, prefactor)
        k3 = dz_try * _nl_op_freq(A_I + 0.5 * k2, dt, sim, ctx, prefactor)
        k4 = dz_try * _nl_op_freq(exp_half_D * (A_I + k3), dt, sim, ctx, prefactor)

        A_next = exp_half_D * (A_I + (k1 + 2.0 * k2 + 2.0 * k3) / 6.0) + k4 / 6.0
        err_vec = exp_half_D * ((k1 - 2.0 * k2 + 2.0 * k3) / 6.0) - k4 / 6.0
        if is_torch:
            import torch
            norm_A = torch.linalg.vector_norm(A_next)
            err = float("inf") if (norm_A == 0.0 or not torch.isfinite(norm_A)) else float(
                torch.linalg.vector_norm(err_vec) / norm_A)
        else:
            norm_A = np.linalg.norm(A_next)
            err = np.inf if (norm_A == 0.0 or not np.isfinite(norm_A)) else float(np.linalg.norm(err_vec) / norm_A)

        factor = 2.0 if err == 0.0 else float(np.clip(0.9 * (tol / err) ** 0.25, 0.25, 2.0))
        dz_suggested = float(np.clip(dz_try * factor, dz_min, dz_max))

        if err <= tol or dz_try <= dz_min * 1.01:
            current = A_next
            z_curr += dz_try
            if dz_try == dz_sub:
                dz_sub = dz_suggested
        else:
            dz_sub = dz_suggested

    ctx._rk4ip_dz_sub = dz_sub
    ctx._rk4ip_exp_cache = (cached_dz, cached_exp)
    return current

