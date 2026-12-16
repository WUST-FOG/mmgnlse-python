import numpy as np

from gmmnlse.nonlinear.rhs import get_dA_dz_freq, get_dA_dz_mpa_freq
from gmmnlse.nonlinear.shock import build_shock_prefactor


def _is_torch(x):
    return not isinstance(x, np.ndarray) and hasattr(x, "device")


def mpa_nrmse(current, previous):
    """Normalized RMSE across active modes (NumPy & PyTorch compatible)."""
    if _is_torch(current):
        import torch
        diff_sq = torch.mean(torch.abs(current - previous) ** 2, dim=0)
        denom = torch.max(torch.abs(current), dim=0).values
        valid = denom > 1e-12 * torch.max(denom)
        if not torch.any(valid):
            return 0.0
        return float(torch.mean(torch.sqrt(diff_sq[valid]) / denom[valid]).item())

    diff_sq = np.mean(np.abs(current - previous) ** 2, axis=0)
    denom = np.max(np.abs(current), axis=0)
    valid = denom > 1e-12 * np.max(denom)
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.sqrt(diff_sq[valid]) / denom[valid]))


def _get_cached_prefactor(sim, ctx):
    prefactor = getattr(ctx, "_shock_prefactor", None)
    if prefactor is None:
        prefactor = build_shock_prefactor(ctx.nonlin_const, sim, ctx.omegas, ctx.beta_full)
        ctx._shock_prefactor = prefactor
    return prefactor


def _get_scaled_operators(sim, ctx, depth):
    """
    Return (D_pos, D_neg) for macro-step scaled by 0.5**depth.
    Caches operators per depth on `ctx` so subdivided steps have zero setup overhead.
    """
    if depth == 0:
        return ctx.D.D_pos, ctx.D.D_neg

    cache = getattr(ctx, "_mpa_scaled_ops", None)
    if cache is None:
        cache = {}
        ctx._mpa_scaled_ops = cache

    if depth in cache:
        return cache[depth]

    scale = 0.5 ** depth
    D_op = getattr(ctx.D, "D_op", None)
    is_torch = _is_torch(ctx.D.D_pos)

    if is_torch:
        import torch
        dev = ctx.D.D_pos.device
        rdtype = torch.float32 if dev.type == "mps" else torch.float64
        q = torch.arange(sim.M + 1, dtype=rdtype, device=dev)[None, None, :]
        if D_op is not None:
            Dz = D_op[:, :, None] * (sim.deltaZ * scale) * q
        else:
            d1 = ctx.D.D_pos[:, :, 1]
            log_d1 = torch.log(torch.abs(d1)) + 1j * torch.angle(d1)
            Dz = log_d1[:, :, None] * scale * q
        ops = (torch.exp(Dz), torch.exp(-Dz))
    else:
        q = np.arange(sim.M + 1, dtype=np.float64)[None, None, :]
        if D_op is not None:
            Dz = D_op[:, :, None] * (sim.deltaZ * scale) * q
        else:
            d1 = ctx.D.D_pos[:, :, 1]
            log_d1 = np.log(np.abs(d1)) + 1j * np.angle(d1)
            Dz = log_d1[:, :, None] * scale * q
        ops = (np.exp(Dz), np.exp(-Dz))

    cache[depth] = ops
    return ops


def _run_mpa_single(A0, dt, sim, ctx,
                    vectorized=False, depth=0):
    """Run one MPA macro-step at recursion `depth` (step scale = 0.5**depth)."""
    fft = ctx.fft
    M = sim.M
    scale = 0.5 ** depth
    dz = sim.deltaZ * scale
    prefactor = _get_cached_prefactor(sim, ctx)
    D_pos, D_neg = _get_scaled_operators(sim, ctx, depth)

    relax = 1.0 if depth == 0 else 0.7
    is_torch = _is_torch(A0)

    if is_torch:
        import torch
        max_A0 = max(float(torch.max(torch.abs(A0)).item()), 1e-30)
        psi = A0.unsqueeze(-1).repeat(1, 1, M + 1)
        Up = torch.zeros_like(psi)
    else:
        max_A0 = max(float(np.max(np.abs(A0))), 1e-30)
        psi = np.repeat(A0[:, :, None], M + 1, axis=2)
        Up = np.zeros_like(psi)

    # Precompute q = 0 slice ONCE (psi[:, :, 0] == A0 is invariant across iterations)
    A_t0 = fft.fft(psi[:, :, 0] * D_pos[:, :, 0], axis=0)
    if vectorized:
        rhs0 = get_dA_dz_mpa_freq(
            A_t0[:, :, None], dt, sim, ctx.mode_info, ctx.hrw, prefactor, fft
        )[:, :, 0]
    else:
        rhs0 = get_dA_dz_freq(A_t0, dt, sim, ctx.mode_info, ctx.hrw, prefactor, fft)
    Up[:, :, 0] = dz * rhs0 * D_neg[:, :, 0]

    converged = False
    iters_used = sim.n_tot_max
    prev_nrmse = np.inf

    for iteration in range(sim.n_tot_max):
        A_w_active = psi[:, :, 1:] * D_pos[:, :, 1:]
        A_t_active = fft.fft(A_w_active, axis=0)

        if vectorized:
            rhs_active = get_dA_dz_mpa_freq(
                A_t_active, dt, sim, ctx.mode_info, ctx.hrw, prefactor, fft
            )
            Up[:, :, 1:] = dz * rhs_active * D_neg[:, :, 1:]
        else:
            for q in range(1, M + 1):
                rhs_q = get_dA_dz_freq(
                    A_t_active[:, :, q - 1], dt, sim, ctx.mode_info, ctx.hrw, prefactor, fft
                )
                Up[:, :, q] = dz * rhs_q * D_neg[:, :, q]

        if is_torch:
            last_right = psi[:, :, M].clone()
            cum_interior = torch.cumsum(Up[:, :, 1:-1], dim=2)
            trap = torch.empty_like(A_w_active)
            trap[:, :, 0] = 0.5 * (Up[:, :, 0] + Up[:, :, 1])
            if M > 1:
                trap[:, :, 1:] = 0.5 * Up[:, :, 0:1] + cum_interior + 0.5 * Up[:, :, 2:]

            psi_new = A0.unsqueeze(-1) + trap
            max_amp = float(torch.max(torch.abs(psi_new)).item())
        else:
            last_right = psi[:, :, M].copy()
            cum_interior = np.cumsum(Up[:, :, 1:-1], axis=2)
            trap = np.empty_like(A_w_active)
            trap[:, :, 0] = 0.5 * (Up[:, :, 0] + Up[:, :, 1])
            if M > 1:
                trap[:, :, 1:] = 0.5 * Up[:, :, 0:1] + cum_interior + 0.5 * Up[:, :, 2:]

            psi_new = A0[:, :, None] + trap
            max_amp = float(np.max(np.abs(psi_new)))

        if not np.isfinite(max_amp) or max_amp > 1e3 * max_A0:
            break

        psi[:, :, 1:] = (1.0 - relax) * psi[:, :, 1:] + relax * psi_new

        nrmse = mpa_nrmse(psi[:, :, M], last_right)

        if sim.verbose:
            print(f"MPA (depth={depth}) iter {iteration + 1} NRMSE={nrmse:.3e}")

        if not np.isfinite(nrmse) or (iteration >= 1 and nrmse > 2.5 * prev_nrmse and nrmse > sim.tol):
            break

        prev_nrmse = nrmse

        if iteration >= sim.n_tot_min and nrmse < sim.tol:
            converged = True
            iters_used = iteration + 1
            break

    A_final = psi[:, :, M] * D_pos[:, :, M]
    return converged, iters_used, A_final


def _mpa_adaptive(A0, dt, sim, ctx, vectorized=False, depth=0, max_depth=6):
    """Recursively halve macro-step whenever fixed-point iteration fails to converge."""
    converged, iters, A_final = _run_mpa_single(
        A0, dt, sim, ctx, vectorized=vectorized, depth=depth
    )

    if converged or depth >= max_depth:
        return iters, A_final

    it1, A_mid = _mpa_adaptive(
        A0, dt, sim, ctx, vectorized=vectorized, depth=depth + 1, max_depth=max_depth
    )
    it2, A_end = _mpa_adaptive(
        A_mid, dt, sim, ctx, vectorized=vectorized, depth=depth + 1, max_depth=max_depth
    )
    return min(max(it1, it2), sim.n_tot_max), A_end


def mpa_step_vectorized(A0, dt, sim, ctx):
    """Vectorized MPA step with adaptive step-halving."""
    return _mpa_adaptive(A0, dt, sim, ctx, vectorized=True)


def mpa_step(A0, dt, sim, ctx):
    """Slice-wise MPA step with adaptive step-halving."""
    return _mpa_adaptive(A0, dt, sim, ctx, vectorized=False)
