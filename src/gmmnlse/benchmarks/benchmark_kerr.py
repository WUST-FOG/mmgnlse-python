import time

import numpy as np

from gmmnlse.core.config import ModeInfo, SimulationConfig
from gmmnlse.nonlinear.kerr import compute_kerr

# synthetic field
N = 8192
num_modes = 13

rng = np.random.default_rng(42)

A_t = (
    rng.standard_normal((N, num_modes))
    + 1j * rng.standard_normal((N, num_modes))
)

# synthetic SR
SR = np.zeros(
    (num_modes,
     num_modes,
     num_modes,
     num_modes)
)

for i in range(num_modes):

    SR[i, i, i, i] = 1.0

    for j in range(num_modes):

        if i != j:
            SR[i, i, j, j] = 0.67

nz = np.nonzero(SR)

mode_info = ModeInfo(
    SR=SR[nz],
    SR_full=SR,
    nonzero_midx1234s=np.vstack(nz),
)


# simulation settings
base_params = {
    "f0": 359.0,
    "deltaZ": 1.5e-5,
    "save_period": 1e-3,
    "SK_factor": 1.0,
    "fr": 0.18,
}

sim_reference = SimulationConfig(**base_params, backend="numpy")
sim_numba = SimulationConfig(**base_params, backend="numba")

# warm-up numba compilation
print("Compiling Numba...")

compute_kerr(
    A_t,
    sim_numba,
    mode_info,
)

print("Compilation done.")


# reference timing
n_runs = 5

times_ref = []

for _ in range(n_runs):

    t0 = time.perf_counter()

    Up_ref = compute_kerr(
        A_t,
        sim_reference,
        mode_info,
    )

    times_ref.append(
        time.perf_counter() - t0
    )

# numba timing
times_numba = []

for _ in range(n_runs):

    t0 = time.perf_counter()

    Up_numba = compute_kerr(
        A_t,
        sim_numba,
        mode_info,
    )

    times_numba.append(
        time.perf_counter() - t0
    )


# compare outputs
difference = np.max(
    np.abs(
        Up_ref - Up_numba
    )
)

relative_error = (
    np.linalg.norm(
        Up_ref - Up_numba
    )
    /
    np.linalg.norm(
        Up_ref
    )
)


# report
ref_mean = np.mean(times_ref)
numba_mean = np.mean(times_numba)

print()
print("===== RESULTS =====")
print()

print(
    f"Reference: {ref_mean:.6f} s"
)

print(
    f"Numba:     {numba_mean:.6f} s"
)

print(
    f"Speedup:   {ref_mean/numba_mean:.2f}x"
)

print(
    f"Max abs error:   {difference:.3e}"
)

print(
    f"Relative error:  {relative_error:.3e}"
)

