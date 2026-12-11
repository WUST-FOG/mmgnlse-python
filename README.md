![CI](https://github.com/WUST-FOG/mmgnlse-python/workflows/CI/badge.svg)
![Visits](https://badges.pufler.dev/visits/WUST-FOG/mmgnlse-python)

# GMMNLSE Python Solver
**[WiP]**

A modular Python solver for simulating broadband optical pulse propagation in single-mode and multimode fibers using the **Generalized Multimode Nonlinear Schrödinger Equation (GMMNLSE)**.

Built on a clean, extensible architecture supporting multiple numerical integrators, adaptive step-size control, sparse nonlinear overlap tensors ($S_{ijkl}$), stimulated Raman scattering, self-steepening, and pluggable CPU/GPU backends.

---

## Features

- **Multiple Numerical Solvers**:
  - **Adaptive RK4IP (`rk4ip`)**: 4th-order Runge–Kutta in the Interaction Picture with embedded 3rd-order error estimation, FSAL (First Same As Last) caching, and automatic step-size control.
  - **Fixed RK4IP (`rk4ip_fixed`)**: Fixed-step interaction-picture integrator with direct frequency-domain nonlinear RHS evaluation.
  - **Adaptive SSFM (`ssfm_adaptive`)**: Symmetrized Split-Step Fourier Method with embedded RK4(3) local error estimation and automatic step-size control.
  - **Fixed SSFM (`ssfm`)**: Symmetrized Split-Step Fourier Method with 4th-order Runge–Kutta nonlinear integration.
  - **Adaptive MPA (`mpa` & `mpa_vectorized`)**: Massively Parallel Algorithm with under-relaxation and recursive step-halving for stiff multimode nonlinear dynamics.
- **Full Nonlinear & Dispersive Physics**:
  - Arbitrary dispersion profiles from wavelength-dependent effective refractive indices $n_{\text{eff}}(\lambda)$ or Taylor expansion coefficients ($\beta_2 \dots \beta_{10}$).
  - Sparse 4-wave mixing / Kerr overlap tensor evaluation ($S_{ijkl}$) with optional Numba JIT acceleration.
  - Multiple silica Raman response models (**Blow-Wood**, **Hollenbeck-Cantrell**, **Lin-Agrawal**).
  - First-order optical shock / self-steepening with frequency-clamped physical bounds.
- **Validation & Benchmarking Suite**:
  - Built-in physical conservation and accuracy metrics (relative field/spectrum error, smoothed spectral envelope error, temporal centroid shift, energy error, and photon-number conservation).
  - Parallel multi-core **Numba** JIT kernels (`backend="numba"`) for sparse Kerr and Raman tensor assembly/contraction.


---

## Repository Structure

```text
```text
mmgnlse-python/
├── pyproject.toml
├── requirements.txt
├── README.md
│
├── src/
│   └── gmmnlse/
│       ├── core/
│       │   ├── config.py              # Dataclasses for SimulationConfig, Fiber, Pulse, and operators
│       │   ├── constants.py           # Physical constants (speed of light c in m/ps)
│       │   ├── fft_backend.py         # Pluggable FFT backends (NumPy, SciPy, pyFFTW, CuPy)
│       │   ├── mmgnlse.py             # Main MMGNLSE solver orchestrator and stepping loop
│       │   ├── metrics.py             # Accuracy and conservation metrics
│       │   └── operators.py           # Functions to build needed operators
│       │
│       ├── solvers/
│       │   ├── rk4ip.py               # Fixed and adaptive embedded RK4(3) Interaction Picture solvers
│       │   ├── ssfm.py                # Fixed and adaptive embedded RK4(3) Split-Step Fourier solvers
│       │   └── mpa.py                 # Slice-wise and vectorized Massively Parallel Algorithm (MPA) solvers
│       │
│       ├── nonlinear/
│       │   ├── kerr.py                # Sparse Kerr accumulation (NumPy, vectorized MPA, parallel Numba)
│       │   ├── raman.py               # Sparse Raman convolution (NumPy, parallel Numba) & silica models
│       │   ├── shock.py               # Self-steepening / optical shock prefactor and frequency operator
│       │   └── rhs.py                 # Time- and frequency-domain nonlinear RHS assembly
│       │
│       ├── fiber/
│       │   ├── dispersion.py          # Taylor & n_eff dispersion, loss extrapolation
│       │   ├── synthetic.py           # Synthetic multimode fiber generator for solver validation
│       │   ├── pulse.py               # Multimode pulse builders (Gaussian, Super-Gaussian, Sech)
│       │   └── material.py            # GeO2-doped silica Sellmeier & spectral attenuation models
│       │
│       ├── examples/
│       │   ├── 01_supercontinuum_generation.py
│       │   ├── 02_gvd_pulse_broadening.py
│       │   └── 03_soliton_propagation.py
│       │
│       └── benchmarks/
│           ├── benchmark_kerr.py
│           └── benchmark_rhs.py
│
└── tests/
    ├── conftest.py
    ├── test_metrics.py
    ├── test_physics_models.py
    └── test_solvers.py
```

---

## Installation

### Requirements
- Python 3.10+
- `numpy`
- `scipy`
- `matplotlib`
- Optional: `numba` (CPU JIT acceleration for sparse Kerr loops and Raman tensor assembly/contraction), `pyfftw` (planned multi-threaded FFTs), `cupy` (planned GPU acceleration)

```bash
git clone https://github.com/WUST-FOG/mmgnlse-python
cd mmgnlse-python

# Install the package in editable mode with dev tools
#pip install -e ".[all]"
# or without
pip install -e .
```
---

## Physics Examples

Run any of the included examples from the repository root:

1. **Octave-Spanning Supercontinuum Generation (Dudley et al., 2006)** - 6-solver comparison of a $50\text{ fs}$, $10\text{ kW}$ pulse at $835\text{ nm}$ in a $15\text{ cm}$ photonic crystal fiber:
   ```bash
   python -m gmmnlse.example.01_supercontinuum_generation
   ```
2. **Analytical GVD Pulse Broadening** - Linear Gaussian broadening over $3 L_D$ compared against exact complex analytical theory ($\tau(z)/\tau_0 = \sqrt{1 + (z/L_D)^2}$):
   ```bash
   python -m gmmnlse.example.02_gvd_pulse_broadening
   ```
3. **Fundamental Soliton ($N = 1$) Propagation** - Exact balance between anomalous dispersion ($\beta_2 < 0$) and Kerr self-phase modulation ($\gamma > 0$) across 5 soliton periods ($5 z_0$):
   ```bash
   python -m gmmnlse.example.03_soliton_propagation
   ```

---

## Benchmarks & Validation

### 1. Single-Mode Octave-Spanning Supercontinuum (Dudley et al., 2006)

The example below simulates octave-spanning supercontinuum generation of a $50\text{ fs}$, $10\text{ kW}$ hyperbolic secant pulse at $835\text{ nm}$ in a $15\text{ cm}$ photonic crystal fiber comparing 6 solvers:

```bash
python -m src.gmmnlse.example.01_supercontinuum_generation.py
```
![supercontinuum](./data/dudley_supercontinuum_6solvers.png)

### Representative Benchmark Output (on CPU)

| Solver | Time (s) | Field Err | Spec Err | Env Err | $\Delta t_c$ (fs) | Energy Err | Photon Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SSFM** | 131.820 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.00 | 1.253e-01 | 9.590e-07 |
| **SSFM Adaptive** | 41.075 | 7.225e-01 | 7.631e-01 | 7.332e-01 | 23.78 | 1.287e-01 | 2.708e-07 |
| **RK4IP Adaptive** | 72.170 | 1.039e+00 | 8.764e-01 | 8.258e-01 | 27.04 | 1.306e-01 | 6.749e-06 |
| **RK4IP Fixed** | 114.767 | 1.046e+00 | 8.594e-01 | 8.079e-01 | 31.70 | 1.303e-01 | 3.468e-06 |
| **MPA** | 166.572 | 9.529e-01 | 7.763e-01 | 7.431e-01 | 14.73 | 1.279e-01 | 3.630e-03 |
| **MPA Vectorized** | 220.029 | 9.529e-01 | 7.763e-01 | 7.431e-01 | 14.73 | 1.279e-01 | 3.630e-03 |

> **Notes on Interpreting These Results:**
> - **Non-deterministic runtimes**: Wall-clock execution times vary depending on CPU architecture, core count, background load, and FFT backend threading.
> - **High-soliton-number sensitivity**: At $N_{\text{sol}} \approx 8.7$, soliton fission is modulationally sensitive-minor step-size differences shift ejected Raman solitons by $\sim 15\text{–}30\text{ fs}$ ($\Delta t_c$) and alter carrier phases, inflating point-wise $L_2$ norms (`Field Err`, `Spec Err`) even when overall spectral broadening and photon conservation (`Photon Err`) agree closely.
> - **Energy vs. Photon Conservation**: Because stimulated Raman scattering ($f_R = 0.18$) transfers $\sim 12.5\text{–}13\%$ of optical pulse energy to silica vibrational phonons during soliton red-shifting, total pulse energy decreases physically while **photon number** remains conserved.


### 2. Multimode NumPy vs. Numba Backend Benchmark (13 Modes, 325 $S_{ijkl}$ Terms)

Evaluates both the isolated nonlinear RHS kernel (`get_dA_dz_freq`: Kerr + Raman + Shock) and end-to-end propagation across all 6 solvers on a 13-mode fiber ($N = 4096$, $L = 2.0\text{ mm}$, $f_R = 0.18$, self-steepening enabled):

```bash
python -m gmmnlse.benchmarks.benchmark_rhs
```

- **Isolated RHS Kernel (`get_dA_dz_freq`)**:
  - **NumPy**: `270.190 ms` | **Numba**: `78.823 ms` (**3.43× speedup**, relative error `2.263e-16`)
- **Isolated Kerr Kernel (`compute_kerr`, $N = 8192$, 13 modes)**:
  - **NumPy**: `34.471 ms` | **Numba**: `3.673 ms` (**9.38× speedup**, relative error `1.822e-16`)

| Solver | NumPy (s) | Numba (s) | Speedup | NumPy vs. Numba Err | Photon Err (Numba) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ssfm** | 37.634 | 39.671 | 0.95× | 0.000e+00 | 3.254e-14 |
| **ssfm_adaptive** | 4.182 | 4.690 | 0.89× | 0.000e+00 | 3.795e-15 |
| **rk4ip_fixed** | 35.110 | 30.231 | 1.16× | 0.000e+00 | 3.450e-16 |
| **rk4ip_adaptive** | 5.040 | **3.877** | **1.30×** | **0.000e+00** | **1.150e-16** |
| **mpa** | 101.552 | 98.246 | 1.03× | 0.000e+00 | 6.899e-16 |
| **mpa_vectorized** | 122.046 | 87.832 | 1.39× | 0.000e+00 | 6.899e-16 |

---

## Solver Selection Guide

| Solver (`config.solver`) | Method | Best Use Case | Key Parameters |
| :--- | :--- | :--- | :--- |
| `"ssfm_adaptive"` | Embedded RK4(3) Split-Step Fourier | Fastest CPU solver for single-mode and few-mode runs | `tol` (e.g., `3e-4`), `deltaZ` (save interval) |
| `"rk4ip"` | Embedded RK4(3) Interaction Picture + FSAL | High-precision reference runs ($< 10^{-8}$ photon error) | `tol` (e.g., `1e-5`), `deltaZ` (save interval) |
| `"ssfm"` | Fixed-step Symmetrized RK4 Split-Step | Uniform step-size convergence testing | `deltaZ` |
| `"rk4ip_fixed"` | Fixed-step RK4 Interaction Picture | Uniform step-size interaction-picture baseline | `deltaZ` |
| `"mpa"` | Adaptive slice-wise Massively Parallel Algorithm | CPU multimode simulations (cache-friendly) | `M` (`4-8`), `deltaZ`, `tol`, `n_tot_max` |
| `"mpa_vectorized"` | Adaptive batched 3D MPA | GPU (`CuPy`) multimode simulations | `M` (`4-8`), `deltaZ`, `tol`, `n_tot_max` |

---

## Validation Metrics (`src/gmmnlse/core/metrics.py`)

Because broadband supercontinuum dynamics exhibit rapid carrier-envelope phase oscillations and minor soliton timing shifts across solvers, `metrics.py` provides both strict $L_2$ and physically invariant metrics:

- `relative_field_error(field_ref, field)`: Complex time-domain $L_2$ norm error.
- `relative_spectrum_error(field_ref, field)`: Spectral intensity $L_2$ norm error.
- `smoothed_spectrum_error(field_ref, field, smooth_bins=15)`: Spectral envelope error insensitive to fine interference fringes.
- `temporal_centroid_error_fs(field_ref, field, dt)`: Power-weighted temporal center-of-mass shift (in fs) to verify Raman soliton deceleration.
- `relative_energy_error(field_ref, field)`: Total pulse energy difference.
- `photon_number_error(field_init, field_final, omegas, f0)`: Relative conservation of total photon number $\sum |A(\omega)|^2 / (\omega_0 + \omega)$, which remains invariant under stimulated Raman scattering.

---

## Running Tests & Benchmarks

```bash
# Run automated unit and solver verification suite
pytest -v

# Run individual performance benchmarks
python -m gmmnlse.benchmarks.benchmark_kerr
python -m gmmnlse.benchmarks.benchmark_rhs
```

---

## References & Acknowledgments

- J. M. Dudley, G. Genty, and S. Coen, *"Supercontinuum generation in photonic crystal fiber,"* Rev. Mod. Phys. **78**, 1135-1184 (2006).
- J. Hult, *"A fourth-order Runge–Kutta in the interaction picture method for simulating supercontinuum generation in optical fibers,"* J. Lightwave Technol. **25**, 3770-3775 (2007).
- L. G. Wright et al., *"Multimode nonlinear fiber optics: massively parallel numerical solver, tutorial, and outlook,"* IEEE J. Sel. Top. Quantum Electron. **24**, 1-16 (2018).
- Y.-H. Chen et al., [*MMTools* (Cornell Wise Lab)](https://github.com/AaHaHaa/MMTools/tree/main), for interaction-picture adaptive stepping and broadband numerical schemes.

---

## License
[MIT](https://choosealicense.com/licenses/mit/)
