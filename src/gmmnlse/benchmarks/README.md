## Benchmarks & Validation

All benchmarks below were recorded on a 16-thread CPU paired with an `PyTorch 2.11.0+cu128`, `complex128` double precision.
Results will scale proportionally on desktop/datacenter GPUs (e.g., RTX 4090, A100, H100) and multi-core workstations.

### 1. Single-Mode Octave-Spanning Supercontinuum (Dudley et al., 2006)

The example below simulates octave-spanning supercontinuum generation of a $50\text{ fs}$, $10\text{ kW}$ hyperbolic secant pulse at $835\text{ nm}$ in a $15\text{ cm}$ photonic crystal fiber comparing 6 solvers:

```bash
python -m gmmnlse.examples.01_supercontiuum_generation
```

![supercontinuum](../../../data/dudley_supercontinuum_6solvers.png)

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


### 3. FFT Backend Benchmark (13 Modes, 325 $S_{ijkl}$ Terms)

Evaluates batched 1D FFT round-trips along `axis=0` and end-to-end `rk4ip_adaptive` propagation (`N = 4096`, `13` modes, `L = 2.0 mm`, `backend="numba"`, `16` CPU workers).

#### Part 1: Isolated FFT & Nonlinear RHS Kernel

| FFT Backend | FFT + IFFT (ms) | FFT Speedup | RHS Kernel (ms) | RHS Speedup | RHS Rel Err |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`numpy`** | 3.132 | 1.00× | 83.877 | 1.00× | `0.000e+00` |
| **`scipy`** | 1.930 | 1.62× | 62.994 | 1.33× | `0.000e+00` |
| **`pyfftw`** | **1.916** | **1.63×** | **58.205** | **1.44×** | `3.657e-16` |

#### Part 2: End-to-End `rk4ip_adaptive` Propagation

| FFT Backend | Runtime (s) | Speedup | vs. NumPy FFT Err | Photon Err |
| :--- | :---: | :---: | :---: | :---: |
| **`numpy`** | 4.228 | 1.00× | `0.000e+00` | `4.600e-16` |
| **`scipy`** | 3.215 | 1.32× | `0.000e+00` | `4.600e-16` |
| **`pyfftw`** | **2.963** | **1.43×** | `4.787e-16` | `3.450e-16` |

> **Notes & Tips (`FFT Backends`):**
> * **`scipy` vs. `pyfftw`:** Both deliver ~1.3×–1.4× end-to-end CPU speedups over `numpy.fft`. `scipy` requires zero external C libraries and has no plan-compilation warm-up, making it the best zero-setup CPU default. `pyfftw` edges out `scipy` on long runs once FFTW wisdom is cached.
> * **Thread Contention:** When using `backend="numba"` alongside multi-threaded `scipy` or `pyfftw`, both libraries use all available CPU cores (`workers=-1`). On high-core-count servers (>32 cores), setting `fft_workers=8` or `16` can prevent thread-pool oversubscription on smaller grids (`N <= 4096`).

### 4. CPU vs. GPU Acceleration Benchmark (10 Modes, 190 $S_{ijkl}$ Terms)

Compares NumPy, Numba (CPU), PyTorch (CPU), and PyTorch (CUDA GPU) across a 10-mode multimode fiber (`N = 4096`, `10` modes, `190` non-zero $S_{ijkl}$ terms, `L = 2.0 mm`).

#### Part 1: Isolated Nonlinear RHS Kernel (`get_dA_dz_freq`)

| Backend | Device | Mean Time (ms) | Speedup vs. Numba | Rel Err vs. NumPy |
| :--- | :---: | :---: | :---: | :---: |
| **`numpy`** | `cpu` | 60.942 | — | `0.000e+00` |
| **`numba`** | `cpu` | 49.252 | 1.00× | `2.403e-16` |
| **`torch`** | `cpu` | 18.441 | 2.67× | `3.755e-16` |
| **`torch`** | **`cuda:0`** | **5.232** | **9.41×** | `3.951e-16` |

#### Part 2: End-to-End 6-Solver Propagation

| Solver | Numba CPU (s) | Torch CPU (s) | Torch CUDA (s) | GPU Speedup | GPU Rel Err | Photon Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ssfm`** | 16.993 | 8.701 | **2.871** | **5.92×** | `5.529e-14` | `9.866e-14` |
| **`ssfm_adaptive`** | 1.856 | 1.025 | **0.402** | **4.62×** | `7.113e-15` | `1.275e-14` |
| **`rk4ip_fixed`** | 15.074 | 8.320 | **2.345** | **6.43×** | `4.865e-15` | `2.237e-16` |
| **`rk4ip_adaptive`** | 1.939 | 1.087 | **0.434** | **4.47×** | `8.064e-16` | `6.711e-16` |
| **`mpa`** | 45.438 | 20.985 | **8.419** | **5.40×** | `5.732e-16` | `1.119e-16` |
| **`mpa_vectorized`** | 45.734 | 119.411 | **19.989** | **2.29×** | `5.732e-16` | `1.119e-16` |

> **Notes & Tips (`Hardware & Multi-GPU Selection`):**
> * **Selecting a Specific GPU (Multi-GPU Systems):** By default, `backend="torch"` auto-selects `cuda:0` $\rightarrow$ `mps` $\rightarrow$ `cpu`. On workstations with multiple GPUs, explicitly assign a card via `config.device = "cuda:1"` (or launch separate parameter sweeps across cards using `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`).
> * **Apple Silicon (`mps`):** PyTorch's Metal Performance Shaders (`device="mps"`) supports `complex64` (single precision) rather than `complex128`. The solver automatically downcasts tensors to `complex64` on `mps`, which works well for tolerances around `tol=1e-3` to `1e-4`.
> * **Consumer/Laptop GPUs & Precision:** Entry-level and laptop NVIDIA GPUs (such as the T1200) have significantly higher `float32`/`complex64` throughput than `float64`/`complex128`. Datacenter cards (A100/H100) deliver full-rate `complex128` performance.
> * **Avoid `mpa_vectorized` on CPU:** Materializing 3D `(N, num_modes, M)` contraction tensors exceeds CPU L3 cache (`119.4 s` on Torch CPU), whereas on GPU cuBLAS processes the batched 3D tensor in parallel.

---

### 5. Graded-Index Fiber Benchmarks

Evaluates all 6 solvers on GPU (`device="cuda"`, `N = 8192`) using precomputed multimode graded-index fiber dispersion and overlap tensors ($S_{ijkl}$) in two distinct physical regimes.
Before runing simulations store input data (betas and S_tensors) in `./data/` directory. The `*.mat` files can be obtained using https://github.com/wiselabaep/gmmnlse-solver-final.

#### Case A: `OM4_6` — 1550 nm Anomalous Dispersion (6 Modes, $L = 5.0\text{ cm}$, $P_0 = 40\text{ kW}$ Sech)

| Solver | Runtime (s) | vs. `rk4ip_adaptive` | Rel Field Err | Photon Err |
| :--- | :---: | :---: | :---: | :---: |
| **`rk4ip_adaptive`** | 4.635 | 1.00× (ref) | reference | `3.005e-09` |
| **`ssfm_adaptive`** | 3.682 | 1.26× faster | `3.664e-05` | `1.134e-10` |
| **`rk4ip_fixed`** | 25.701 | 5.55× slower | `3.869e-08` | `1.566e-12` |
| **`ssfm`** | 25.634 | 5.53× slower | `5.944e-07` | `1.110e-13` |
| **`mpa`** | 4.595 | 1.01× faster | `5.375e-04` | `8.645e-05` |
| **`mpa_vectorized`** | **2.726** | **1.70× faster** | `5.375e-04` | `8.645e-05` |

#### Case B: `GRIN10` — 1030 nm Normal Dispersion (10 Modes, $L = 2.0\text{ cm}$, $P_0 = 100\text{ kW}$ Gaussian)

| Solver | Runtime (s) | vs. `rk4ip_adaptive` | Rel Field Err | Photon Err |
| :--- | :---: | :---: | :---: | :---: |
| **`rk4ip_adaptive`** | 51.526 | 1.00× (ref) | reference | `5.831e-09` |
| **`ssfm_adaptive`** | 51.525 | 1.00× | `3.851e-06` | `5.090e-09` |
| **`rk4ip_fixed`** | 322.055 | 6.25× slower | `4.732e-08` | `5.833e-09` |
| **`ssfm`** | 322.516 | 6.26× slower | `1.414e-07` | `5.833e-09` |
| **`mpa`** | 43.588 | 1.18× faster | `3.411e-04` | `1.673e-04` |
| **`mpa_vectorized`** | **11.429** | **4.51× faster** | `3.411e-04` | `1.673e-04` |

> **Notes & Tips (`Choosing the Right Solver`):**
> * **Maximum GPU Speed (`mpa_vectorized`):** On GPUs with larger mode counts (`num_modes >= 6`), `mpa_vectorized` is **1.7×–4.5× faster** than adaptive 4th-order solvers because it evaluates all $M$ sub-steps simultaneously in a single cuBLAS tensor contraction and batched 3D FFT. Always set `deltaZ = save_period / M` so macro-steps align with save intervals.
> * **Highest Accuracy & Photon Conservation (`rk4ip_adaptive` / `ssfm_adaptive`):** Both use 4th-order embedded Runge-Kutta error control, achieving **4–5 orders of magnitude tighter photon conservation** (`~10⁻⁹`–`10⁻¹⁰`) than MPA (`~10⁻⁴` at `tol=1e-4`). Use `rk4ip_adaptive` or `ssfm_adaptive` when studying subtle dispersive waves or long-distance soliton dynamics, or tighten `tol=1e-5` / `M=8` when using `mpa_vectorized`.
> * **VRAM Scaling:** `mpa_vectorized` allocates 3D tensors of shape `(N, num_modes, M)`. For very large grids (`N >= 2**15`, `num_modes >= 15`) on GPUs with $\le 4\text{ GB}$ VRAM, reduce `M` (e.g., `M=4`) or use `rk4ip_adaptive` / `ssfm_adaptive`, which only hold 2D `(N, num_modes)` slices in memory.

