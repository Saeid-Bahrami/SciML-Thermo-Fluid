<div align="center">

[![Real-Time SciML Surrogate Banner](banner2.jpg)](https://saeidbahrami.com/AI-CFDLab)

[![Numerical Verification](https://github.com/Saeid-Bahrami/SciML-Thermo-Fluid/actions/workflows/verify.yml/badge.svg)](https://github.com/Saeid-Bahrami/SciML-Thermo-Fluid/actions/workflows/verify.yml)
[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-AI--CFDLab-0055ff?style=for-the-badge&logo=googlechrome&logoColor=white)](https://saeidbahrami.com/AI-CFDLab)
[![Classical CFD Lab](https://img.shields.io/badge/Classical_Solver-CFD_Lab-1f2937?style=for-the-badge&logo=googlechrome&logoColor=white)](https://saeidbahrami.com/cfd-lab)
[![Inference Microservice](https://img.shields.io/badge/FastAPI-PyTorch%20CPU%20Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

*Developed by **Saeid Bahrami Eynolghasi** | Scientific Machine Learning (SciML) & Computational Fluid Dynamics Researcher*

---

### [Launch Live Neural Operator Lab (AI-CFDLab)](https://saeidbahrami.com/AI-CFDLab) | [Launch Live Classical CFD Lab](https://saeidbahrami.com/cfd-lab)

*Evaluate physics-audited neural operator predictions and a verified spectral IMEX Navier-Stokes baseline directly in the browser without local installation.*

---

</div>

## Repository Scope & Reproducible Verification

> This repository provides reproducible Python artifacts for two complementary computational modeling workflows:
>
> 1. **Verified Classical Incompressible CFD Baseline (`lid_driven_cavity_solver.py`):** A staggered MAC-grid Spectral IMEX-AB3 Navier-Stokes solver with 3D-embedded WALE subgrid-scale closure, rotational incremental pressure projection, eigenvalue-based adaptive time stepping, Ghia et al. (1982) centerline benchmarking, and automated `pytest` verification in GitHub Actions.
>
> 2. **2D Buoyancy-Coupled Thermal-Fluid Transport & Physics-Audited Operator Learning (`generate_parametric_cfd.py`, `train_fno.py`, `physics_audit.py`):** A parametric Boussinesq Navier-Stokes/energy dataset generator, a leak-free PyTorch Fourier Neural Operator (FNO-2D) training pipeline for energy-efficient thermal transport systems, and explicit continuity and boundary-condition residual diagnostics.
>
> Live browser inference for the trained FNO-2D surrogate is decoupled into the companion FastAPI microservice ([HVAC_Surrogate_Project](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project)) and served at [**saeidbahrami.com/AI-CFDLab**](https://saeidbahrami.com/AI-CFDLab), while the classical solver runs client-side in WebAssembly at [**saeidbahrami.com/cfd-lab**](https://saeidbahrami.com/cfd-lab).

---

## 1. Classical Benchmark Solver: Spectral IMEX-AB3 & WALE LES

The standalone script `lid_driven_cavity_solver.py` solves the 2D dimensionless incompressible Navier-Stokes equations on $[0, 1]^2$ with a moving top lid ($U_{\text{lid}} = 1$, $\rho = 1$, $\nu = 1 / \text{Re}$, $\text{Re} \in [100, 3200]$) on a staggered Marker-and-Cell (MAC) grid ($u$ on vertical faces, $v$ on horizontal faces, $p$ at cell centers).

### Numerical Formulation

* **IMEX Time Integration & Rotational Incremental Projection:** Constant molecular viscosity is treated implicitly via Crank-Nicolson, removing the explicit parabolic time-step restriction ($\Delta t \propto \Delta x^2 / \nu$), while nonlinear convection and optional spatially varying subgrid stresses are advanced explicitly via exact variable-step Adams-Bashforth (`AB1 -> AB2 -> AB3`):

$$
\left(I - \frac{\nu \Delta t_n}{2} L_u\right) u^{\ast} = u^n + \Delta t_n \left(\hat{N}_u^{n+1/2} - \frac{1}{\rho}\partial_x p^n\right) + \frac{\nu \Delta t_n}{2}\left(L_u u^n + 2 B_{\text{lid}}\right)
$$

$$
\left(I - \frac{\nu \Delta t_n}{2} L_v\right) v^{\ast} = v^n + \Delta t_n \left(\hat{N}_v^{n+1/2} - \frac{1}{\rho}\partial_y p^n\right) + \frac{\nu \Delta t_n}{2} L_v v^n
$$

$$
\nabla_h^2 (\delta p) = \frac{\rho}{\Delta t_n} \nabla_h \cdot \mathbf{u}^{\ast}, \qquad \mathbf{u}^{n+1} = \mathbf{u}^{\ast} - \frac{\Delta t_n}{\rho}\nabla_h (\delta p), \qquad p^{n+1} = p^n + \delta p - \frac{\nu}{2} \nabla_h \cdot \mathbf{u}^{\ast}
$$

Both the Dirichlet viscous Helmholtz systems (with ghost-cell top-lid forcing $B_{\text{lid}} = 2 U_{\text{lid}} / \Delta y^2$) and the homogeneous Neumann pressure Poisson equation are inverted directly via precomputed 1D eigendecompositions (`np.linalg.eigh`), maintaining discrete mass conservation $\lVert \nabla_h \cdot \mathbf{u} \rVert_2 \sim 10^{-16}\text{--}10^{-15}$ without iterative Krylov tolerances or SciPy dependencies.

* **Energy-Conserving Skew-Symmetric Advection & 3D-Embedded WALE LES:** Advection uses a 2nd-order skew-symmetric MAC discretization that preserves discrete kinetic energy under divergence-free velocity fields. For $\text{Re} \ge 1000$ (in `auto` mode) or when `wale` is selected, subgrid-scale stresses use the 3D-embedded WALE operator (Nicoud & Ducros, 1999) with $C_w = 0.325$ and $\Delta = \sqrt{\Delta x \Delta y}$:

$$
\nu_t = (C_w \Delta)^2 \frac{(\lVert S^d \rVert^2)^{3/2}}{(\lVert S \rVert^2)^{5/2} + (\lVert S^d \rVert^2)^{5/4} + 10^{-16}}
$$

Embedding the 2D velocity gradient tensor in $\mathbb{R}^{3 \times 3}$ avoids the 2D Cayley-Hamilton degeneracy while guaranteeing $\nu_t \equiv 0$ in pure linear shear and $\tau_{xy} = 0$ on solid walls without ad-hoc wall damping.

* **Eigenvalue-Based Adaptive Time Stepping & Witness Monitoring:** Time steps $\Delta t_n$ are bounded by a Trias-Lehmkuhl convective/SGS-diffusive spectral-radius estimator mapped onto the AB3 stability envelope ($R_0 = 6/11$, $R_{\pi/2} = 0.723$, $C_s = 0.55$) with smooth growth limiting ($\Delta t_n \le 1.15 \Delta t_{n-1}$). Steady-state convergence requires both global relative velocity change $\lVert \Delta \mathbf{u} \rVert_2 / \lVert \mathbf{u} \rVert_2 \lt \text{tol}$ and window-averaged convergence ($\lt 10^{-3}$) at interior witness points $(0.50, 0.50)$ and $(0.85, 0.15)$.

### Automated Numerical Verification (CI)

Every push and pull request to `main` executes `.github/workflows/verify.yml` on Python 3.11 using lightweight pinned dependencies (`requirements.txt`). The `pytest` suite (`tests/test_cavity_solver.py`) enforces four quantitative invariants:

1. Machine-precision discrete mass conservation ($\lVert \nabla_h \cdot \mathbf{u} \rVert_2 \lt 10^{-13}$) in both DNS and WALE LES regimes.
2. WALE physical consistency ($\nu_t = 0$ identically under pure linear shear, $\tau_{xy} = 0$ on all four solid walls, and finite non-negative $\nu_t$ on vortical flows).
3. Grid-refinement error reduction from $41 \times 41$ to $65 \times 65$ against Ghia, Ghia & Shin (1982).
4. Quantitative Ghia (1982) centerline validation and strict finiteness checks across all post-processed fields (preserving the documented `None` omission of the printed Table II typo at $x = 0.9063$ for $\text{Re} = 400$).

---

## 2. Accuracy vs. Compute Cost Trade-Off

### A. Classical Solver Grid-Refinement Benchmark vs. Ghia, Ghia & Shin (1982)

Measured deterministically via `python lid_driven_cavity_solver.py --benchmark` using default browser-matched step budgets (`tol = 5e-5`, `turbulence = auto`) on **Python 3.13.4, NumPy 2.4.2, Windows 10 (Intel64 Family 6 Model 140 Stepping 1)**:

| Re | Grid | Closure | Steps | $\Delta t$ | $\lVert \nabla_h \cdot \mathbf{u} \rVert_2$ | Ghia $u$ $L_2$ (%) | Ghia $v$ $L_2$ (%) | Ghia Combined $L_2$ (%) | Witness Rel Diff | Converged | Wall Time (s) |
| ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 100 | 41x41 | DNS | 1150 | 9.941e&#8209;03 | 6.24e&#8209;16 | 0.40% | 2.26% | 0.74% | 9.35e&#8209;04 | Yes | 0.385 |
| 100 | 65x65 | DNS | 1700 | 6.213e&#8209;03 | 1.04e&#8209;15 | 0.43% | 2.81% | 0.89% | 8.54e&#8209;04 | Yes | 1.450 |
| 100 | 81x81 | DNS | 2000 | 4.971e&#8209;03 | 1.30e&#8209;15 | 0.44% | 2.76% | 0.88% | 9.27e&#8209;04 | Yes | 1.988 |
| 400 | 41x41 | DNS | 1200 | 9.941e&#8209;03 | 7.20e&#8209;16 | 8.13% | 19.87% | 11.87% | 6.48e&#8209;02 | Budget | 0.353 |
| 400 | 65x65 | DNS | 1800 | 6.213e&#8209;03 | 1.10e&#8209;15 | 8.34% | 18.80% | 11.58% | 4.67e&#8209;02 | Budget | 1.350 |
| 400 | 81x81 | DNS | 2400 | 4.971e&#8209;03 | 1.45e&#8209;15 | 6.95% | 15.40% | 9.55% | 3.16e&#8209;02 | Budget | 2.446 |
| 1000 | 41x41 | WALE LES | 2000 | 9.927e&#8209;03 | 7.10e&#8209;16 | 11.23% | 19.73% | 14.93% | 3.93e&#8209;02 | Budget | 1.033 |
| 1000 | 65x65 | WALE LES | 3000 | 6.212e&#8209;03 | 1.16e&#8209;15 | 10.31% | 15.08% | 12.28% | 3.51e&#8209;02 | Budget | 4.898 |
| 1000 | 81x81 | WALE LES | 4000 | 4.970e&#8209;03 | 1.49e&#8209;15 | 7.69% | 10.99% | 9.05% | 1.88e&#8209;02 | Budget | 8.064 |
| 3200 | 41x41 | WALE LES | 3200 | 9.837e&#8209;03 | 5.59e&#8209;16 | 23.58% | 36.01% | 29.87% | 8.03e&#8209;02 | Budget | 1.701 |
| 3200 | 65x65 | WALE LES | 4800 | 6.190e&#8209;03 | 1.05e&#8209;15 | 17.57% | 24.58% | 21.04% | 1.62e&#8209;02 | Budget | 7.571 |
| 3200 | 81x81 | WALE LES | 6000 | 4.962e&#8209;03 | 1.36e&#8209;15 | 15.75% | 19.73% | 17.66% | 2.60e&#8209;01 | Budget | 18.126 |

**Key Trade-Off Observations:**

* **Exact Conservation Across Scales:** Discrete mass conservation stays at machine precision ($5.59 \times 10^{-16}$ to $1.49 \times 10^{-15}$) across all Reynolds numbers, grids, and closure settings.
* **Grid Resolution vs. Wall-Clock Cost:** Direct 2D spectral matrix multiplies scale as $O(N^3)$ per step while explicit convective time stepping scales $\Delta t \propto N^{-1}$, driving wall time from `0.353 s` (`41x41`, `Re = 400`) up to `18.126 s` (`81x81`, `Re = 3200`) while monotonically reducing Ghia $L_2$ error across all $\text{Re} \ge 400$ cases.
* **Interactive Step Budgets vs. Asymptotic Steady State:** Default step budgets (`1200` to `6000` steps, $t^{\ast} \approx 11\text{--}31$) intentionally match the interactive WebAssembly lab so browser runs remain responsive. At $\text{Re} \ge 400$, reaching full asymptotic steady state requires longer integration horizons ($t^{\ast} \ge 40\text{--}80$), which can be run locally via `--max-steps`. At $\text{Re} = 100$, all three grids converge below `0.9%` combined error; the slight `0.74%` vs. `0.89%` variation reflects the per-step relative increment criterion ($\lVert \Delta \mathbf{u} \rVert_2 / \lVert \mathbf{u} \rVert_2 \lt 5 \times 10^{-5}$) terminating at slightly lower $t^{\ast}$ as $\Delta t$ decreases on finer grids.

### B. Classical PDE Solver vs. FNO-2D Surrogate (Paradigm Cost & Conservation Accounting)

The two pipelines in this repository target distinct 2D PDE benchmarks: an isothermal lid-driven cavity (`lid_driven_cavity_solver.py`, live at [saeidbahrami.com/cfd-lab](https://saeidbahrami.com/cfd-lab)) and a buoyancy-coupled Boussinesq thermal enclosure (`generate_parametric_cfd.py` + `train_fno.py`, live at [saeidbahrami.com/AI-CFDLab](https://saeidbahrami.com/AI-CFDLab)). Rather than claiming a direct wall-clock speedup ratio on a single problem, the table below contrasts their algorithmic cost structures and conservation guarantees across both paradigms:

| Dimension | Classical Spectral IMEX-AB3 Solver (`lid_driven_cavity_solver.py`) | FNO-2D Surrogate (`train_fno.py` + `HVAC_Surrogate_Project`) |
| :--- | :--- | :--- |
| **Offline Upfront Cost** | Zero training cost; precomputes 1D eigendecompositions once per run. | High upfront cost: 500 LHS Boussinesq CFD simulations (`64x64`) + 150-epoch PyTorch FNO-2D training (`16x16` Fourier modes, 64 hidden channels). |
| **Online Per-Query Cost** | Iterative time marching ($O(N^3 \cdot N_{\text{steps}})$); `0.35 s` to `18.13 s` on CPU across `41x41` to `81x81`. | Single deterministic forward pass on CPU (`@torch.inference_mode()`), amortizing offline cost across multi-query parametric sweeps and design optimization. |
| **Discrete Mass Conservation** | Hard algebraic constraint enforced at every step ($\lVert \nabla_h \cdot \mathbf{u} \rVert_2 \sim 10^{-16}\text{--}10^{-15}$). | Unconstrained data-driven prediction; continuity and no-slip residuals are non-zero and explicitly audited post-hoc by `physics_audit.py`. |
| **Accuracy & Generalization** | Convergent PDE discretization across $\text{Re} \in [100, 3200]$ and arbitrary grid resolutions without retraining. | Held-out test accuracy ($N = 50$) within training bounds ($V_{\text{in}} \in [0.5, 3.0]\thinspace\text{m/s}$, $T_{\text{in}} \in [288.15, 303.15]\thinspace\text{K}$): `13.86%` ($V_x$), `18.61%` ($V_y$), `0.29%` ($T$); degrades outside the sampled parameter hull. |

---

## 3. Buoyancy-Coupled Thermal-Fluid Transport & FNO-2D Pipeline

To support multi-query sensitivity analysis and energy-efficient thermal system design, the second workflow couples a vectorized 2D laminar Boussinesq Navier-Stokes/energy solver (`generate_parametric_cfd.py`) with a dense PyTorch Fourier Neural Operator (`train_fno.py`) and explicit physical residual auditing (`physics_audit.py`).

```text
+--------------------------+     +----------------------------+     +-------------------------------+
|   Parametric CFD Solver  | --> |   PyTorch FNO-2D Pipeline  | --> | FastAPI CPU Cloud Microservice|
| (2D Boussinesq + LHS)    |     |  (Relative L2 Loss, FNO)   |     |  (HVAC_Surrogate_Project)     |
+--------------------------+     +----------------------------+     +-------------------------------+
```

### Governing Equations (2D Laminar Boussinesq Enclosure)

On a uniform $64 \times 64$ domain ($\Delta x = \Delta y = 0.05\thinspace\text{m}$, $3.2\thinspace\text{m} \times 3.2\thinspace\text{m}$) with a left-wall Dirichlet inlet, right-wall exhaust outlet, and an isothermal bottom heat source ($310.15\thinspace\text{K}$):

$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla) \mathbf{u} = -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{g}\beta(T - T_{\text{ref}})
$$

$$
\frac{\partial T}{\partial t} + \mathbf{u} \cdot \nabla T = \alpha \nabla^2 T, \qquad \nabla \cdot \mathbf{u} = 0
$$

* **Discretization:** Explicit forward-Euler integration with 1st-order upwind advection, 2nd-order central diffusion, Chorin projection with Rhie-Chow face interpolation on a collocated grid, and adaptive CFL ($\le 0.45$) / Fourier stability bounds. This $64 \times 64$ setup provides a tractable coarse-grid benchmark for parametric operator learning rather than turbulence-resolved DNS.
* **Parametric Sampling & Leak-Free Training:** Latin Hypercube Sampling (`seed=42`) generates 500 scenarios over $V_{\text{in}} \in [0.5, 3.0]\thinspace\text{m/s}$ and $T_{\text{in}} \in [288.15, 303.15]\thinspace\text{K}$. Data is deterministically split 80/10/10 (`400 / 50 / 50`) prior to fitting Min-Max scaling bounds strictly on the training split. Normalized inlet scalars are broadcast across the $64 \times 64$ grid into a dense FNO-2D (`neuraloperator==2.0.0`, `16x16` modes, `64` hidden channels, `factorization=None`, `norm=None`) trained for 150 epochs with Adam ($\text{lr} = 10^{-3}$), cosine annealing ($\eta_{\min} = 10^{-5}$), and `LpLoss(d=2, p=2)`.
* **Held-Out Test Metrics ($N = 50$, Physical Units; Best Val $\text{Rel-}L^2 = 0.04604$):**
  * $V_x$: $\text{RMSE} = 0.0637\thinspace\text{m/s}$ (Mean $\text{Rel-}L^2$: `13.86%`)
  * $V_y$: $\text{RMSE} = 0.0703\thinspace\text{m/s}$ (Mean $\text{Rel-}L^2$: `18.61%`)
  * $T$: $\text{RMSE} = 0.9800\thinspace\text{K}$ (Mean $\text{Rel-}L^2$: `0.29%`)
* **Physics Consistency Audit & Portable Export:** Model weights export as C-contiguous arrays to a pickle-free archive (`weights_real_v2.npz`) served by the companion FastAPI microservice ([HVAC_Surrogate_Project](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project)), which returns raw physical `(Vx, Vy, T)` predictions. Post-hoc physical verification is implemented in `physics_audit.py` (and mirrored in the browser lab), quantifying interior 2nd-order central-difference continuity residuals (RMS, normalized RMS, max across 3,726 valid interior fluid cells) and outer solid-wall no-slip RMS (236 wall cells).

---

## 4. Interactive SciML Notebooks

The `notebooks/` directory contains self-contained Jupyter notebooks documenting the mathematical progression from classical discretization to neural operators:

* `phase3_1_autodiff_stretched_grid.ipynb`: 1D automatic differentiation, non-uniform stretched grids, and Physics-Informed Neural Networks (PINNs).
* `phase3_2_pinns_to_fno.ipynb`: Transition from point-wise PINNs to resolution-invariant 1D Fourier Neural Operators on the viscous Burgers benchmark.

---

## 5. Quickstart & Local Verification

```bash
# 1. Install lightweight solver and verification dependencies (no PyTorch required)
pip install -r requirements.txt

# 2. Run automated numerical verification invariants
pytest -v tests/test_cavity_solver.py

# 3. Run a single cavity simulation with Ghia (1982) diagnostics
python lid_driven_cavity_solver.py --re 400 --grid 65 --turbulence auto

# 4. Reproduce the full 41x41 / 65x65 / 81x81 Ghia (1982) benchmark table
python lid_driven_cavity_solver.py --benchmark

# Optional: Install full PyTorch / neuraloperator dependencies for offline FNO-2D training
pip install -r requirements-train.txt
```

---

## 6. Repository Structure

```text
SciML-Thermo-Fluid/
├── .github/
│   └── workflows/
│       └── verify.yml                              # GitHub Actions CI (pytest invariants + CLI smoke)
├── tests/
│   └── test_cavity_solver.py                       # Automated mass, WALE, refinement & Ghia 1982 tests
├── notebooks/
│   ├── phase3_1_autodiff_stretched_grid.ipynb      # 1D AD, stretched grids & PINNs
│   └── phase3_2_pinns_to_fno.ipynb                 # PINNs to FNO-1D (Burgers benchmark)
├── lid_driven_cavity_solver.py                     # Spectral IMEX-AB3, WALE LES & Ghia 1982 benchmark
├── generate_parametric_cfd.py                      # 2D Boussinesq NS/energy solver & LHS generator
├── train_fno.py                                    # PyTorch FNO-2D training & pickle-free exporter
├── physics_audit.py                                # Continuity & wall no-slip residual diagnostics
├── requirements.txt                                # Pinned lightweight solver & CI dependencies
├── requirements-train.txt                          # Pinned offline PyTorch/FNO-2D training dependencies
└── README.md                                       # Formulation, verification & trade-off analysis
```

*Cloud inference serving is maintained separately in [HVAC_Surrogate_Project](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project).*

---

<div align="center">
  <h3>Academic Collaborations & Research</h3>
  <p>Open to research collaborations in Scientific Machine Learning, Neural Operators, Computational Fluid Dynamics, and Sustainable Thermal Systems.</p>
  <p>
    <a href="https://saeidbahrami.com"><b>CFD Portfolio & Web Lab</b></a> &nbsp;|&nbsp;
    <a href="mailto:mail@saeidbahrami.com"><b>Email</b></a>
  </p>
</div>
