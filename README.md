<div align="center">

[![Real-Time SciML Surrogate Banner](banner2.jpg)](https://saeidbahrami.com/AI-CFDLab)

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-AI--CFDLab-0055ff?style=for-the-badge&logo=googlechrome&logoColor=white)](https://saeidbahrami.com/AI-CFDLab)
[![Inference Microservice](https://img.shields.io/badge/FastAPI-PyTorch%20CPU%20Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

*Developed by **Saeid Bahrami Eynolghasi** | Scientific Machine Learning (SciML) & CFD Researcher*

---

### [Launch the Live Browser Interface (AI-CFDLab)](https://saeidbahrami.com/AI-CFDLab)

*Inspect coupled velocity and temperature predictions interactively in your browser without local installation.*

---

</div>

## Repository Scope & Live Evaluation

> You do not need to clone this repository or train locally to test the surrogate. A FastAPI microservice serves the trained **Fourier Neural Operator (FNO-2D)** at **[saeidbahrami.com/AI-CFDLab](https://saeidbahrami.com/AI-CFDLab)**, separate from data generation and training.
>
> This repository contains the 2D thermo-fluid numerical solver, parametric dataset generator, and FNO-2D training pipeline.

---

## 1. Overview

Numerical CFD solvers are accurate but slow for multi-query sweeps and sensitivity studies. This repository pairs a vectorized 2D laminar finite-difference Navier–Stokes/energy solver with a **PyTorch Fourier Neural Operator (FNO-2D)**. After training, the model predicts steady-state velocity ($V_x$, $V_y$) and temperature ($T$) directly from inlet boundary conditions, orders of magnitude faster than the CFD solver.

```text
+--------------------------+     +----------------------------+     +-------------------------------+
|   Parametric CFD Solver  | --> |   PyTorch FNO-2D Pipeline  | --> | FastAPI CPU Cloud Microservice|
| (Pure Vectorized Python) |     |  (Relative L2 Loss, FNO)   |     |    (Live Browser Inference)   |
+--------------------------+     +----------------------------+     +-------------------------------+
```

---

## 2. Physics & Numerical Formulation

A vectorized 2D laminar incompressible CFD solver generates the training data on a uniform $64 \times 64$ grid ($\Delta x = \Delta y = 0.05\,\text{m}$). It solves coupled momentum and heat transport inside a $3.2\,\text{m} \times 3.2\,\text{m}$ enclosure. The domain consists of a left-wall inlet, a right-wall exhaust outlet, and a bottom-mounted isothermal heat source at $37^\circ\text{C}$ ($310.15\,\text{K}$).

### Governing Equations

Fluid motion and heat transport follow the 2D laminar incompressible Navier–Stokes equations coupled with the energy equation under the Boussinesq approximation for buoyancy-driven convection:

**Momentum:**

$$\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla) \mathbf{u} = -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{g}\beta(T - T_{\text{ref}})$$

**Energy:**

$$\frac{\partial T}{\partial t} + \mathbf{u} \cdot \nabla T = \alpha \nabla^2 T$$

**Continuity:**

$$\nabla \cdot \mathbf{u} = 0$$

### Discretization & Stability

* **Advection & Diffusion:** Explicit forward-Euler integration uses 1st-order upwind differencing for convection and 2nd-order central differencing for diffusion. This $64 \times 64$ setup serves as a coarse-grid benchmark stabilized by upwind numerical diffusion rather than turbulence-resolved DNS or LES.
* **Pressure-Velocity Coupling:** Chorin's projection method on a collocated grid with Rhie-Chow face-velocity interpolation to suppress pressure checkerboarding.
* **Boundary Conditions:** No-slip isothermal outer walls ($293.15\,\text{K}$), Dirichlet inlet velocity and temperature, isothermal obstacle source ($310.15\,\text{K}$), and zero-gradient outflow for velocity and temperature ($p = 0$ reference at the outlet).
* **Time-Step Control:** Adaptive time steps enforce both Courant–Friedrichs–Lewy ($\text{CFL} \le 0.45$) and explicit Fourier diffusion stability bounds.

---

## 3. SciML Pipeline

### Parametric Dataset Generation (LHS)

Latin Hypercube Sampling (LHS) (`seed=42`) generates 500 steady-state boundary-condition scenarios spanning:

* **Inlet Velocity ($V_{\text{in}}$):** $0.5\,\text{m/s}$ to $3.0\,\text{m/s}$
* **Inlet Temperature ($T_{\text{in}}$):** $288.15\,\text{K}$ to $303.15\,\text{K}$

Stratified LHS sampling covers each parameter marginal evenly across the operating domain without the clustering gaps of naive random sampling or the scaling cost of dense Cartesian grids.

### FNO-2D Architecture & Training

* **Data Splitting & Input Conditioning:** Before preprocessing, the pipeline shuffles samples (`seed=42`) and splits them 80/10/10 (`400 / 50 / 50`) into train, validation, and held-out test sets. Min-Max scaling uses only the training split (zero data leakage). Normalized inlet values ($V_{\text{in}}, T_{\text{in}} \in [0, 1]$) are broadcast across the $64 \times 64$ grid so boundary signals do not collapse.
* **Model Configuration:** Dense FNO-2D (`neuraloperator==2.0.0`) with $16 \times 16$ Fourier modes and 64 hidden channels (`factorization=None`, `norm=None`) for coupled velocity-temperature prediction.
* **Optimization & Checkpointing:** Training runs for 150 epochs (batch size 16) with Adam ($\text{lr} = 10^{-3}$), cosine annealing ($\eta_{\min} = 10^{-5}$), and relative $L^2$ loss (`LpLoss(d=2, p=2)`). Checkpointing keeps the weights with the lowest validation relative $L^2$ error (`0.04604`).
* **Held-Out Test Performance ($N = 50$, Physical Units):**
  * $V_x$: $\text{RMSE} = 0.0637\thinspace\text{m/s}$ (Mean $\text{Rel-}L^2$: 13.86%)
  * $V_y$: $\text{RMSE} = 0.0703\thinspace\text{m/s}$ (Mean $\text{Rel-}L^2$: 18.61%)
  * $T$: $\text{RMSE} = 0.9800\thinspace\text{K}$ (Mean $\text{Rel-}L^2$: 0.29%)
* **Weight Export:** The training script exports weights as C-contiguous arrays into a pickle-free compressed NumPy archive (`weights_real_v2.npz`) for CPU serving.

---

## 4. Inference Architecture

The companion microservice ([HVAC_Surrogate_Project](https://github.com/Saeid-Bahrami/HVAC_Surrogate_Project)) decouples offline training from browser-facing inference:

1. **Warm-Instance RAM Caching:** FastAPI loads model weights into RAM once during `lifespan` startup to keep active instances warm.
2. **CPU Inference Path:** Inference runs under `@torch.inference_mode()` with vectorized tensor operations and no autograd overhead.
3. **CORS-Enabled API:** An asynchronous `POST /predict` endpoint returns $3 \times 64 \times 64$ field arrays directly to the HTML5 Canvas frontend.

```text
       [ Client / Browser UI ]
                  |
    (POST /predict - Velocity & Temp)
                  |
                  v
       [ FastAPI Microservice ]  <--- Pre-loaded FNO Model in RAM
                  |
    (Inference Output: 3x64x64 Array)
                  |
                  v
       [ Real-Time Field Render ]
```

---

## 5. Repository Structure

```text
github.com/Saeid-Bahrami/
├── SciML-Thermo-Fluid/                             # Solvers, Diagnostics & FNO Pipeline
│   ├── notebooks/                                  # Interactive CFD & SciML notebooks
│   │   ├── phase3_1_autodiff_stretched_grid.ipynb  # 1D AD, stretched grids & PINNs
│   │   └── phase3_2_pinns_to_fno.ipynb             # PINNs to FNO-1D (Burgers benchmark)
│   ├── generate_parametric_cfd.py                  # 2D NS/energy solver & LHS generator
│   ├── train_fno.py                                # PyTorch FNO-2D training & exporter
│   ├── physics_audit.py                            # Continuity & BC residual diagnostics
│   ├── lid_driven_cavity_solver.py                 # 2D cavity solver (Chorin projection)
│   └── README.md                                   # Physics, numerics & training docs
│
└── HVAC_Surrogate_Project/                         # Cloud Inference Microservice
    ├── app.py                                      # FastAPI real-time FNO inference API
    ├── Dockerfile                                  # CPU-optimized container spec
    ├── requirements.txt                            # Pinned runtime dependencies
    ├── weights_real_v2.npz                         # Compressed NumPy weights (no pickle)
    └── README.md                                   # Deployment setup & live web link                           
```

---

<div align="center">
  <h3>Academic Collaborations & Research</h3>
  <p>Open to research collaborations in Computational Fluid Dynamics, Neural Operators, and Scientific Machine Learning.</p>
  <p>
    <a href="https://saeidbahrami.com"><b>CFD Portfolio & Web Lab</b></a>  | 
    <a href="mailto:mail@saeidbahrami.com"><b>Email</b></a>
  </p>
</div>
