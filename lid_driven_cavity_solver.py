"""
2D incompressible lid-driven cavity solver on a staggered MAC grid.

Solves the dimensionless Navier-Stokes equations on [0, 1]^2 using Crank-Nicolson
implicit molecular diffusion (direct 1D spectral eigendecompositions), variable-step
Adams-Bashforth (AB1/AB2/AB3) for skew-symmetric advection and optional 3D-embedded
WALE subgrid-scale stresses, rotational incremental pressure projection,
Trias-Lehmkuhl eigenvalue-based adaptive time stepping, witness-point convergence
monitoring, and quantitative centerline validation against Ghia, Ghia & Shin (1982).
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from typing import Sequence

import numpy as np


# Tabulated centerline profiles from Ghia, Ghia & Shin (J. Comput. Phys. 48, 1982).
# For Re = 400, the printed Table II entry at x = 0.9063 (-0.23827) is a known
# typographical outlier and is omitted (None) from L2 error evaluation.
GHIA_1982: dict[str, object] = {
    "y": (
        0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531,
        0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0000,
    ),
    "x": (
        0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344,
        0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000,
    ),
    "u": {
        100: (
            0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090,
            -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.00000,
        ),
        400: (
            0.00000, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726, -0.17119,
            -0.11477, 0.02135, 0.16256, 0.29093, 0.55892, 0.61756, 0.68439, 0.75837, 1.00000,
        ),
        1000: (
            0.00000, -0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805, -0.10648,
            -0.06080, 0.05702, 0.18719, 0.33304, 0.46604, 0.51117, 0.57492, 0.65928, 1.00000,
        ),
        3200: (
            0.00000, -0.32407, -0.35344, -0.37827, -0.41933, -0.34323, -0.24427, -0.086636,
            -0.04272, 0.07156, 0.19791, 0.34682, 0.46101, 0.46547, 0.48296, 0.53236, 1.00000,
        ),
    },
    "v": {
        100: (
            0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527,
            0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.00000,
        ),
        400: (
            0.00000, 0.18360, 0.19713, 0.20920, 0.22965, 0.28124, 0.30203, 0.30174,
            0.05186, -0.38598, -0.44993, None, -0.22847, -0.19254, -0.15663, -0.12146, 0.00000,
        ),
        1000: (
            0.00000, 0.27485, 0.29012, 0.30353, 0.32627, 0.37095, 0.33075, 0.32235,
            0.02526, -0.31966, -0.42665, -0.51550, -0.39188, -0.33714, -0.27669, -0.21388, 0.00000,
        ),
        3200: (
            0.00000, 0.39560, 0.40917, 0.41906, 0.42768, 0.37119, 0.29030, 0.28188,
            0.00999, -0.31184, -0.37401, -0.44307, -0.54053, -0.52357, -0.47425, -0.39017, 0.00000,
        ),
    },
}


def _laplacian_1d_neumann(n: int, h: float) -> np.ndarray:
    """1D cell-centered Laplacian with homogeneous Neumann boundary conditions."""
    diag = np.full(n, -2.0, dtype=np.float64)
    diag[0] = -1.0
    diag[-1] = -1.0
    off = np.ones(n - 1, dtype=np.float64)
    return (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / (h * h)


def _laplacian_1d_dirichlet_face(m: int, h: float) -> np.ndarray:
    """1D face-centered Laplacian for interior faces with zero wall Dirichlet BCs."""
    diag = np.full(m, -2.0, dtype=np.float64)
    off = np.ones(m - 1, dtype=np.float64)
    return (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / (h * h)


def _laplacian_1d_dirichlet_cell(n: int, h: float) -> np.ndarray:
    """1D half-cell-offset Laplacian for ghost-cell Dirichlet walls (u_g = 2*U_w - u_0)."""
    diag = np.full(n, -2.0, dtype=np.float64)
    diag[0] = -3.0
    diag[-1] = -3.0
    off = np.ones(n - 1, dtype=np.float64)
    return (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / (h * h)


class LidDrivenCavitySolver:
    """
    2D incompressible Navier-Stokes solver on a MAC staggered grid.

    Time integration combines Crank-Nicolson implicit molecular diffusion
    (solved directly via 1D spectral eigendecompositions) with variable-step
    Adams-Bashforth (AB1/AB2/AB3) for skew-symmetric convection and optional
    WALE subgrid-scale stresses, coupled to rotational incremental pressure
    projection and eigenvalue-based adaptive time stepping.
    """

    def __init__(
        self,
        reynolds: float = 400.0,
        nx: int = 41,
        ny: int = 41,
        max_steps: int = 1200,
        tol: float = 5e-5,
        turbulence_mode: str = "auto",
    ) -> None:
        re = float(reynolds)
        if not (100.0 <= re <= 3200.0):
            raise ValueError("Reynolds number must lie within [100, 3200].")

        self.reynolds = re
        self.nx = int(nx)
        self.ny = int(ny)
        self.ncx = self.nx - 1
        self.ncy = self.ny - 1

        self.lx = 1.0
        self.ly = 1.0
        self.dx = self.lx / self.ncx
        self.dy = self.ly / self.ncy
        self.u_lid = 1.0
        self.rho = 1.0
        self.nu = 1.0 / self.reynolds

        mode = str(turbulence_mode).strip().lower()
        if mode not in ("auto", "wale", "dns"):
            mode = "auto"
        self.turbulence_mode = mode
        self.use_wale = (mode == "wale") or (mode == "auto" and self.reynolds >= 1000.0)
        self.cw_wale = 0.325
        self.delta_les = float(np.sqrt(self.dx * self.dy))

        self.max_steps = int(max_steps)
        self.tol = float(tol)
        self.min_steady_time = 6.0 if re <= 400.0 else (12.0 if re <= 1000.0 else 20.0)

        # MAC staggered state fields: u (ncy, ncx+1), v (ncy+1, ncx), p (ncy, ncx)
        self.u = np.zeros((self.ncy, self.ncx + 1), dtype=np.float64)
        self.v = np.zeros((self.ncy + 1, self.ncx), dtype=np.float64)
        self.p = np.zeros((self.ncy, self.ncx), dtype=np.float64)

        # Direct 2D Neumann eigendecomposition for pressure Poisson projection
        lam_py, self.vec_py = np.linalg.eigh(_laplacian_1d_neumann(self.ncy, self.dy))
        lam_px, self.vec_px = np.linalg.eigh(_laplacian_1d_neumann(self.ncx, self.dx))
        denom_p = lam_py[:, None] + lam_px[None, :]
        self.inv_denom_p = np.zeros_like(denom_p)
        nz = np.abs(denom_p) > 1e-12
        self.inv_denom_p[nz] = 1.0 / denom_p[nz]

        # Direct 2D Dirichlet eigendecompositions for implicit viscous Helmholtz solves
        lam_uy, self.vec_uy = np.linalg.eigh(_laplacian_1d_dirichlet_cell(self.ncy, self.dy))
        lam_ux, self.vec_ux = np.linalg.eigh(_laplacian_1d_dirichlet_face(self.ncx - 1, self.dx))
        self.lam_u = lam_uy[:, None] + lam_ux[None, :]

        lam_vy, self.vec_vy = np.linalg.eigh(_laplacian_1d_dirichlet_face(self.ncy - 1, self.dy))
        lam_vx, self.vec_vx = np.linalg.eigh(_laplacian_1d_dirichlet_cell(self.ncx, self.dx))
        self.lam_v = lam_vy[:, None] + lam_vx[None, :]

        # Ghost-cell top-lid Dirichlet forcing vector: 2 * U_lid / dy^2 on the top row
        self.b_lid = np.zeros((self.ncy, self.ncx - 1), dtype=np.float64)
        self.b_lid[-1, :] = 2.0 * self.u_lid / (self.dy * self.dy)

        # Multi-step history buffers for variable-step Adams-Bashforth (AB1/AB2/AB3)
        self.nu_hist: list[np.ndarray] = []
        self.nv_hist: list[np.ndarray] = []
        self.dt_hist: list[float] = []

        # Witness-point convergence monitoring at (0.50, 0.50) and (0.85, 0.15)
        self.w1_idx = (self.ncy // 2, self.ncx // 2)
        self.w2_idx = (
            min(self.ncy - 1, max(0, int(round(0.15 * self.ncy - 0.5)))),
            min(self.ncx - 1, max(0, int(round(0.85 * self.ncx - 0.5)))),
        )
        self.witness_window = 50
        self.witness_acc = np.zeros(2, dtype=np.float64)
        self.witness_prev = np.zeros(2, dtype=np.float64)
        self.witness_count = 0
        self.witness_intervals = 0
        self.witness_rel_diff = 1.0
        self.witness_times: list[float] = []
        self.witness_w1: list[float] = []
        self.witness_w2: list[float] = []

        self.nu_t_max = 0.0
        self.step_count = 0
        self.sim_time = 0.0
        self.last_dt = self.compute_time_step()
        self.rel_change = 1.0
        self.converged = False

    def _pad_u_y(self, u: np.ndarray) -> np.ndarray:
        """Pad u in y with ghost rows enforcing u = 0 at y = 0 and u = U_lid at y = 1."""
        u_pad = np.empty((self.ncy + 2, self.ncx + 1), dtype=np.float64)
        u_pad[1:-1, :] = u
        u_pad[0, :] = -u[0, :]
        u_pad[-1, :] = 2.0 * self.u_lid - u[-1, :]
        return u_pad

    def _pad_v_x(self, v: np.ndarray) -> np.ndarray:
        """Pad v in x with ghost columns enforcing v = 0 at x = 0 and x = 1."""
        v_pad = np.empty((self.ncy + 1, self.ncx + 2), dtype=np.float64)
        v_pad[:, 1:-1] = v
        v_pad[:, 0] = -v[:, 0]
        v_pad[:, -1] = -v[:, -1]
        return v_pad

    def _convection_skew(
        self, u: np.ndarray, v: np.ndarray, u_pad: np.ndarray, v_pad: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Energy-conserving 2nd-order skew-symmetric advection on MAC faces."""
        dx, dy = self.dx, self.dy

        u_e_half = 0.5 * (u[:, 1:-1] + u[:, 2:])
        u_w_half = 0.5 * (u[:, :-2] + u[:, 1:-1])
        v_n_at_u = 0.5 * (v[1:, :-1] + v[1:, 1:])
        v_s_at_u = 0.5 * (v[:-1, :-1] + v[:-1, 1:])
        conv_u = (
            (u_e_half * u[:, 2:] - u_w_half * u[:, :-2]) / (2.0 * dx)
            + (v_n_at_u * u_pad[2:, 1:-1] - v_s_at_u * u_pad[:-2, 1:-1]) / (2.0 * dy)
        )

        v_n_half = 0.5 * (v[1:-1, :] + v[2:, :])
        v_s_half = 0.5 * (v[:-2, :] + v[1:-1, :])
        u_e_at_v = 0.5 * (u[:-1, 1:] + u[1:, 1:])
        u_w_at_v = 0.5 * (u[:-1, :-1] + u[1:, :-1])
        conv_v = (
            (u_e_at_v * v_pad[1:-1, 2:] - u_w_at_v * v_pad[1:-1, :-2]) / (2.0 * dx)
            + (v_n_half * v[2:, :] - v_s_half * v[:-2, :]) / (2.0 * dy)
        )
        return conv_u, conv_v

    def _wale_sgs_diffusion(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute 3D-embedded WALE eddy viscosity and conservative SGS stress divergence."""
        dx, dy = self.dx, self.dy

        dudx = (u[:, 1:] - u[:, :-1]) / dx
        dvdy = (v[1:, :] - v[:-1, :]) / dy

        u_cc = 0.5 * (u[:, :-1] + u[:, 1:])
        u_cc_pad = np.empty((self.ncy + 2, self.ncx), dtype=np.float64)
        u_cc_pad[1:-1, :] = u_cc
        u_cc_pad[0, :] = -u_cc[0, :]
        u_cc_pad[-1, :] = 2.0 * self.u_lid - u_cc[-1, :]
        dudy = (u_cc_pad[2:, :] - u_cc_pad[:-2, :]) / (2.0 * dy)

        v_cc = 0.5 * (v[:-1, :] + v[1:, :])
        v_cc_pad = np.empty((self.ncy, self.ncx + 2), dtype=np.float64)
        v_cc_pad[:, 1:-1] = v_cc
        v_cc_pad[:, 0] = -v_cc[:, 0]
        v_cc_pad[:, -1] = -v_cc[:, -1]
        dvdx = (v_cc_pad[:, 2:] - v_cc_pad[:, :-2]) / (2.0 * dx)

        # 3D-embedded trace-free square of the velocity gradient tensor (Nicoud & Ducros, 1999)
        g2_11 = dudx * dudx + dudy * dvdx
        g2_22 = dudy * dvdx + dvdy * dvdy
        g2_12 = dudy * (dudx + dvdy)
        g2_21 = dvdx * (dudx + dvdy)
        tr3 = (g2_11 + g2_22) / 3.0

        sd_sq = (
            (g2_11 - tr3) ** 2
            + (g2_22 - tr3) ** 2
            + tr3 * tr3
            + 0.5 * (g2_12 + g2_21) ** 2
        )
        s_sq = dudx * dudx + dvdy * dvdy + 0.5 * (dudy + dvdx) ** 2

        ls_sq = (self.cw_wale * self.delta_les) ** 2
        nu_t = ls_sq * np.power(sd_sq, 1.5) / (np.power(s_sq, 2.5) + np.power(sd_sq, 1.25) + 1e-16)
        self.nu_t_max = float(np.max(nu_t))

        tau_xx = 2.0 * nu_t * dudx
        tau_yy = 2.0 * nu_t * dvdy

        # Nodal shear stress vanishes identically on solid walls
        tau_xy = np.zeros((self.ncy + 1, self.ncx + 1), dtype=np.float64)
        nu_t_node = 0.25 * (nu_t[:-1, :-1] + nu_t[:-1, 1:] + nu_t[1:, :-1] + nu_t[1:, 1:])
        dudy_node = (u[1:, 1:-1] - u[:-1, 1:-1]) / dy
        dvdx_node = (v[1:-1, 1:] - v[1:-1, :-1]) / dx
        tau_xy[1:-1, 1:-1] = nu_t_node * (dudy_node + dvdx_node)

        sgs_u = (tau_xx[:, 1:] - tau_xx[:, :-1]) / dx + (tau_xy[1:, 1:-1] - tau_xy[:-1, 1:-1]) / dy
        sgs_v = (tau_xy[1:-1, 1:] - tau_xy[1:-1, :-1]) / dx + (tau_yy[1:, :] - tau_yy[:-1, :]) / dy
        return sgs_u, sgs_v

    def compute_time_step(self) -> float:
        """Eigenvalue-based adaptive dt matched to the IMEX AB3 stability envelope."""
        dx, dy = self.dx, self.dy
        u_c = 0.5 * (self.u[:, :-1] + self.u[:, 1:])
        v_c = 0.5 * (self.v[:-1, :] + self.v[1:, :])

        r_conv = max(float(np.max(np.abs(u_c) / dx + np.abs(v_c) / dy)), self.u_lid / dx)
        r_diff = 4.0 * self.nu_t_max * (1.0 / (dx * dx) + 1.0 / (dy * dy))

        phi = 0.5 * np.pi - float(np.arctan2(r_diff, max(r_conv, 1e-15)))
        r0 = 6.0 / 11.0
        r_half = 0.723
        c_safe = 0.55
        t_opt = c_safe * (r0 * r_half) / float(
            np.sqrt((r_half * np.cos(phi)) ** 2 + (r0 * np.sin(phi)) ** 2)
        )
        dt = t_opt / float(np.sqrt(r_diff * r_diff + r_conv * r_conv))

        if self.step_count < 2:
            dt = min(dt, 0.25 * min(dx, dy) / self.u_lid)
        else:
            dt = min(dt, 1.15 * self.last_dt)

        dt = float(min(dt, 0.05))
        if not np.isfinite(dt) or dt <= 0.0:
            raise RuntimeError("Adaptive time-step estimator encountered a non-finite state.")
        return dt

    def _ab_weights(self, dt: float) -> tuple[float, float, float]:
        """Exact variable-step Adams-Bashforth weights (AB1 -> AB2 -> AB3)."""
        n_hist = len(self.nu_hist)
        if n_hist == 1:
            return 1.0, 0.0, 0.0
        if n_hist == 2:
            r = dt / self.dt_hist[-1]
            return 1.0 + 0.5 * r, -0.5 * r, 0.0
        h0 = dt
        h1 = self.dt_hist[-1]
        h2 = self.dt_hist[-2]
        h12 = h1 + h2
        a1 = 1.0 + h0 * (2.0 * h0 + 6.0 * h1 + 3.0 * h2) / (6.0 * h1 * h12)
        a2 = -h0 * (2.0 * h0 + 3.0 * h1 + 3.0 * h2) / (6.0 * h1 * h2)
        a3 = h0 * (2.0 * h0 + 3.0 * h1) / (6.0 * h2 * h12)
        return a1, a2, a3

    def _solve_pressure_poisson(self, rhs: np.ndarray) -> np.ndarray:
        """Direct spectral solve for the 2D discrete Neumann Poisson equation."""
        rhs_hat = (self.vec_py.T @ rhs) @ self.vec_px
        return (self.vec_py @ (rhs_hat * self.inv_denom_p)) @ self.vec_px.T

    def _solve_helmholtz_u(self, rhs: np.ndarray, dt: float) -> np.ndarray:
        """Direct spectral solve for (I - 0.5 * nu * dt * L_u) u* = rhs."""
        denom = 1.0 - 0.5 * self.nu * dt * self.lam_u
        rhs_hat = (self.vec_uy.T @ rhs) @ self.vec_ux
        return (self.vec_uy @ (rhs_hat / denom)) @ self.vec_ux.T

    def _solve_helmholtz_v(self, rhs: np.ndarray, dt: float) -> np.ndarray:
        """Direct spectral solve for (I - 0.5 * nu * dt * L_v) v* = rhs."""
        denom = 1.0 - 0.5 * self.nu * dt * self.lam_v
        rhs_hat = (self.vec_vy.T @ rhs) @ self.vec_vx
        return (self.vec_vy @ (rhs_hat / denom)) @ self.vec_vx.T

    def _update_witness_points(self) -> None:
        """Track window-averaged speeds at two interior witness points."""
        u_c = 0.5 * (self.u[:, :-1] + self.u[:, 1:])
        v_c = 0.5 * (self.v[:-1, :] + self.v[1:, :])
        s1 = float(np.hypot(u_c[self.w1_idx], v_c[self.w1_idx]))
        s2 = float(np.hypot(u_c[self.w2_idx], v_c[self.w2_idx]))

        self.witness_acc[0] += s1
        self.witness_acc[1] += s2
        self.witness_count += 1

        if self.witness_count >= self.witness_window:
            avg = self.witness_acc / float(self.witness_window)
            self.witness_times.append(self.sim_time)
            self.witness_w1.append(float(avg[0]))
            self.witness_w2.append(float(avg[1]))

            if self.witness_intervals >= 1:
                denom = avg + self.witness_prev + 1e-12
                rel = np.abs(2.0 * (avg - self.witness_prev) / denom)
                self.witness_rel_diff = float(np.max(rel))

            self.witness_prev = avg
            self.witness_acc[:] = 0.0
            self.witness_count = 0
            self.witness_intervals += 1

    def step_once(self) -> float:
        """Advance velocity and pressure by one IMEX incremental fractional step."""
        dx, dy, nu, rho = self.dx, self.dy, self.nu, self.rho
        u_prev = self.u
        v_prev = self.v

        u_pad = self._pad_u_y(u_prev)
        v_pad = self._pad_v_x(v_prev)

        # Explicit nonlinear convection and optional WALE subgrid-scale diffusion
        conv_u, conv_v = self._convection_skew(u_prev, v_prev, u_pad, v_pad)
        if self.use_wale:
            sgs_u, sgs_v = self._wale_sgs_diffusion(u_prev, v_prev)
            n_u = -conv_u + sgs_u
            n_v = -conv_v + sgs_v
        else:
            self.nu_t_max = 0.0
            n_u = -conv_u
            n_v = -conv_v

        dt = self.compute_time_step()

        self.nu_hist.append(n_u)
        self.nv_hist.append(n_v)
        if len(self.nu_hist) > 3:
            self.nu_hist.pop(0)
            self.nv_hist.pop(0)

        a1, a2, a3 = self._ab_weights(dt)
        if len(self.nu_hist) == 1:
            n_hat_u = a1 * self.nu_hist[-1]
            n_hat_v = a1 * self.nv_hist[-1]
        elif len(self.nu_hist) == 2:
            n_hat_u = a1 * self.nu_hist[-1] + a2 * self.nu_hist[-2]
            n_hat_v = a1 * self.nv_hist[-1] + a2 * self.nv_hist[-2]
        else:
            n_hat_u = a1 * self.nu_hist[-1] + a2 * self.nu_hist[-2] + a3 * self.nu_hist[-3]
            n_hat_v = a1 * self.nv_hist[-1] + a2 * self.nv_hist[-2] + a3 * self.nv_hist[-3]

        # Implicit Crank-Nicolson viscous Helmholtz predictor with incremental pressure gradient
        u_int = u_prev[:, 1:-1]
        lap_u_n = (
            (u_prev[:, 2:] - 2.0 * u_int + u_prev[:, :-2]) / (dx * dx)
            + (u_pad[2:, 1:-1] - 2.0 * u_int + u_pad[:-2, 1:-1]) / (dy * dy)
        )
        grad_px = (self.p[:, 1:] - self.p[:, :-1]) / dx
        rhs_u = u_int + dt * (n_hat_u - grad_px / rho) + 0.5 * nu * dt * (lap_u_n + self.b_lid)

        u_star = np.zeros_like(u_prev)
        u_star[:, 1:-1] = self._solve_helmholtz_u(rhs_u, dt)

        v_int = v_prev[1:-1, :]
        lap_v_n = (
            (v_pad[1:-1, 2:] - 2.0 * v_int + v_pad[1:-1, :-2]) / (dx * dx)
            + (v_prev[2:, :] - 2.0 * v_int + v_prev[:-2, :]) / (dy * dy)
        )
        grad_py = (self.p[1:, :] - self.p[:-1, :]) / dy
        rhs_v = v_int + dt * (n_hat_v - grad_py / rho) + 0.5 * nu * dt * lap_v_n

        v_star = np.zeros_like(v_prev)
        v_star[1:-1, :] = self._solve_helmholtz_v(rhs_v, dt)

        # Direct spectral pressure-increment solve and rotational pressure update
        div_star = (u_star[:, 1:] - u_star[:, :-1]) / dx + (v_star[1:, :] - v_star[:-1, :]) / dy
        dp = self._solve_pressure_poisson((rho / dt) * div_star)

        u_new = u_star.copy()
        v_new = v_star.copy()
        u_new[:, 1:-1] -= (dt / rho) * (dp[:, 1:] - dp[:, :-1]) / dx
        v_new[1:-1, :] -= (dt / rho) * (dp[1:, :] - dp[:-1, :]) / dy

        u_new[:, 0] = 0.0
        u_new[:, -1] = 0.0
        v_new[0, :] = 0.0
        v_new[-1, :] = 0.0

        self.p = self.p + dp - 0.5 * nu * div_star
        self.p -= float(np.mean(self.p))

        if not (np.all(np.isfinite(u_new)) and np.all(np.isfinite(v_new)) and np.all(np.isfinite(self.p))):
            raise RuntimeError("Numerical divergence detected: non-finite state encountered.")

        du = u_new - u_prev
        dv = v_new - v_prev
        norm_new = float(np.sqrt(np.sum(u_new * u_new) + np.sum(v_new * v_new)))
        self.rel_change = float(np.sqrt(np.sum(du * du) + np.sum(dv * dv)) / max(norm_new, 1e-12))

        self.u = u_new
        self.v = v_new
        self.dt_hist.append(dt)
        if len(self.dt_hist) > 3:
            self.dt_hist.pop(0)
        self.last_dt = dt
        self.step_count += 1
        self.sim_time += dt

        self._update_witness_points()

        if (
            self.sim_time >= self.min_steady_time
            and self.rel_change < self.tol
            and (self.witness_intervals < 2 or self.witness_rel_diff < 1e-3)
        ):
            self.converged = True

        return dt

    def step_chunk(self, num_steps: int = 40) -> dict:
        """Advance a bounded batch of steps for cooperative browser execution."""
        for _ in range(int(num_steps)):
            if self.converged or self.step_count >= self.max_steps:
                break
            self.step_once()

        done = self.converged or (self.step_count >= self.max_steps)
        progress = 1.0 if done else min(0.99, self.step_count / float(self.max_steps))
        return {
            "step": self.step_count,
            "max_steps": self.max_steps,
            "sim_time": self.sim_time,
            "dt": self.last_dt,
            "rel_change": self.rel_change,
            "witness_rel_diff": self.witness_rel_diff,
            "nu_t_max": self.nu_t_max,
            "progress": progress,
            "done": done,
            "converged": self.converged,
        }

    def compute_divergence_l2(self) -> float:
        """Discrete L2 norm of velocity divergence ||div(u)||_2 over [0, 1]^2."""
        div = (self.u[:, 1:] - self.u[:, :-1]) / self.dx + (self.v[1:, :] - self.v[:-1, :]) / self.dy
        return float(np.sqrt(np.sum(div * div) * self.dx * self.dy))

    def get_results(self) -> dict:
        """Interpolate fields to the nodal grid and compute vortex diagnostics."""
        u_node = np.zeros((self.ny, self.nx), dtype=np.float64)
        u_node[1:-1, :] = 0.5 * (self.u[:-1, :] + self.u[1:, :])
        u_node[-1, 1:-1] = self.u_lid

        v_node = np.zeros((self.ny, self.nx), dtype=np.float64)
        v_node[:, 1:-1] = 0.5 * (self.v[:, :-1] + self.v[:, 1:])

        vel_mag = np.sqrt(u_node * u_node + v_node * v_node)

        psi = np.zeros((self.ny, self.nx), dtype=np.float64)
        psi[1:, :] = np.cumsum(self.u * self.dy, axis=0)
        psi[-1, :] = 0.0

        # Velocity gradient invariants: vorticity and Q-criterion = 0.5 * (||Omega||^2 - ||S||^2)
        du_dy, du_dx = np.gradient(u_node, self.dy, self.dx, edge_order=2)
        dv_dy, dv_dx = np.gradient(v_node, self.dy, self.dx, edge_order=2)
        omega_z = dv_dx - du_dy

        s12 = 0.5 * (du_dy + dv_dx)
        w12 = 0.5 * (du_dy - dv_dx)
        norm_omega_sq = 2.0 * (w12 * w12)
        norm_strain_sq = du_dx * du_dx + dv_dy * dv_dy + 2.0 * (s12 * s12)
        q_crit = 0.5 * (norm_omega_sq - norm_strain_sq)

        # Cell-to-node pressure interpolation with zero-mean normalization
        p_pad = np.pad(self.p, ((1, 1), (1, 1)), mode="edge")
        p_node = 0.25 * (p_pad[:-1, :-1] + p_pad[:-1, 1:] + p_pad[1:, :-1] + p_pad[1:, 1:])
        p_node -= float(np.mean(p_node))

        mid_x = self.nx // 2
        mid_y = self.ny // 2
        u_center_y = u_node[:, mid_x]
        v_center_x = v_node[mid_y, :]

        div_l2 = self.compute_divergence_l2()
        is_finite = bool(
            np.all(np.isfinite(vel_mag))
            and np.all(np.isfinite(psi))
            and np.all(np.isfinite(omega_z))
            and np.all(np.isfinite(q_crit))
            and np.all(np.isfinite(p_node))
            and np.isfinite(div_l2)
        )

        return {
            "reynolds": self.reynolds,
            "nx": self.nx,
            "ny": self.ny,
            "use_wale": self.use_wale,
            "turbulence_mode": self.turbulence_mode,
            "vel_mag": vel_mag.tolist(),
            "psi": psi.tolist(),
            "omega_z": omega_z.tolist(),
            "q_crit": q_crit.tolist(),
            "p_node": p_node.tolist(),
            "u_center_y": u_center_y.tolist(),
            "v_center_x": v_center_x.tolist(),
            "div_l2": div_l2,
            "dt": self.last_dt,
            "steps": self.step_count,
            "sim_time": self.sim_time,
            "rel_change": self.rel_change,
            "witness_rel_diff": self.witness_rel_diff,
            "witness_times": self.witness_times,
            "witness_w1": self.witness_w1,
            "witness_w2": self.witness_w2,
            "nu_t_max": self.nu_t_max,
            "converged": self.converged,
            "is_finite": is_finite,
        }


def default_max_steps(grid: int, reynolds: float) -> int:
    """Return the default step budget matching the browser lab presets."""
    if grid <= 41:
        if reynolds <= 400.0:
            return 1200
        if reynolds <= 1000.0:
            return 2000
        return 3200
    if grid <= 65:
        if reynolds <= 400.0:
            return 1800
        if reynolds <= 1000.0:
            return 3000
        return 4800
    if reynolds <= 400.0:
        return 2400
    if reynolds <= 1000.0:
        return 4000
    return 6000


def evaluate_ghia_l2(
    reynolds: float,
    u_center_y: Sequence[float] | np.ndarray,
    v_center_x: Sequence[float] | np.ndarray,
) -> tuple[float, float, float]:
    """
    Evaluate relative L2 centerline errors (%) against Ghia, Ghia & Shin (1982).

    Returns (u_l2_pct, v_l2_pct, combined_l2_pct), omitting any None entries in
    the tabulated reference profiles (such as the Table II typo at Re=400, x=0.9063).
    """
    re_key = int(round(float(reynolds)))
    u_tables = GHIA_1982["u"]
    v_tables = GHIA_1982["v"]
    if not isinstance(u_tables, dict) or not isinstance(v_tables, dict):
        raise RuntimeError("GHIA_1982 reference tables are malformed.")
    if re_key not in u_tables or re_key not in v_tables:
        supported = sorted(u_tables.keys())
        raise ValueError(f"Ghia (1982) reference data is only defined for Re in {supported}, got {reynolds}.")

    u_prof = np.asarray(u_center_y, dtype=np.float64)
    v_prof = np.asarray(v_center_x, dtype=np.float64)
    y_grid = np.linspace(0.0, 1.0, u_prof.size, dtype=np.float64)
    x_grid = np.linspace(0.0, 1.0, v_prof.size, dtype=np.float64)

    y_ref_all = GHIA_1982["y"]
    x_ref_all = GHIA_1982["x"]
    u_ref_all = u_tables[re_key]
    v_ref_all = v_tables[re_key]

    u_coords = np.array([y for y, val in zip(y_ref_all, u_ref_all) if val is not None], dtype=np.float64)
    u_ref = np.array([val for val in u_ref_all if val is not None], dtype=np.float64)
    u_sim = np.interp(u_coords, y_grid, u_prof)

    v_coords = np.array([x for x, val in zip(x_ref_all, v_ref_all) if val is not None], dtype=np.float64)
    v_ref = np.array([val for val in v_ref_all if val is not None], dtype=np.float64)
    v_sim = np.interp(v_coords, x_grid, v_prof)

    u_err_sq = float(np.sum((u_sim - u_ref) ** 2))
    u_ref_sq = float(np.sum(u_ref ** 2))
    v_err_sq = float(np.sum((v_sim - v_ref) ** 2))
    v_ref_sq = float(np.sum(v_ref ** 2))

    u_l2_pct = 100.0 * float(np.sqrt(u_err_sq / max(u_ref_sq, 1e-12)))
    v_l2_pct = 100.0 * float(np.sqrt(v_err_sq / max(v_ref_sq, 1e-12)))
    combined_l2_pct = 100.0 * float(np.sqrt((u_err_sq + v_err_sq) / max(u_ref_sq + v_ref_sq, 1e-12)))
    return u_l2_pct, v_l2_pct, combined_l2_pct


def solve_lid_driven_cavity(
    reynolds: float = 400.0,
    nx: int = 41,
    ny: int = 41,
    max_steps: int | None = None,
    tol: float = 5e-5,
    turbulence_mode: str = "auto",
) -> dict:
    """Run the 2D lid-driven cavity solver to convergence and return fields and diagnostics."""
    if nx < 5 or ny < 5:
        raise ValueError("Grid dimensions nx and ny must be at least 5.")

    budget = default_max_steps(max(nx, ny), reynolds) if max_steps is None else int(max_steps)
    solver = LidDrivenCavitySolver(
        reynolds=reynolds,
        nx=nx,
        ny=ny,
        max_steps=budget,
        tol=tol,
        turbulence_mode=turbulence_mode,
    )

    t0 = time.perf_counter()
    while not (solver.converged or solver.step_count >= solver.max_steps):
        solver.step_once()
    wall_time_s = time.perf_counter() - t0

    results = solver.get_results()
    results["wall_time_s"] = wall_time_s
    results["max_steps"] = budget
    return results


def _run_benchmark(turbulence_mode: str, tol: float, max_steps_override: int | None) -> None:
    """Run Ghia (1982) grid-refinement benchmarks and emit a Markdown summary table."""
    re_list = (100, 400, 1000, 3200)
    grid_list = (41, 65, 81)
    rows: list[str] = []

    print(
        f"Running Ghia (1982) benchmark suite (turbulence={turbulence_mode}, tol={tol:.1e})...",
        file=sys.stderr,
        flush=True,
    )

    for re_val in re_list:
        for grid in grid_list:
            print(
                f"  Solving Re = {re_val:4d} on {grid}x{grid}...",
                file=sys.stderr,
                flush=True,
            )
            res = solve_lid_driven_cavity(
                reynolds=re_val,
                nx=grid,
                ny=grid,
                max_steps=max_steps_override,
                tol=tol,
                turbulence_mode=turbulence_mode,
            )
            u_l2, v_l2, comb_l2 = evaluate_ghia_l2(re_val, res["u_center_y"], res["v_center_x"])
            closure = "WALE LES" if res["use_wale"] else "DNS"
            status = "Yes" if res["converged"] else "Budget"
            rows.append(
                f"| {re_val} | {grid}x{grid} | {closure} | {res['steps']} | "
                f"{res['dt']:.3e} | {res['div_l2']:.2e} | {u_l2:.2f}% | {v_l2:.2f}% | "
                f"{comb_l2:.2f}% | {res['witness_rel_diff']:.2e} | {status} | {res['wall_time_s']:.3f} |"
            )

    cpu_label = platform.processor() or platform.machine()
    print(
        f"Environment: Python {platform.python_version()} | NumPy {np.__version__} | "
        f"{platform.system()} {platform.release()} ({cpu_label})"
    )
    print()
    print(
        "| Re | Grid | Closure | Steps | dt | ||div u||_2 | "
        "Ghia u L2 (%) | Ghia v L2 (%) | Ghia Combined L2 (%) | "
        "Witness Rel Diff | Converged | Wall Time (s) |"
    )
    print(
        "| ---: | :---: | :---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | :---: | ---: |"
    )
    for row in rows:
        print(row)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="2D MAC-grid Spectral IMEX-AB3 Lid-Driven Cavity Solver with Ghia (1982) validation."
    )
    parser.add_argument(
        "--re",
        type=float,
        default=400.0,
        help="Reynolds number in [100, 3200] (default: 400).",
    )
    parser.add_argument(
        "--grid",
        type=int,
        default=41,
        help="Uniform nodal grid resolution N for an NxN mesh (default: 41).",
    )
    parser.add_argument(
        "--turbulence",
        choices=("auto", "wale", "dns"),
        default="auto",
        help="Subgrid-scale closure mode: auto (WALE for Re >= 1000), wale, or dns (default: auto).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum time-step budget (default: adaptive preset matched to grid and Re).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=5e-5,
        help="Global relative L2 velocity convergence tolerance (default: 5e-5).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the Ghia (1982) grid-refinement sweep across 41x41, 65x65, and 81x81.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    if args.benchmark:
        _run_benchmark(
            turbulence_mode=args.turbulence,
            tol=args.tol,
            max_steps_override=args.max_steps,
        )
        return 0

    res = solve_lid_driven_cavity(
        reynolds=args.re,
        nx=args.grid,
        ny=args.grid,
        max_steps=args.max_steps,
        tol=args.tol,
        turbulence_mode=args.turbulence,
    )

    closure = "WALE LES" if res["use_wale"] else "DNS"
    re_key = int(round(res["reynolds"]))
    u_tables = GHIA_1982["u"]
    if isinstance(u_tables, dict) and re_key in u_tables and abs(res["reynolds"] - re_key) < 1e-9:
        u_l2, v_l2, comb_l2 = evaluate_ghia_l2(re_key, res["u_center_y"], res["v_center_x"])
        ghia_summary = f"{comb_l2:.2f}% (u: {u_l2:.2f}%, v: {v_l2:.2f}%)"
    else:
        ghia_summary = "N/A (benchmark Re in {100, 400, 1000, 3200})"

    print(
        f"2D Lid-Driven Cavity | Re = {res['reynolds']:g} | "
        f"Grid = {res['nx']}x{res['ny']} | Closure = {closure}"
    )
    print(f"  Steps / Budget : {res['steps']} / {res['max_steps']} (converged={res['converged']})")
    print(f"  dt / t*        : {res['dt']:.6e} / {res['sim_time']:.3f}")
    print(f"  ||div u||_2    : {res['div_l2']:.3e}")
    print(f"  Ghia L2 Error  : {ghia_summary}")
    print(f"  Rel Change     : {res['rel_change']:.3e}")
    print(f"  Witness Diff   : {res['witness_rel_diff']:.3e}")
    print(f"  Max nu_t       : {res['nu_t_max']:.3e}")
    print(f"  Wall Time      : {res['wall_time_s']:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
