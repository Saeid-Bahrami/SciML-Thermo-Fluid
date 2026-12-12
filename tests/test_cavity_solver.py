"""
Automated numerical verification suite for the 2D MAC-grid IMEX-AB3 cavity solver.

Enforces four mathematical invariants under fast CPU CI execution (< 10 s):
1. Machine-precision discrete mass conservation (||div_h u||_2 < 1e-13).
2. 3D-embedded WALE SGS consistency (zero eddy viscosity in pure linear shear,
   vanishing wall shear stress tau_xy = 0 on all solid boundaries, and finite
   non-negative eddy viscosity on vortical flows).
3. Grid-refinement convergence against Ghia, Ghia & Shin (1982) from 41x41 to 65x65.
4. Quantitative Ghia (1982) centerline validation at Re = 100 and Re = 400 with
   strict finiteness checks across all diagnostic fields.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lid_driven_cavity_solver import (  # noqa: E402
    GHIA_1982,
    LidDrivenCavitySolver,
    evaluate_ghia_l2,
    solve_lid_driven_cavity,
)


def _advance_to_time(solver: LidDrivenCavitySolver, target_time: float, max_steps: int) -> None:
    """Advance solver up to target dimensionless time or max_steps."""
    for _ in range(max_steps):
        if solver.sim_time >= target_time:
            break
        solver.step_once()


@pytest.fixture(scope="module")
def re400_grid41_results() -> dict:
    """Shared Re = 400 solution on 41x41 reused across refinement and validation tests."""
    return solve_lid_driven_cavity(
        reynolds=400.0,
        nx=41,
        ny=41,
        max_steps=2000,
        tol=5e-5,
        turbulence_mode="dns",
    )


@pytest.mark.parametrize(
    ("reynolds", "turbulence_mode"),
    [
        (400.0, "dns"),
        (1000.0, "wale"),
    ],
)
def test_machine_precision_mass_conservation(reynolds: float, turbulence_mode: str) -> None:
    """Discrete MAC divergence ||div_h u||_2 must remain below 1e-13 after IMEX projection steps."""
    solver = LidDrivenCavitySolver(
        reynolds=reynolds,
        nx=41,
        ny=41,
        max_steps=100,
        tol=5e-5,
        turbulence_mode=turbulence_mode,
    )
    for _ in range(40):
        dt = solver.step_once()
        assert np.isfinite(dt) and dt > 0.0

    div_l2 = solver.compute_divergence_l2()
    assert np.isfinite(div_l2)
    assert div_l2 < 1e-13, f"Expected ||div_h u||_2 < 1e-13, got {div_l2:.3e}"


def test_wale_sgs_physical_consistency() -> None:
    """Verify pure-shear vanishing, zero solid-wall tau_xy, and finite non-negative nu_t."""
    solver = LidDrivenCavitySolver(
        reynolds=1000.0,
        nx=21,
        ny=21,
        max_steps=100,
        tol=5e-5,
        turbulence_mode="wale",
    )
    ncx, ncy = solver.ncx, solver.ncy
    dx, dy = solver.dx, solver.dy

    # 1. Pure linear Couette shear u(x, y) = y, v = 0 matches bottom (0) and lid (U_lid = 1) BCs.
    y_centers = (np.arange(ncy, dtype=np.float64) + 0.5) * dy
    u_shear = np.broadcast_to(y_centers[:, None], (ncy, ncx + 1)).copy()
    v_zero = np.zeros((ncy + 1, ncx), dtype=np.float64)

    sgs_u_shear, sgs_v_shear = solver._wale_sgs_diffusion(u_shear, v_zero)
    assert solver.nu_t_max == 0.0, f"WALE nu_t must vanish identically in pure shear, got {solver.nu_t_max}"
    assert np.all(sgs_u_shear == 0.0)
    assert np.all(sgs_v_shear == 0.0)

    # 2. Wall shear stress tau_xy = 0 on all four solid boundaries.
    # Choose u = f(y) and v = g(x) so dudx = dvdy = 0 (hence tau_xx = tau_yy = 0 identically)
    # with a zero band around the midlines so interior tau_xy vanishes at k = ncy // 2 and m = ncx // 2.
    # Partial flux sums then isolate each boundary tau_xy directly without altering solver internals.
    x_centers = (np.arange(ncx, dtype=np.float64) + 0.5) * dx
    k_mid = ncy // 2
    m_mid = ncx // 2

    u_prof = y_centers.copy()
    u_prof[k_mid - 2 : k_mid + 3] = 0.0
    u_band = np.broadcast_to(u_prof[:, None], (ncy, ncx + 1)).copy()

    v_prof = x_centers.copy()
    v_prof[m_mid - 2 : m_mid + 3] = 0.0
    v_band = np.broadcast_to(v_prof[None, :], (ncy + 1, ncx)).copy()

    sgs_u_band, sgs_v_band = solver._wale_sgs_diffusion(u_band, v_band)
    assert np.isfinite(solver.nu_t_max) and solver.nu_t_max > 0.0
    assert np.max(np.abs(sgs_u_band[:k_mid, :])) > 0.0
    assert np.max(np.abs(sgs_u_band[k_mid:, :])) > 0.0
    assert np.max(np.abs(sgs_v_band[:, :m_mid])) > 0.0
    assert np.max(np.abs(sgs_v_band[:, m_mid:])) > 0.0

    tau_xy_bottom = -np.sum(sgs_u_band[:k_mid, :], axis=0) * dy
    tau_xy_top = np.sum(sgs_u_band[k_mid:, :], axis=0) * dy
    tau_xy_left = -np.sum(sgs_v_band[:, :m_mid], axis=1) * dx
    tau_xy_right = np.sum(sgs_v_band[:, m_mid:], axis=1) * dx

    assert np.allclose(tau_xy_bottom, 0.0, atol=1e-14)
    assert np.allclose(tau_xy_top, 0.0, atol=1e-14)
    assert np.allclose(tau_xy_left, 0.0, atol=1e-14)
    assert np.allclose(tau_xy_right, 0.0, atol=1e-14)

    # 3. Active vortical cavity flow must yield strictly finite, non-negative eddy viscosity.
    cavity = LidDrivenCavitySolver(
        reynolds=1000.0,
        nx=41,
        ny=41,
        max_steps=60,
        tol=5e-5,
        turbulence_mode="wale",
    )
    cavity.step_chunk(30)
    sgs_u_flow, sgs_v_flow = cavity._wale_sgs_diffusion(cavity.u, cavity.v)
    assert np.isfinite(cavity.nu_t_max) and cavity.nu_t_max >= 0.0
    assert cavity.nu_t_max > 0.0
    assert np.all(np.isfinite(sgs_u_flow)) and np.all(np.isfinite(sgs_v_flow))


def test_grid_refinement_convergence_re400() -> None:
    """Combined Ghia (1982) L2 error at Re = 400 must decrease from 41x41 to 65x65 at equal t*."""
    target_time = 12.0
    s41 = LidDrivenCavitySolver(reynolds=400.0, nx=41, ny=41, max_steps=3000, tol=5e-5, turbulence_mode="dns")
    s65 = LidDrivenCavitySolver(reynolds=400.0, nx=65, ny=65, max_steps=4500, tol=5e-5, turbulence_mode="dns")

    _advance_to_time(s41, target_time=target_time, max_steps=3000)
    _advance_to_time(s65, target_time=target_time, max_steps=4500)

    res_41 = s41.get_results()
    res_65 = s65.get_results()
    assert res_41["is_finite"] is True
    assert res_65["is_finite"] is True
    assert res_41["div_l2"] < 1e-13
    assert res_65["div_l2"] < 1e-13

    _, _, err_41 = evaluate_ghia_l2(400.0, res_41["u_center_y"], res_41["v_center_x"])
    _, _, err_65 = evaluate_ghia_l2(400.0, res_65["u_center_y"], res_65["v_center_x"])
    assert np.isfinite(err_41) and np.isfinite(err_65)
    assert err_65 < err_41, (
        f"Expected grid refinement to reduce Ghia L2 error at t*={target_time}: "
        f"41x41={err_41:.3f}%, 65x65={err_65:.3f}%"
    )


def test_ghia_1982_quantitative_validation(re400_grid41_results: dict) -> None:
    """Validate centerline L2 errors at Re = 100 and Re = 400 and confirm documented typo omission."""
    # Confirm documented omission of the printed Table II typo at Re = 400, x = 0.9063
    x_coords = GHIA_1982["x"]
    v_400_ref = GHIA_1982["v"][400]
    typo_idx = x_coords.index(0.9063)
    assert v_400_ref[typo_idx] is None

    # Re = 100 on 41x41
    res_100 = solve_lid_driven_cavity(
        reynolds=100.0,
        nx=41,
        ny=41,
        max_steps=1200,
        tol=5e-5,
        turbulence_mode="dns",
    )
    assert res_100["is_finite"] is True
    assert res_100["div_l2"] < 1e-13
    u_err_100, v_err_100, comb_err_100 = evaluate_ghia_l2(
        100.0, res_100["u_center_y"], res_100["v_center_x"]
    )
    assert np.isfinite(comb_err_100)
    assert u_err_100 < 3.5 and v_err_100 < 3.5
    assert comb_err_100 < 3.0, f"Re = 100 Ghia L2 error too high: {comb_err_100:.2f}%"

    # Re = 400 on 41x41
    assert re400_grid41_results["is_finite"] is True
    assert re400_grid41_results["div_l2"] < 1e-13
    u_err_400, v_err_400, comb_err_400 = evaluate_ghia_l2(
        400.0, re400_grid41_results["u_center_y"], re400_grid41_results["v_center_x"]
    )
    assert np.isfinite(comb_err_400)
    assert u_err_400 < 8.0 and v_err_400 < 8.0
    assert comb_err_400 < 7.0, f"Re = 400 Ghia L2 error too high: {comb_err_400:.2f}%"

    # Unsupported Reynolds numbers must raise ValueError explicitly
    with pytest.raises(ValueError):
        evaluate_ghia_l2(250.0, re400_grid41_results["u_center_y"], re400_grid41_results["v_center_x"])
