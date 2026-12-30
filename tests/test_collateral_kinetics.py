"""Unit tests for Cas13d HEPN collateral kinetics, Gillespie SSA, LoD, and calibration."""

from __future__ import annotations

import numpy as np
import pytest

from casiplex.collateral_kinetics import (
    calibrate_collateral_params,
    collateral_jac,
    collateral_rhs,
    compare_solvers,
    gillespie_collateral_ssa,
    simulate_droplet_lod,
    solve_collateral_radau,
    solve_collateral_rk45,
)
from casiplex.models import CollateralParams


def test_collateral_params_validation() -> None:
    with pytest.raises(ValueError):
        CollateralParams(k_cat_trans_s=-1.0)
    with pytest.raises(ValueError):
        CollateralParams(target_nm=-0.2)


def test_collateral_jacobian_finite_differences() -> None:
    params = CollateralParams(target_nm=0.4, rnp_nm=20.0, reporter_nm=450.0)
    y = np.array([18.0, 0.3, 0.05, 0.05, 0.1, 0.02, 320.0, 130.0], dtype=np.float64)
    jac = collateral_jac(y, params)
    eps = 1e-6
    fd = np.zeros_like(jac)
    for j in range(y.size):
        yp = y.copy()
        ym = y.copy()
        yp[j] += eps
        ym[j] -= eps
        fd[:, j] = (collateral_rhs(yp, params) - collateral_rhs(ym, params)) / (2.0 * eps)
    assert np.allclose(jac, fd, rtol=1e-4, atol=1e-6)


def test_radau_vs_rk45_and_mass_conservation() -> None:
    params = CollateralParams(target_nm=0.4, rnp_nm=20.0, reporter_nm=450.0)
    t_eval = np.linspace(0.0, 240.0, 49)
    tr_r = solve_collateral_radau(params, t_eval)
    tr_k = solve_collateral_rk45(params, t_eval)
    assert tr_r.mass_error_rnp < 1e-8
    assert tr_r.mass_error_target < 1e-8
    assert tr_r.mass_error_reporter < 1e-8
    assert tr_k.mass_error_rnp < 1e-6
    assert tr_k.mass_error_reporter < 1e-6
    cmp_res = compare_solvers(params, t_eval)
    assert cmp_res["rel_l2_diff"] < 1e-3
    # Fluorescence must be monotonically non-decreasing (irreversible reporter cleavage)
    assert np.all(np.diff(tr_r.fluorescence) >= -1e-9)


def test_zero_target_produces_zero_collateral_signal() -> None:
    params = CollateralParams(target_nm=0.0, rnp_nm=20.0, reporter_nm=450.0)
    traj = solve_collateral_radau(params, np.linspace(0.0, 200.0, 21))
    assert float(np.max(np.abs(traj.fluorescence))) < 1e-10


def test_gillespie_ssa_mean_tracks_ode() -> None:
    params = CollateralParams(target_nm=0.5, rnp_nm=10.0, reporter_nm=120.0, k_cat_trans_s=4.0)
    t_ssa, mean_nm, std_nm = gillespie_collateral_ssa(
        params, volume_pl=20.0, t_end_s=120.0, n_trajectories=20, n_grid=25, seed=42
    )
    det = solve_collateral_radau(params, t_ssa).states[:, 7]
    rel_err = float(np.mean(np.abs(mean_nm - det)) / max(float(np.max(det)), 1.0))
    assert rel_err < 0.15
    assert np.all(std_nm >= 0.0)


def test_droplet_lod_and_inverse_calibration() -> None:
    params = CollateralParams(target_nm=0.4, rnp_nm=20.0, reporter_nm=450.0)
    lod = simulate_droplet_lod(params, n_droplets=150, seed=42)
    pos = lod["positivity"]
    assert isinstance(pos, np.ndarray)
    assert pos[-1] >= pos[0]
    assert 0.0 < float(lod["lod95_pm"]) < 1e4

    rng = np.random.default_rng(42)
    t_cal = np.linspace(0.0, 240.0, 31)
    y_true = solve_collateral_radau(params, t_cal).fluorescence
    y_obs = np.maximum(0.0, y_true + rng.normal(0.0, 1.5, size=t_cal.size))
    cal = calibrate_collateral_params(t_cal, y_obs, params, n_starts=2, seed=42)
    assert float(cal["rmse"]) / max(float(np.max(y_true)), 1.0) < 0.05
    ci_lo, ci_hi = cal["k_cat_ci95"]
    assert ci_lo <= ci_hi
    assert np.all(np.asarray(cal["fim_eigenvalues"]) >= -1e-9)
