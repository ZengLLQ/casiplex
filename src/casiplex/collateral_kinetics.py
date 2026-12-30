"""Cas13d HEPN collateral trans-cleavage kinetics, stochastic LoD, and parameter calibration.

Models the coupled 6-state mass-action mechanism:
  y = [E, T, ET, E_star, R, F]
  - E      : free Cas13d-crRNA RNP complex (nM)
  - T      : intact target RNA (nM)
  - ET     : inactive ternary encounter complex (nM)
  - E_star : HEPN-activated cis/trans ribonuclease complex (nM)
  - R      : intact quenched fluorogenic RNA reporter (nM)
  - F      : cleaved fluorescent reporter product (nM)

Plus three auxiliary conservation pools tracked internally:
  - D      : thermally/RNase inactivated enzyme (E_tot = E + ET + E_star + D)
  - T_cut  : cis-cleaved target RNA (T_tot = T + ET + E_star + T_cut)
  - Reporter conservation: R + F = R_tot

Provides stiff implicit Radau integration, self-contained adaptive Dormand-Prince
RK45 integration, exact event-driven Gillespie SSA for droplet digital Cas13d
(SHERLOCK-style) single-molecule limit-of-detection (LoD), TRF multi-start inverse
calibration, Fisher Information Matrix (FIM) Cramer-Rao bounds, and Raue profile
likelihood confidence intervals.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import norm

from casiplex.exceptions import NumericalConvergenceError
from casiplex.models import CollateralParams, CollateralTrajectory, FloatArray


def collateral_rhs(y: FloatArray, params: CollateralParams) -> FloatArray:
    """Compute time derivatives for the 8-state mass-conserving Cas13d HEPN system.

    State vector ordering: ``[E, T, ET, E_star, D, T_cut, R, F]``.
    """
    e, t, et, e_star, _d, _t_cut, r, _f = y
    e_p = max(e, 0.0)
    t_p = max(t, 0.0)
    et_p = max(et, 0.0)
    es_p = max(e_star, 0.0)
    r_p = max(r, 0.0)

    v_bind = params.k_on_nm_inv_s * e_p * t_p
    v_unbind = params.k_off_s * et_p
    v_act = params.k_act_s * et_p
    v_cis = params.k_cis_s * es_p
    v_trans = params.k_cat_trans_s * es_p * r_p / (params.km_trans_nm + r_p)
    v_decay_e = params.k_decay_s * e_p
    v_decay_et = params.k_decay_s * et_p
    v_decay_es = params.k_decay_s * es_p

    de = -v_bind + v_unbind + v_cis - v_decay_e
    dt = -v_bind + v_unbind + v_decay_et + v_decay_es
    det = v_bind - v_unbind - v_act - v_decay_et
    des = v_act - v_cis - v_decay_es
    dd = v_decay_e + v_decay_et + v_decay_es
    dt_cut = v_cis
    dr = -v_trans
    df = v_trans

    return np.asarray([de, dt, det, des, dd, dt_cut, dr, df], dtype=np.float64)


def initial_state(params: CollateralParams) -> FloatArray:
    """Construct the initial 8-state concentration vector ``[E, T, ET, E*, D, T_cut, R, F]``."""
    return np.asarray(
        [params.rnp_nm, params.target_nm, 0.0, 0.0, 0.0, 0.0, params.reporter_nm, 0.0],
        dtype=np.float64,
    )


def _mass_errors(states: FloatArray, params: CollateralParams) -> Tuple[float, float, float]:
    """Compute max relative conservation drift for RNP, target, and reporter pools."""
    rnp_pool = states[:, 0] + states[:, 2] + states[:, 3] + states[:, 4]
    tgt_pool = states[:, 1] + states[:, 2] + states[:, 3] + states[:, 5]
    rep_pool = states[:, 6] + states[:, 7]

    err_rnp = float(np.max(np.abs(rnp_pool - params.rnp_nm)) / max(params.rnp_nm, 1e-12))
    err_tgt = (
        float(np.max(np.abs(tgt_pool - params.target_nm)) / max(params.target_nm, 1e-12))
        if params.target_nm > 0.0
        else float(np.max(np.abs(tgt_pool)))
    )
    err_rep = float(np.max(np.abs(rep_pool - params.reporter_nm)) / max(params.reporter_nm, 1e-12))
    return err_rnp, err_tgt, err_rep


def collateral_jac(y: FloatArray, params: CollateralParams) -> FloatArray:
    """Compute exact 8x8 analytical Jacobian ``d(rhs)/dy`` for implicit Radau IIA."""
    e, t, _et, e_star, _d, _t_cut, r, _f = y
    e_p = max(e, 0.0)
    t_p = max(t, 0.0)
    es_p = max(e_star, 0.0)
    r_p = max(r, 0.0)
    he = 1.0 if e > 0.0 else 0.0
    ht = 1.0 if t > 0.0 else 0.0
    het = 1.0 if _et > 0.0 else 0.0
    hes = 1.0 if e_star > 0.0 else 0.0
    hr = 1.0 if r > 0.0 else 0.0

    k_on = params.k_on_nm_inv_s
    k_off = params.k_off_s
    k_act = params.k_act_s
    k_cis = params.k_cis_s
    k_cat = params.k_cat_trans_s
    km = params.km_trans_nm
    k_dec = params.k_decay_s

    denom = km + r_p
    dv_trans_des = (k_cat * r_p / denom) * hes
    dv_trans_dr = (k_cat * es_p * km / (denom * denom)) * hr

    jac = np.zeros((8, 8), dtype=np.float64)
    # Row 0: dE/dt
    jac[0, 0] = -k_on * t_p * he - k_dec * he
    jac[0, 1] = -k_on * e_p * ht
    jac[0, 2] = k_off * het
    jac[0, 3] = k_cis * hes
    # Row 1: dT/dt
    jac[1, 0] = -k_on * t_p * he
    jac[1, 1] = -k_on * e_p * ht
    jac[1, 2] = (k_off + k_dec) * het
    jac[1, 3] = k_dec * hes
    # Row 2: dET/dt
    jac[2, 0] = k_on * t_p * he
    jac[2, 1] = k_on * e_p * ht
    jac[2, 2] = -(k_off + k_act + k_dec) * het
    # Row 3: dE*/dt
    jac[3, 2] = k_act * het
    jac[3, 3] = -(k_cis + k_dec) * hes
    # Row 4: dD/dt
    jac[4, 0] = k_dec * he
    jac[4, 2] = k_dec * het
    jac[4, 3] = k_dec * hes
    # Row 5: dT_cut/dt
    jac[5, 3] = k_cis * hes
    # Row 6: dR/dt
    jac[6, 3] = -dv_trans_des
    jac[6, 6] = -dv_trans_dr
    # Row 7: dF/dt
    jac[7, 3] = dv_trans_des
    jac[7, 6] = dv_trans_dr
    return jac


def solve_collateral_radau(
    params: CollateralParams,
    t_eval: FloatArray,
    rtol: float = 1e-7,
    atol: float = 1e-10,
) -> CollateralTrajectory:
    """Integrate the stiff Cas13d HEPN ODE using Radau IIA with exact Jacobian."""
    t_grid = np.asarray(t_eval, dtype=np.float64)
    y0 = initial_state(params)
    sol = solve_ivp(
        fun=lambda _t, y: collateral_rhs(y, params),
        t_span=(float(t_grid[0]), float(t_grid[-1])),
        y0=y0,
        method="Radau",
        jac=lambda _t, y: collateral_jac(y, params),
        t_eval=t_grid,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise NumericalConvergenceError(f"Radau integration failed: {sol.message}")

    states = sol.y.T
    err_rnp, err_tgt, err_rep = _mass_errors(states, params)
    fluor = params.fluorescence_gain * states[:, 7]
    return CollateralTrajectory(
        time_s=t_grid,
        states=states,
        fluorescence=fluor,
        mass_error_rnp=err_rnp,
        mass_error_target=err_tgt,
        mass_error_reporter=err_rep,
        solver_name="Radau",
    )


def solve_collateral_lsoda(
    params: CollateralParams,
    t_eval: FloatArray,
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> CollateralTrajectory:
    """Integrate the Cas13d HEPN ODE via adaptive Adams/BDF LSODA for fast batch sweeps."""
    t_grid = np.asarray(t_eval, dtype=np.float64)
    y0 = initial_state(params)
    sol = solve_ivp(
        fun=lambda _t, y: collateral_rhs(y, params),
        t_span=(float(t_grid[0]), float(t_grid[-1])),
        y0=y0,
        method="LSODA",
        t_eval=t_grid,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise NumericalConvergenceError(f"LSODA integration failed: {sol.message}")
    states = sol.y.T
    err_rnp, err_tgt, err_rep = _mass_errors(states, params)
    return CollateralTrajectory(
        time_s=t_grid,
        states=states,
        fluorescence=params.fluorescence_gain * states[:, 7],
        mass_error_rnp=err_rnp,
        mass_error_target=err_tgt,
        mass_error_reporter=err_rep,
        solver_name="LSODA",
    )


def solve_collateral_rk45(
    params: CollateralParams,
    t_eval: FloatArray,
    rtol: float = 1e-8,
    atol: float = 1e-11,
    max_steps: int = 50000,
) -> CollateralTrajectory:
    """Integrate the Cas13d collateral ODE using a self-contained Dormand-Prince RK45 solver.

    Provides an independent numerical cross-check against SciPy Radau using
    embedded 5(4) error control and PI step-size adaptation.
    """
    t_grid = np.asarray(t_eval, dtype=np.float64)
    y = initial_state(params).copy()
    t = float(t_grid[0])
    t_end = float(t_grid[-1])
    h = max((t_end - t) / 500.0, 1e-4)

    # Dormand-Prince 5(4) Butcher tableau coefficients
    c2, c3, c4, c5 = 1 / 5, 3 / 10, 4 / 5, 8 / 9
    a21 = 1 / 5
    a31, a32 = 3 / 40, 9 / 40
    a41, a42, a43 = 44 / 45, -56 / 15, 32 / 9
    a51, a52, a53, a54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
    a61, a62, a63, a64, a65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
    b1, b3, b4, b5, b6 = 35 / 384, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
    e1, e3, e4, e5, e6, e7 = (
        71 / 57600,
        -71 / 16695,
        71 / 1920,
        -17253 / 339200,
        22 / 525,
        -1 / 40,
    )
    _ = (c2, c3, c4, c5)

    out = np.zeros((len(t_grid), len(y)), dtype=np.float64)
    out[0] = y
    out_idx = 1

    k1 = collateral_rhs(y, params)
    steps = 0
    while out_idx < len(t_grid):
        target_t = float(t_grid[out_idx])
        if t + h > target_t:
            h_step = target_t - t
        else:
            h_step = h
        if h_step <= 1e-15:
            out[out_idx] = y
            out_idx += 1
            continue

        k2 = collateral_rhs(y + h_step * (a21 * k1), params)
        k3 = collateral_rhs(y + h_step * (a31 * k1 + a32 * k2), params)
        k4 = collateral_rhs(y + h_step * (a41 * k1 + a42 * k2 + a43 * k3), params)
        k5 = collateral_rhs(y + h_step * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4), params)
        k6 = collateral_rhs(
            y + h_step * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5), params
        )
        y_new = y + h_step * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        k7 = collateral_rhs(y_new, params)

        err_vec = h_step * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7)
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))

        steps += 1
        if steps > max_steps:
            raise NumericalConvergenceError("Dormand-Prince RK45 exceeded max_steps.")

        if err_norm <= 1.0 or h_step <= 1e-10:
            t += h_step
            y = np.maximum(y_new, 0.0)
            k1 = k7
            if abs(t - target_t) <= 1e-12:
                out[out_idx] = y
                out_idx += 1
            factor = 2.0 if err_norm == 0.0 else min(5.0, max(0.2, 0.9 * err_norm ** -0.2))
            if h_step == h:
                h *= factor
        else:
            factor = max(0.1, min(0.8, 0.9 * err_norm ** -0.25))
            h *= factor

    err_rnp, err_tgt, err_rep = _mass_errors(out, params)
    return CollateralTrajectory(
        time_s=t_grid,
        states=out,
        fluorescence=params.fluorescence_gain * out[:, 7],
        mass_error_rnp=err_rnp,
        mass_error_target=err_tgt,
        mass_error_reporter=err_rep,
        solver_name="DormandPrinceRK45",
    )


def gillespie_collateral_ssa(
    params: CollateralParams,
    volume_pl: float = 100.0,
    t_end_s: float = 600.0,
    n_trajectories: int = 24,
    n_grid: int = 61,
    seed: int = 42,
) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Simulate stochastic discrete-molecule Cas13d trans-cleavage via Gillespie SSA.

    Converts concentrations (nM) inside a microfluidic droplet volume (pL) to
    discrete integer copy numbers via Avogadro's constant (``1 nM * 1 pL ~= 602.2``).

    Args:
        params: Kinetic parameters.
        volume_pl: Droplet volume in picoliters (pL).
        t_end_s: End simulation time in seconds.
        n_trajectories: Number of independent stochastic trajectories.
        n_grid: Number of evenly spaced reporting time points.
        seed: Random seed for reproducibility.

    Returns:
        Tuple ``(t_grid, mean_cleaved_nm, std_cleaved_nm)``.
    """
    if volume_pl <= 0.0:
        raise ValueError("Droplet volume must be positive.")
    # molecules = conc_nM * volume_pL * (1e-9 mol/L * 1e-12 L/pL * 6.02214e23)
    conv = volume_pl * 0.602214076
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, t_end_s, n_grid)
    recorded = np.zeros((n_trajectories, n_grid), dtype=np.float64)

    k_on_m = params.k_on_nm_inv_s / conv
    k_off = params.k_off_s
    k_act = params.k_act_s
    k_cis = params.k_cis_s
    k_cat = params.k_cat_trans_s
    km_m = params.km_trans_nm * conv
    k_dec = params.k_decay_s

    n_e0 = max(1, int(round(params.rnp_nm * conv)))
    n_t0 = int(round(params.target_nm * conv))
    n_r0 = max(1, int(round(params.reporter_nm * conv)))

    for traj in range(n_trajectories):
        e = n_e0
        t_mol = n_t0
        et = 0
        e_star = 0
        r = n_r0
        f = 0
        cur_t = 0.0
        g_idx = 0

        while g_idx < n_grid and t_grid[g_idx] <= cur_t:
            recorded[traj, g_idx] = f / conv
            g_idx += 1

        max_events = 200000
        events = 0
        while cur_t < t_end_s and events < max_events:
            a1 = k_on_m * e * t_mol
            a2 = k_off * et
            a3 = k_act * et
            a4 = k_cis * e_star
            a5 = (k_cat * e_star * r / (km_m + r)) if (e_star > 0 and r > 0) else 0.0
            a6 = k_dec * e
            a7 = k_dec * et
            a8 = k_dec * e_star
            a0 = a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8
            if a0 <= 0.0:
                break

            u1 = max(rng.random(), 1e-15)
            dt = -math.log(u1) / a0
            next_t = cur_t + dt
            while g_idx < n_grid and t_grid[g_idx] < next_t:
                recorded[traj, g_idx] = f / conv
                g_idx += 1
            if next_t > t_end_s:
                cur_t = t_end_s
                break
            cur_t = next_t

            u2 = rng.random() * a0
            if u2 < a1:
                e -= 1
                t_mol -= 1
                et += 1
            elif u2 < a1 + a2:
                et -= 1
                e += 1
                t_mol += 1
            elif u2 < a1 + a2 + a3:
                et -= 1
                e_star += 1
            elif u2 < a1 + a2 + a3 + a4:
                e_star -= 1
                e += 1
            elif u2 < a1 + a2 + a3 + a4 + a5:
                r -= 1
                f += 1
            elif u2 < a1 + a2 + a3 + a4 + a5 + a6:
                e -= 1
                t_mol += 0
            elif u2 < a1 + a2 + a3 + a4 + a5 + a6 + a7:
                et -= 1
                t_mol += 1
            else:
                e_star -= 1
                t_mol += 1
            events += 1

        while g_idx < n_grid:
            recorded[traj, g_idx] = f / conv
            g_idx += 1

    return t_grid, recorded.mean(axis=0), recorded.std(axis=0)


def simulate_droplet_lod(
    params: CollateralParams,
    concentrations_pm: Sequence[float] = (0.05, 0.2, 0.8, 3.0, 12.0, 50.0),
    droplet_volume_pl: float = 200.0,
    n_droplets: int = 200,
    t_end_s: float = 900.0,
    signal_threshold_fu: float = 15.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Estimate droplet digital Cas13d positivity curve and 95% probit LoD (pM).

    Uses Poisson loading of RNA target molecules into microfluidic droplets,
    computes activated fluorescence yield per copy count via Radau, and fits
    a probit regression to locate the 95% Limit of Detection.
    """
    rng = np.random.default_rng(seed)
    conv_pm = droplet_volume_pl * 0.602214076 * 1e-3  # molecules per pM
    t_grid = np.array([0.0, t_end_s], dtype=np.float64)

    # Precompute deterministic reporter fluorescence vs discrete target copy number k
    copy_fluor_cache: Dict[int, float] = {0: 0.0}
    max_cache = 12
    for k in range(1, max_cache + 1):
        p_k = CollateralParams(
            k_on_nm_inv_s=params.k_on_nm_inv_s,
            k_off_s=params.k_off_s,
            k_act_s=params.k_act_s,
            k_cis_s=params.k_cis_s,
            k_cat_trans_s=params.k_cat_trans_s,
            km_trans_nm=params.km_trans_nm,
            k_decay_s=params.k_decay_s,
            target_nm=k / (droplet_volume_pl * 0.602214076),
            rnp_nm=params.rnp_nm,
            reporter_nm=params.reporter_nm,
            fluorescence_gain=params.fluorescence_gain,
        )
        traj = solve_collateral_lsoda(p_k, t_grid)
        copy_fluor_cache[k] = float(traj.fluorescence[-1])

    concs = np.asarray(concentrations_pm, dtype=np.float64)
    positivity = np.zeros_like(concs)
    for idx, c_pm in enumerate(concs):
        lam = max(float(c_pm) * conv_pm, 1e-9)
        copies = rng.poisson(lam, size=n_droplets)
        noise = rng.normal(0.0, 1.5, size=n_droplets)
        fluor = np.array([copy_fluor_cache[min(int(k), max_cache)] for k in copies]) + noise
        positivity[idx] = float(np.mean(fluor >= signal_threshold_fu))

    # Fit probit model P(pos) = Phi(a + b * log10(C)) with bounded MLE/least squares
    log_c = np.log10(np.maximum(concs, 1e-6))

    def _probit_res(theta: FloatArray) -> FloatArray:
        return np.asarray(norm.cdf(theta[0] + theta[1] * log_c) - positivity, dtype=np.float64)

    fit = least_squares(_probit_res, x0=np.array([0.0, 2.0]), bounds=([-10.0, 0.1], [10.0, 12.0]))
    a_hat, b_hat = float(fit.x[0]), float(fit.x[1])
    z95 = float(norm.ppf(0.95))
    lod95_log = (z95 - a_hat) / b_hat
    lod95_pm = float(10.0 ** np.clip(lod95_log, -4.0, 5.0))
    return {
        "concentrations_pm": concs,
        "positivity": positivity,
        "probit_intercept": a_hat,
        "probit_slope": b_hat,
        "lod95_pm": lod95_pm,
    }


def calibrate_collateral_params(
    t_eval: FloatArray,
    observed_fluor: FloatArray,
    fixed_params: CollateralParams,
    n_starts: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    """Infer ``(k_on, k_cat_trans, km_trans)`` from fluorescence traces using TRF.

    Performs log-space Trust-Region Reflective least squares across multiple
    Latin-hypercube-jittered starts, then computes the Gauss-Newton Fisher
    Information Matrix (FIM), Cramer-Rao standard errors, and 1D Raue profile
    likelihood 95% confidence bounds for ``k_cat_trans``.
    """
    t_grid = np.asarray(t_eval, dtype=np.float64)
    y_obs = np.asarray(observed_fluor, dtype=np.float64)
    rng = np.random.default_rng(seed)

    def _build_params(log_theta: FloatArray) -> CollateralParams:
        return CollateralParams(
            k_on_nm_inv_s=float(np.exp(log_theta[0])),
            k_off_s=fixed_params.k_off_s,
            k_act_s=fixed_params.k_act_s,
            k_cis_s=fixed_params.k_cis_s,
            k_cat_trans_s=float(np.exp(log_theta[1])),
            km_trans_nm=float(np.exp(log_theta[2])),
            k_decay_s=fixed_params.k_decay_s,
            target_nm=fixed_params.target_nm,
            rnp_nm=fixed_params.rnp_nm,
            reporter_nm=fixed_params.reporter_nm,
            fluorescence_gain=fixed_params.fluorescence_gain,
        )

    def _residuals(log_theta: FloatArray) -> FloatArray:
        try:
            traj = solve_collateral_lsoda(_build_params(log_theta), t_grid, rtol=1e-5, atol=1e-8)
            return np.asarray(traj.fluorescence - y_obs, dtype=np.float64)
        except Exception:
            return np.full_like(y_obs, 1e3)

    nominal = np.log([fixed_params.k_on_nm_inv_s, fixed_params.k_cat_trans_s, fixed_params.km_trans_nm])
    lb = nominal + np.log([0.1, 0.1, 0.2])
    ub = nominal + np.log([10.0, 10.0, 5.0])

    best_res = None
    for s in range(n_starts):
        x0 = nominal if s == 0 else np.clip(nominal + rng.uniform(-0.7, 0.7, size=3), lb + 1e-3, ub - 1e-3)
        res = least_squares(_residuals, x0=x0, bounds=(lb, ub), method="trf", max_nfev=45)
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    theta_hat = np.asarray(best_res.x, dtype=np.float64)
    fitted = np.exp(theta_hat)
    rss = float(np.sum(best_res.fun ** 2))
    dof = max(1, len(y_obs) - 3)
    sigma2 = max(rss / dof, 1e-8)

    # Gauss-Newton Fisher Information Matrix: FIM = (J^T J) / sigma^2
    jac = np.asarray(best_res.jac, dtype=np.float64)
    fim = (jac.T @ jac) / sigma2
    cov = np.linalg.pinv(fim + 1e-9 * np.eye(3))
    se_log = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    # 1D Raue profile likelihood slice over log(k_cat_trans)
    grid_vals = np.linspace(theta_hat[1] - 0.5, theta_hat[1] + 0.5, 9)
    chi2_prof = np.zeros_like(grid_vals)
    opt_chi2 = rss / sigma2

    for idx, fixed_val in enumerate(grid_vals):
        def _sub_res(sub: FloatArray) -> FloatArray:
            full = np.array([sub[0], fixed_val, sub[1]], dtype=np.float64)
            return _residuals(full)

        sub0 = np.array([theta_hat[0], theta_hat[2]], dtype=np.float64)
        sub_lb = np.array([lb[0], lb[2]], dtype=np.float64)
        sub_ub = np.array([ub[0], ub[2]], dtype=np.float64)
        r_sub = least_squares(_sub_res, x0=sub0, bounds=(sub_lb, sub_ub), method="trf", max_nfev=15)
        chi2_prof[idx] = float(np.sum(r_sub.fun ** 2) / sigma2) - opt_chi2

    delta_95 = 3.8415
    ci_mask = chi2_prof <= delta_95
    if np.any(ci_mask):
        ci_low = float(np.exp(grid_vals[ci_mask][0]))
        ci_high = float(np.exp(grid_vals[ci_mask][-1]))
    else:
        ci_low = float(np.exp(theta_hat[1] - 1.96 * se_log[1]))
        ci_high = float(np.exp(theta_hat[1] + 1.96 * se_log[1]))

    best_params = _build_params(theta_hat)
    fit_traj = solve_collateral_radau(best_params, t_grid)

    return {
        "k_on_hat": float(fitted[0]),
        "k_cat_hat": float(fitted[1]),
        "km_hat": float(fitted[2]),
        "se_log": se_log,
        "fim_eigenvalues": np.linalg.eigvalsh(fim),
        "rmse": float(np.sqrt(rss / len(y_obs))),
        "profile_grid_k_cat": np.exp(grid_vals),
        "profile_delta_chi2": chi2_prof,
        "k_cat_ci95": (ci_low, ci_high),
        "fitted_fluorescence": fit_traj.fluorescence,
        "fitted_params": best_params,
    }


def compare_solvers(
    params: CollateralParams,
    t_eval: FloatArray,
    checker: Optional[Callable[[FloatArray], None]] = None,
) -> Dict[str, float]:
    """Compare Radau IIA vs Dormand-Prince RK45 solutions and mass errors."""
    traj_radau = solve_collateral_radau(params, t_eval)
    traj_rk45 = solve_collateral_rk45(params, t_eval)
    if checker is not None:
        checker(traj_radau.fluorescence)
    denom = max(float(np.max(np.abs(traj_radau.fluorescence))), 1.0)
    num = float(np.linalg.norm(traj_radau.fluorescence - traj_rk45.fluorescence))
    den = max(float(np.linalg.norm(traj_radau.fluorescence)), 1e-12)
    rel_l2 = num / den
    max_rel = float(np.max(np.abs(traj_radau.fluorescence - traj_rk45.fluorescence)) / denom)
    return {
        "rel_l2_diff": rel_l2,
        "max_rel_diff": max_rel,
        "radau_mass_err_rnp": traj_radau.mass_error_rnp,
        "radau_mass_err_target": traj_radau.mass_error_target,
        "radau_mass_err_reporter": traj_radau.mass_error_reporter,
        "rk45_mass_err_rnp": traj_rk45.mass_error_rnp,
        "rk45_mass_err_target": traj_rk45.mass_error_target,
        "rk45_mass_err_reporter": traj_rk45.mass_error_reporter,
    }
