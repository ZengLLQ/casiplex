"""Global uncertainty quantification: Saltelli-Jansen Sobol indices and Morris screening.

Decomposes output variance of Cas13d diagnostic collateral fluorescence yield
(or any arbitrary black-box scientific model) across uncertain biophysical and
kinetic parameters:
  - First-order Sobol index ``S_i = Var[E(Y | X_i)] / Var[Y]``
  - Total-order Sobol index ``S_Ti = E[Var(Y | X_~i)] / Var[Y]`` (Jansen 1999)
  - Bootstrap 95% confidence intervals on ``S_i`` and ``S_Ti``
  - Morris elementary-effects trajectories reporting ``(mu*, sigma)``
"""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np

from casiplex.collateral_kinetics import solve_collateral_lsoda
from casiplex.models import CollateralParams, FloatArray, SensitivityReport


def jansen_sobol_indices(
    func: Callable[[FloatArray], float],
    bounds: Sequence[Tuple[float, float]],
    param_names: Sequence[str],
    n_base: int = 128,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> SensitivityReport:
    """Estimate first- and total-order Sobol indices using the Saltelli-Jansen estimator.

    Requires ``n_base * (k + 2)`` model evaluations where ``k = len(bounds)``.
    The Jansen (1999) estimator guarantees non-negative total-order variance
    estimates and fast convergence even for small ``n_base``.
    """
    k = len(bounds)
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo

    a_unit = rng.random((n_base, k))
    b_unit = rng.random((n_base, k))
    a_mat = lo + a_unit * span
    b_mat = lo + b_unit * span

    y_a = np.array([float(func(a_mat[r])) for r in range(n_base)], dtype=np.float64)
    y_b = np.array([float(func(b_mat[r])) for r in range(n_base)], dtype=np.float64)

    y_ab = np.zeros((k, n_base), dtype=np.float64)
    for i in range(k):
        ab = a_mat.copy()
        ab[:, i] = b_mat[:, i]
        for r in range(n_base):
            y_ab[i, r] = float(func(ab[r]))

    y_pool = np.concatenate([y_a, y_b])
    total_var = float(np.var(y_pool, ddof=1))
    denom = max(total_var, 1e-12)

    s1 = np.zeros(k, dtype=np.float64)
    st = np.zeros(k, dtype=np.float64)
    for i in range(k):
        # Saltelli-2010 first-order estimator: mean(y_b * (y_ab_i - y_a)) / Var(Y)
        s1[i] = float(np.mean(y_b * (y_ab[i] - y_a)) / denom)
        # Jansen-1999 total-order estimator: 0.5 * mean((y_a - y_ab_i)^2) / Var(Y)
        st[i] = float(0.5 * np.mean((y_a - y_ab[i]) ** 2) / denom)

    # Bootstrap confidence half-widths
    s1_boot = np.zeros((n_bootstrap, k), dtype=np.float64)
    st_boot = np.zeros((n_bootstrap, k), dtype=np.float64)
    for b_idx in range(n_bootstrap):
        idx = rng.integers(0, n_base, size=n_base)
        vb = max(float(np.var(np.concatenate([y_a[idx], y_b[idx]]), ddof=1)), 1e-12)
        for i in range(k):
            s1_boot[b_idx, i] = float(np.mean(y_b[idx] * (y_ab[i, idx] - y_a[idx])) / vb)
            st_boot[b_idx, i] = float(0.5 * np.mean((y_a[idx] - y_ab[i, idx]) ** 2) / vb)

    s1_ci = 1.96 * np.std(s1_boot, axis=0)
    st_ci = 1.96 * np.std(st_boot, axis=0)

    # Morris elementary effects screening (trajectory design)
    mu_star, sigma = morris_screening(func, bounds, n_trajectories=max(8, n_base // 16), seed=seed + 17)

    return SensitivityReport(
        param_names=tuple(param_names),
        sobol_s1=np.clip(s1, -0.1, 1.2),
        sobol_st=np.clip(st, 0.0, 1.5),
        sobol_s1_ci=s1_ci,
        sobol_st_ci=st_ci,
        morris_mu_star=mu_star,
        morris_sigma=sigma,
        output_mean=float(np.mean(y_pool)),
        output_std=float(np.std(y_pool, ddof=1)),
        n_base_samples=n_base,
    )


def morris_screening(
    func: Callable[[FloatArray], float],
    bounds: Sequence[Tuple[float, float]],
    n_trajectories: int = 12,
    levels: int = 6,
    seed: int = 42,
) -> Tuple[FloatArray, FloatArray]:
    """Compute Morris elementary-effects ``(mu_star, sigma)`` screening diagnostics."""
    k = len(bounds)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    delta = levels / (2.0 * (levels - 1))
    rng = np.random.default_rng(seed)

    effects: List[List[float]] = [[] for _ in range(k)]
    grid_vals = np.linspace(0.0, 1.0 - delta, max(2, levels // 2))

    for _ in range(n_trajectories):
        x_u = np.array([float(rng.choice(grid_vals)) for _ in range(k)], dtype=np.float64)
        y_prev = float(func(lo + x_u * span))
        order = rng.permutation(k)
        for dim in order:
            x_next = x_u.copy()
            step = delta if x_u[dim] + delta <= 1.0 + 1e-9 else -delta
            x_next[dim] = float(np.clip(x_u[dim] + step, 0.0, 1.0))
            actual_step = x_next[dim] - x_u[dim]
            if abs(actual_step) < 1e-9:
                continue
            y_next = float(func(lo + x_next * span))
            effects[int(dim)].append((y_next - y_prev) / actual_step)
            x_u = x_next
            y_prev = y_next

    mu_star = np.array([float(np.mean(np.abs(e))) if e else 0.0 for e in effects], dtype=np.float64)
    sigma = np.array(
        [float(np.std(e, ddof=1)) if len(e) > 1 else 0.0 for e in effects], dtype=np.float64
    )
    return mu_star, sigma


def analyze_cas13d_sensitivity(
    base_params: CollateralParams | None = None,
    n_base: int = 96,
    t_end_s: float = 300.0,
    seed: int = 42,
) -> SensitivityReport:
    """Run global Sobol + Morris UQ on 5 key Cas13d collateral kinetic parameters."""
    p0 = base_params or CollateralParams()
    names = ("k_on_nm_inv_s", "k_act_s", "k_cat_trans_s", "km_trans_nm", "k_decay_s")
    bounds = [
        (0.5 * p0.k_on_nm_inv_s, 1.5 * p0.k_on_nm_inv_s),
        (0.5 * p0.k_act_s, 1.5 * p0.k_act_s),
        (0.5 * p0.k_cat_trans_s, 1.5 * p0.k_cat_trans_s),
        (0.6 * p0.km_trans_nm, 1.4 * p0.km_trans_nm),
        (0.2 * p0.k_decay_s, 2.5 * p0.k_decay_s),
    ]
    t_eval = np.array([0.0, t_end_s], dtype=np.float64)

    def _model(theta: FloatArray) -> float:
        p = CollateralParams(
            k_on_nm_inv_s=float(theta[0]),
            k_off_s=p0.k_off_s,
            k_act_s=float(theta[1]),
            k_cis_s=p0.k_cis_s,
            k_cat_trans_s=float(theta[2]),
            km_trans_nm=float(theta[3]),
            k_decay_s=float(theta[4]),
            target_nm=p0.target_nm,
            rnp_nm=p0.rnp_nm,
            reporter_nm=p0.reporter_nm,
            fluorescence_gain=p0.fluorescence_gain,
        )
        traj = solve_collateral_lsoda(p, t_eval, rtol=1e-5, atol=1e-8)
        return float(traj.fluorescence[-1])

    return jansen_sobol_indices(_model, bounds, names, n_base=n_base, n_bootstrap=80, seed=seed)
