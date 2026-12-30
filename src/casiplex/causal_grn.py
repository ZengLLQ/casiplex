"""Interventional causal gene regulatory network (GRN) discovery via NOTEARS DAG optimization.

Infers directed acyclic transcriptional networks from single-cell Perturb-seq
expression profiles using:
  1. Matrix-exponential acyclicity constraint ``h(W) = tr(exp(W o W)) - d = 0``
     with exact analytical gradient ``grad h(W) = 2 (exp(W o W))^T o W``.
  2. Augmented Lagrangian L-BFGS-B optimization with split-variable L1 sparsity.
  3. Interventional likelihood masking incoming edges to the Cas13d-targeted gene
     in each droplet to break observational Markov equivalence classes.
  4. Precision-matrix partial correlation baseline (Fisher z-test).
  5. Nonlinear Hill-function ODE knockdown propagator for downstream dynamics.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import norm

from casiplex.cnv_correction import roc_auc_score_binary
from casiplex.models import BoolArray, CausalGRNResult, FloatArray, IntArray, PerturbSeqData


def acyclicity_constraint(w: FloatArray) -> Tuple[float, FloatArray]:
    """Compute NOTEARS matrix-exponential acyclicity ``h(W)`` and exact gradient.

    Args:
        w: Square weighted adjacency matrix of shape ``(d, d)``.

    Returns:
        Tuple ``(h_val, grad_h)`` where ``h_val == 0`` if and only if ``W`` is a DAG.
    """
    d = w.shape[0]
    m = w * w
    e_mat = expm(np.clip(m, 0.0, 20.0))
    h = float(np.trace(e_mat) - d)
    grad = 2.0 * (e_mat.T * w)
    return h, grad


def notears_dag_fit(
    expression: FloatArray,
    interventions: FloatArray | None = None,
    lambda_l1: float = 0.08,
    max_aug_iter: int = 12,
    h_tol: float = 1e-8,
    w_threshold: float = 0.20,
) -> Tuple[FloatArray, float]:
    """Fit a causal DAG ``W`` (edge ``i -> j`` stored at ``W[i, j]``) via NOTEARS.

    When ``interventions`` is supplied (binary matrix ``M`` of shape ``(n, d)``
    with ``M[s, j] = 0`` if gene ``j`` is directly perturbed by Cas13d in cell ``s``),
    the masked loss ``0.5 * sum_{s, j} M[s, j] * (X[s, j] - (X W)[s, j])^2 / n_j``
    identifies causal edge directionality beyond Markov equivalence.
    """
    x_raw = np.asarray(expression, dtype=np.float64)
    x = x_raw - np.mean(x_raw, axis=0, keepdims=True)
    n, d = x.shape

    if interventions is None:
        mask = np.ones((n, d), dtype=np.float64)
    else:
        mask = np.asarray(interventions, dtype=np.float64)
    col_counts = np.maximum(mask.sum(axis=0), 1.0)

    # Split variable representation W = W_pos - W_neg with W_pos, W_neg >= 0
    # and hard zero diagonal bounds preventing self-loops.
    bounds = []
    for _ in range(2):
        for i in range(d):
            for j in range(d):
                bounds.append((0.0, 0.0) if i == j else (0.0, 4.0))

    rho = 1.0
    alpha = 0.0
    w_est = np.zeros((d, d), dtype=np.float64)
    h_prev = math.inf

    for _outer in range(max_aug_iter):
        def _obj_and_grad(theta: FloatArray) -> Tuple[float, FloatArray]:
            w_pos = theta[: d * d].reshape(d, d)
            w_neg = theta[d * d :].reshape(d, d)
            w = w_pos - w_neg
            np.fill_diagonal(w, 0.0)

            resid = (x @ w - x) * mask
            inv_col = 1.0 / col_counts
            loss = 0.5 * float(np.sum((resid * resid) * inv_col[np.newaxis, :]))
            grad_w_loss = x.T @ (resid * inv_col[np.newaxis, :])

            h_val, grad_h = acyclicity_constraint(w)
            aug = 0.5 * rho * (h_val * h_val) + alpha * h_val
            grad_w = grad_w_loss + (rho * h_val + alpha) * grad_h

            total = loss + aug + lambda_l1 * float(np.sum(w_pos + w_neg))
            g_pos = grad_w + lambda_l1
            g_neg = -grad_w + lambda_l1
            return total, np.concatenate([g_pos.ravel(), g_neg.ravel()])

        w_pos0 = np.maximum(w_est, 0.0)
        w_neg0 = np.maximum(-w_est, 0.0)
        x0 = np.concatenate([w_pos0.ravel(), w_neg0.ravel()])

        res = minimize(
            _obj_and_grad,
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 150, "ftol": 1e-8},
        )
        w_new = res.x[: d * d].reshape(d, d) - res.x[d * d :].reshape(d, d)
        np.fill_diagonal(w_new, 0.0)
        h_new, _ = acyclicity_constraint(w_new)
        w_est = w_new

        if h_new <= h_tol or rho > 1e10:
            break
        if h_new > 0.25 * h_prev:
            rho *= 10.0
        else:
            alpha += rho * h_new
        h_prev = h_new

    h_raw, _ = acyclicity_constraint(w_est)
    # Threshold small spurious weights while retaining true DAG structure
    w_thr = w_est.copy()
    w_thr[np.abs(w_thr) < w_threshold] = 0.0
    h_final, _ = acyclicity_constraint(w_thr)
    _ = h_raw
    return w_thr, h_final


def partial_correlation_network(
    expression: FloatArray,
    alpha: float = 0.01,
    ridge: float = 1e-3,
) -> FloatArray:
    """Estimate undirected conditional-independence graph via precision matrix Fisher z-test."""
    x = np.asarray(expression, dtype=np.float64)
    n, d = x.shape
    cov = np.cov(x, rowvar=False) + ridge * np.eye(d)
    prec = np.linalg.inv(cov)
    diag = np.sqrt(np.maximum(np.diag(prec), 1e-12))
    pcorr = -prec / (diag[:, np.newaxis] * diag[np.newaxis, :])
    np.fill_diagonal(pcorr, 0.0)
    pcorr = np.clip(pcorr, -0.9999, 0.9999)

    z = np.sqrt(max(n - d - 1, 1)) * 0.5 * np.log((1.0 + pcorr) / (1.0 - pcorr))
    p_vals = 2.0 * (1.0 - norm.cdf(np.abs(z)))
    adj = np.where(p_vals < alpha, pcorr, 0.0)
    return adj


def evaluate_graph_metrics(
    w_pred: FloatArray, w_true: FloatArray, threshold: float = 0.15
) -> Dict[str, float]:
    """Compute directed SHD, Precision, Recall, F1, and AUROC against ground truth DAG."""
    d = w_true.shape[0]
    off_diag = ~np.eye(d, dtype=np.bool_)
    y_true = (np.abs(w_true[off_diag]) > threshold)
    y_pred = (np.abs(w_pred[off_diag]) > threshold)
    scores = np.abs(w_pred[off_diag])

    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    shd = fp + fn  # directed Structural Hamming Distance (missing + extra edges)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    auroc = roc_auc_score_binary(y_true, scores)
    return {
        "shd": float(shd),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auroc": float(auroc),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def simulate_hill_grn_ode(
    w_adj: FloatArray,
    knockdown_gene: int = 0,
    kd_strength: float = 0.85,
    t_end: float = 12.0,
    n_points: int = 49,
) -> Tuple[FloatArray, FloatArray]:
    """Propagate dynamic transcriptional response to a Cas13d knockdown via Hill ODEs.

    Each gene obeys ``dx_j/dt = basal_j + sum_i W_{ij} * x_i^2/(K^2+x_i^2) - gamma_j x_j``
    where ``gamma_target`` is elevated to model Cas13d mRNA degradation.
    """
    d = w_adj.shape[0]
    basal = np.full(d, 0.8, dtype=np.float64)
    gamma = np.full(d, 0.8, dtype=np.float64)
    gamma[knockdown_gene] = 0.8 * (1.0 + 6.0 * kd_strength)
    k_half = 0.7

    def _rhs(_t: float, x: FloatArray) -> FloatArray:
        xp = np.maximum(x, 0.0)
        act = (xp * xp) / (k_half * k_half + xp * xp)
        # Positive weights activate, negative weights repress smoothly
        reg_input = act @ w_adj
        synth = np.maximum(0.05, basal + 0.65 * np.tanh(reg_input))
        return synth - gamma * xp

    t_eval = np.linspace(0.0, t_end, n_points)
    y0 = np.full(d, 1.0, dtype=np.float64)
    sol = solve_ivp(_rhs, (0.0, t_end), y0, method="Radau", t_eval=t_eval, rtol=1e-7, atol=1e-9)
    return t_eval, sol.y.T


def infer_causal_grn(
    data: PerturbSeqData,
    assigned_guide: IntArray,
    escaped_mask: BoolArray | None = None,
    lambda_l1: float = 0.08,
) -> CausalGRNResult:
    """Compare observational NOTEARS, interventional NOTEARS, and PC partial correlation."""
    n_cells, d = data.expression.shape
    mask = np.ones((n_cells, d), dtype=np.float64)
    assign_int = np.asarray(assigned_guide, dtype=np.int64)
    esc = (
        np.zeros(n_cells, dtype=np.bool_)
        if escaped_mask is None
        else np.asarray(escaped_mask, dtype=np.bool_)
    )

    # Residualize cell-cycle/batch covariates before DAG discovery
    z_cov = np.column_stack([np.ones(n_cells, dtype=np.float64), data.covariates])
    q_mat, _ = np.linalg.qr(z_cov, mode="reduced")
    x_clean = data.expression - q_mat @ (q_mat.T @ data.expression)

    # For truly knocked-down cells, mask incoming edges into the Cas13d target gene
    for s in range(n_cells):
        g = int(assign_int[s])
        if 0 <= g < d and not esc[s]:
            mask[s, g] = 0.0

    # Observational fit uses NTC + unperturbed cells only (no do-operator information)
    ntc_mask = assign_int >= d
    x_obs = x_clean[ntc_mask] if np.sum(ntc_mask) >= 15 else x_clean
    w_obs, h_obs = notears_dag_fit(x_obs, interventions=None, lambda_l1=lambda_l1, w_threshold=0.22)
    w_int, h_int = notears_dag_fit(x_clean, interventions=mask, lambda_l1=lambda_l1, w_threshold=0.22)
    w_pc = partial_correlation_network(x_clean, alpha=0.01)

    m_obs = evaluate_graph_metrics(w_obs, data.true_adj)
    m_int = evaluate_graph_metrics(w_int, data.true_adj)
    m_pc = evaluate_graph_metrics(w_pc, data.true_adj)

    t_ode, y_ode = simulate_hill_grn_ode(w_int, knockdown_gene=0, kd_strength=0.85)

    return CausalGRNResult(
        gene_names=data.gene_names,
        w_observational=w_obs,
        w_interventional=w_int,
        w_partial_corr=w_pc,
        acyclicity_obs=h_obs,
        acyclicity_int=h_int,
        metrics_obs=m_obs,
        metrics_int=m_int,
        metrics_pc=m_pc,
        ode_time=t_ode,
        ode_knockdown_trajectories=y_ode,
    )
