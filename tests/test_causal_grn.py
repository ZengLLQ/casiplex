"""Unit tests for Perturb-seq EM, MIMOSCA, Mixscape, and NOTEARS causal GRN discovery."""

from __future__ import annotations

import numpy as np

from casiplex.causal_grn import (
    acyclicity_constraint,
    infer_causal_grn,
    notears_dag_fit,
    simulate_hill_grn_ode,
)
from casiplex.perturbseq import analyze_perturbseq, assign_guides_em, simulate_perturbseq


def test_acyclicity_gradient_finite_differences() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.35, size=(4, 4))
    np.fill_diagonal(w, 0.0)
    h0, grad = acyclicity_constraint(w)
    assert h0 > 0.0  # cyclic random matrix
    # Verify analytical gradient matches central finite differences
    eps = 1e-6
    fd = np.zeros_like(w)
    for i in range(4):
        for j in range(4):
            w_p = w.copy()
            w_m = w.copy()
            w_p[i, j] += eps
            w_m[i, j] -= eps
            fd[i, j] = (acyclicity_constraint(w_p)[0] - acyclicity_constraint(w_m)[0]) / (2.0 * eps)
    assert np.allclose(grad, fd, rtol=1e-4, atol=1e-5)

    # Strictly upper-triangular matrix must satisfy h(W) == 0
    w_dag = np.triu(w, 1)
    assert abs(acyclicity_constraint(w_dag)[0]) < 1e-12


def test_perturbseq_em_mimosca_and_mixscape() -> None:
    data = simulate_perturbseq(n_genes=6, cells_per_target=55, n_ntc_cells=90, escape_rate=0.30, seed=42)
    assigned, post = assign_guides_em(data.guide_umis)
    assert float(np.mean(assigned == data.true_assignment)) >= 0.96
    assert float(np.mean(post)) > 0.95

    res = analyze_perturbseq(data, seed=42)
    assert res.assignment_accuracy >= 0.96
    assert res.mixscape_auroc >= 0.80
    # Diagonal of debiased perturbation matrix should show strong negative knockdown
    assert float(np.mean(np.diag(res.debiased_beta))) < -1.5
    assert float(np.mean(np.diag(res.debiased_beta))) < float(np.mean(np.diag(res.mimosca_beta)))
    assert np.all(res.energy_qvalues <= 1.0)


def test_interventional_notears_and_hill_ode() -> None:
    data = simulate_perturbseq(n_genes=6, cells_per_target=55, n_ntc_cells=90, seed=42)
    ps = analyze_perturbseq(data, seed=42)
    grn = infer_causal_grn(data, ps.assigned_guide, escaped_mask=ps.mixscape_escaped_mask)
    assert grn.acyclicity_int < 1e-5
    assert grn.acyclicity_obs < 1e-5
    assert grn.metrics_int["f1"] >= 0.55

    # Direct synthetic sanity check: 3-node chain 0 -> 1 -> 2 with interventions
    rng = np.random.default_rng(11)
    w_true = np.array([[0.0, 0.9, 0.0], [0.0, 0.0, -0.8], [0.0, 0.0, 0.0]])
    n = 300
    x = np.zeros((n, 3))
    mask = np.ones((n, 3))
    for i in range(n):
        eps = rng.normal(0.0, 0.4, 3)
        tgt = i % 3
        mask[i, tgt] = 0.0
        for j in range(3):
            x[i, j] = -2.5 + eps[j] if j == tgt else float(x[i] @ w_true[:, j] + eps[j])
    w_hat, h_hat = notears_dag_fit(x, interventions=mask, lambda_l1=0.08, w_threshold=0.25)
    assert h_hat < 1e-6
    assert w_hat[0, 1] > 0.5 and w_hat[1, 2] < -0.4

    t_ode, y_ode = simulate_hill_grn_ode(w_hat, knockdown_gene=0, kd_strength=0.9)
    assert y_ode.shape == (len(t_ode), 3)
    assert y_ode[-1, 0] < y_ode[0, 0]  # target knocked down
    assert np.all(np.isfinite(y_ode)) and np.all(y_ode >= 0.0)
