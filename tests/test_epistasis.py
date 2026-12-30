"""Unit tests for dual-guide epistasis, limma EB, Soft-Impute, and spectral clustering."""

from __future__ import annotations

import numpy as np

from casiplex.epistasis import (
    analyze_dual_guide_epistasis,
    compute_interaction_metrics,
    limma_moderated_ttest,
    simulate_dual_guide_screen,
    soft_impute_completion,
    spectral_gi_clustering,
)


def test_interaction_metrics_analytic_identities() -> None:
    w_a = np.array([[0.8, 0.8]])
    w_b = np.array([[0.7, 0.7]])
    # Exactly multiplicative neutral double mutant -> Bliss == 0, HSA > 0
    w_ab_neut = w_a * w_b
    bliss, gi, hsa, loewe = compute_interaction_metrics(w_a, w_b, w_ab_neut, w_nt=1.0)
    assert np.allclose(bliss, 0.0, atol=1e-12)
    assert np.allclose(hsa, 0.56 - 0.7, atol=1e-12)
    assert gi.shape == w_a.shape and loewe.shape == w_a.shape

    # Strongly synthetic lethal pair -> negative Bliss & negative GI
    w_ab_sl = np.array([[0.20, 0.22]])
    bliss_sl, _, _, _ = compute_interaction_metrics(w_a, w_b, w_ab_sl, w_nt=1.0)
    assert float(np.mean(bliss_sl)) < -0.30


def test_limma_moderated_ttest() -> None:
    rng = np.random.default_rng(42)
    mat = rng.normal(0.0, 0.05, size=(40, 4))
    mat[:5] -= 0.35
    mod_t, pvals, d0, s02 = limma_moderated_ttest(mat)
    assert d0 > 0.0 and s02 > 0.0
    assert np.all(mod_t[:5] < -3.0)
    assert np.all(pvals[:5] < 0.02)


def test_soft_impute_recovers_low_rank_matrix() -> None:
    rng = np.random.default_rng(42)
    u = rng.normal(0.0, 0.6, size=(16, 2))
    true_mat = u @ u.T
    obs_mask = rng.random((16, 16)) > 0.25
    obs_mask = np.triu(obs_mask, 1)
    obs_mask = obs_mask | obs_mask.T
    np.fill_diagonal(obs_mask, True)
    completed = soft_impute_completion(true_mat, obs_mask, lam=0.05, max_iter=150, zero_diagonal=False)
    hold = (~obs_mask) & (~np.eye(16, dtype=bool))
    rmse_imp = float(np.sqrt(np.mean((completed[hold] - true_mat[hold]) ** 2)))
    rmse_zero = float(np.sqrt(np.mean(true_mat[hold] ** 2)))
    assert rmse_imp < rmse_zero * 0.40


def test_dual_guide_epistasis_pipeline_and_clustering() -> None:
    dg = simulate_dual_guide_screen(n_genes=16, n_replicates=4, n_pathways=4, seed=42)
    res = analyze_dual_guide_epistasis(dg, mask_fraction=0.25, n_clusters=4, seed=42)
    assert int(np.sum(res.synthetic_lethal_mask)) >= 8
    assert int(np.sum(res.buffering_mask)) >= 6
    assert res.fiedler_value > 0.0
    assert res.silhouette_score > 0.15
    assert len(res.pathway_enrichments) >= 4
    labels, fiedler, _ = spectral_gi_clustering(dg.true_gi_matrix, n_clusters=4, seed=42)
    assert len(np.unique(labels)) == 4 and fiedler > 0.0
