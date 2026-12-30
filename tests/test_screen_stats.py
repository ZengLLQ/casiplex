"""Unit tests for pooled CRISPR screen statistics and CNV spline deconvolution."""

from __future__ import annotations

import numpy as np

from casiplex.cnv_correction import (
    deconvolve_cnv_bias,
    durbin_watson_stat,
    pava_isotonic_decreasing,
    roc_auc_score_binary,
    tv_1d_denoise_admm,
)
from casiplex.screen_stats import (
    analyze_pooled_screen,
    benjamini_hochberg,
    compute_gini,
    median_of_ratios_normalize,
    robust_rank_aggregation_rho,
    simulate_pooled_screen,
    storey_qvalues,
)


def test_gini_and_median_of_ratios_normalization() -> None:
    uniform = np.full(100, 50.0)
    assert abs(compute_gini(uniform)) < 1e-12
    skewed = np.zeros(100)
    skewed[0] = 1000.0
    assert compute_gini(skewed) > 0.95

    rng = np.random.default_rng(42)
    base = rng.uniform(50.0, 500.0, size=(50, 1))
    scaled = np.hstack([base, base * 2.5, base * 0.5])
    normed, sf = median_of_ratios_normalize(scaled)
    assert np.allclose(normed[:, 0], normed[:, 1], rtol=1e-2)
    assert sf[1] > sf[0] > sf[2]


def test_rra_fdr_and_storey_qvalues() -> None:
    rho_strong = robust_rank_aggregation_rho(np.array([0.01, 0.02, 0.03, 0.05]))
    rho_null = robust_rank_aggregation_rho(np.array([0.45, 0.55, 0.65, 0.75]))
    assert rho_strong < 1e-4
    assert rho_null > 0.2

    pvals = np.array([1e-5, 0.001, 0.02, 0.3, 0.6, 0.9])
    q_bh = benjamini_hochberg(pvals)
    assert np.all(q_bh >= pvals) and np.all(q_bh <= 1.0)
    q_st, pi0 = storey_qvalues(pvals)
    assert 0.1 <= pi0 <= 1.0
    assert np.all(q_st <= q_bh + 1e-12)


def test_pooled_screen_essential_separation() -> None:
    scr = simulate_pooled_screen(n_genes=80, guides_per_gene=4, n_cell_lines=4, seed=42)
    res = analyze_pooled_screen(scr, seed=42)
    ess_bf = [res.gene_bayes_factor[i] for i, g in enumerate(res.gene_names) if g.startswith("ESS_")]
    gen_bf = [res.gene_bayes_factor[i] for i, g in enumerate(res.gene_names) if g.startswith("GEN_")]
    assert float(np.mean(ess_bf)) > float(np.mean(gen_bf)) + 3.0
    assert np.all(res.guide_dispersions > 0.0)


def test_pava_tv1d_and_roc_auc() -> None:
    y = np.array([1.0, 2.0, 0.5, 0.8, -1.0, -0.4])
    z = pava_isotonic_decreasing(y)
    assert np.all(np.diff(z) <= 1e-12)

    step = np.concatenate([np.zeros(12), np.full(10, -2.0), np.zeros(12)])
    rng = np.random.default_rng(42)
    noisy = step + rng.normal(0.0, 0.15, size=step.size)
    den = tv_1d_denoise_admm(noisy, lam=0.8)
    assert float(np.std(np.diff(den))) < float(np.std(np.diff(noisy)))

    labels = np.array([True, True, False, False])
    assert roc_auc_score_binary(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert 0.0 <= durbin_watson_stat(noisy) <= 4.0


def test_cnv_deconvolution_lifts_roc_auc() -> None:
    scr = simulate_pooled_screen(n_genes=80, guides_per_gene=4, n_cell_lines=4, seed=42)
    stats = analyze_pooled_screen(scr, seed=42)
    cnv = deconvolve_cnv_bias(scr, stats.guide_lfc)
    assert cnv.roc_auc_corrected >= 0.90
    assert cnv.roc_auc_corrected > cnv.roc_auc_raw + 0.05
    assert cnv.variance_explained > 0.35
    assert len(cnv.breakpoints) >= 1
    assert np.all(np.diff(cnv.cn_curves, axis=1) <= 1e-9)
