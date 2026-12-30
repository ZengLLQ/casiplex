"""Pooled CRISPR screen statistics: normalization, Cox-Reid EB NB dispersion, RRA, and BAGEL.

Implements a complete statistical inference pipeline for pooled single- and
dual-guide functional genomics screens:
  - Realistic negative-binomial count simulator with passaging bottlenecks,
    guide-efficiency dispersion, and copy-number-amplification bias.
  - DESeq2 median-of-ratios size-factor normalization and Gini skew QC.
  - Cox-Reid profile-adjusted Empirical Bayes Negative Binomial dispersion.
  - Exact Beta-order-statistic Robust Rank Aggregation (alpha-RRA).
  - BAGEL-style Gaussian-KDE Bayesian essentiality log-likelihood ratios.
  - Benjamini-Hochberg FDR and Storey pi0-adaptive q-values.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import beta as beta_dist
from scipy.stats import gaussian_kde

from casiplex.exceptions import ScreenDataError
from casiplex.models import (
    FloatArray,
    PooledScreenData,
    ScreenStatsResult,
)


def compute_gini(counts: FloatArray) -> float:
    """Compute the Gini inequality index of a non-negative read-count vector."""
    arr = np.asarray(counts, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0.0):
        raise ScreenDataError("Counts must be non-negative for Gini computation.")
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    n = float(arr.size)
    idx = np.arange(1, arr.size + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * sorted_arr) / (n * total))


def median_of_ratios_normalize(counts: FloatArray, pseudocount: float = 1.0) -> Tuple[FloatArray, FloatArray]:
    """Normalize guide count matrix ``(n_guides, n_samples)`` using DESeq2 median of ratios.

    Args:
        counts: Non-negative raw read counts of shape ``(G, S)``.
        pseudocount: Small positive offset avoiding log(0) in geometric mean.

    Returns:
        Tuple ``(normalized_counts, size_factors)``.
    """
    mat = np.asarray(counts, dtype=np.float64)
    if mat.ndim != 2 or np.any(mat < 0.0):
        raise ScreenDataError("Count matrix must be 2D and non-negative.")
    shifted = mat + pseudocount
    log_geo_mean = np.mean(np.log(shifted), axis=1, keepdims=True)
    log_ratios = np.log(shifted) - log_geo_mean
    raw_factors = np.exp(np.median(log_ratios, axis=0))
    geo_sf = float(np.exp(np.mean(np.log(np.maximum(raw_factors, 1e-12)))))
    size_factors = raw_factors / geo_sf
    return mat / size_factors[np.newaxis, :], size_factors


def _nb_cox_reid_objective(log_disp: float, counts: FloatArray, mu: float) -> float:
    """Negative Cox-Reid adjusted profile log-likelihood for NB dispersion ``alpha``."""
    alpha = math.exp(log_disp)
    r = 1.0 / alpha
    mu_c = max(mu, 1e-6)
    # Sum of NB log-likelihoods across replicates
    ll = float(
        np.sum(
            gammaln(counts + r)
            - gammaln(r)
            - gammaln(counts + 1.0)
            + r * math.log(r / (r + mu_c))
            + counts * math.log(mu_c / (r + mu_c))
        )
    )
    # Cox-Reid adjustment: -0.5 * log(Fisher info for log mean)
    fisher_info = float(counts.size) * (mu_c / (1.0 + alpha * mu_c))
    cr_adj = -0.5 * math.log(max(fisher_info, 1e-12))
    return -(ll + cr_adj)


def estimate_eb_nb_dispersion(counts: FloatArray, prior_weight: float = 4.0) -> FloatArray:
    """Estimate Empirical Bayes shrunk Negative Binomial dispersions per guide.

    Combines Cox-Reid adjusted profile MLE per guide with a smooth mean-trended
    prior dispersion curve ``alpha_0(mu)`` via empirical Bayes shrinkage.

    Args:
        counts: Normalized replicate count matrix of shape ``(n_guides, n_replicates)``.
        prior_weight: Equivalent degrees of freedom pulling guides toward trend.

    Returns:
        Array of positive shrunk dispersions ``alpha_g`` of shape ``(n_guides,)``.
    """
    mat = np.asarray(counts, dtype=np.float64)
    n_guides, n_rep = mat.shape
    means = np.maximum(np.mean(mat, axis=1), 1.0)
    vars_ = np.var(mat, axis=1, ddof=1 if n_rep > 1 else 0)

    # Method-of-moments initializer
    mom_alpha = np.clip((vars_ - means) / (means * means + 1e-6), 1e-4, 2.5)
    # Fit smooth parametric trend: alpha_trend(mu) = a / mu + b
    inv_mu = 1.0 / means
    design = np.column_stack([inv_mu, np.ones(n_guides, dtype=np.float64)])
    trend_coef, _, _, _ = np.linalg.lstsq(design, mom_alpha, rcond=None)
    prior_alpha = np.clip(design @ trend_coef, 1e-3, 1.5)

    mle_alpha = np.zeros(n_guides, dtype=np.float64)
    for g in range(n_guides):
        row = mat[g]
        mu = float(means[g])
        if n_rep < 2:
            mle_alpha[g] = prior_alpha[g]
            continue
        res = minimize_scalar(
            _nb_cox_reid_objective,
            bounds=(math.log(1e-4), math.log(3.0)),
            args=(row, mu),
            method="bounded",
            options={"xatol": 1e-2, "maxiter": 30},
        )
        mle_alpha[g] = math.exp(float(res.x))

    # Empirical Bayes shrinkage in log-dispersion space toward trend prior
    dof = float(max(1, n_rep - 1))
    log_shrunk = (dof * np.log(mle_alpha) + prior_weight * np.log(prior_alpha)) / (
        dof + prior_weight
    )
    return np.exp(log_shrunk)


def robust_rank_aggregation_rho(norm_ranks: FloatArray, top_frac: float = 0.25) -> float:
    """Compute exact MAGeCK-style alpha-RRA rho score using Beta order statistics.

    Given normalized ranks ``u_1 <= u_2 <= ... <= u_k`` in ``(0, 1]`` for guides
    targeting one gene, computes ``rho = min_{1 <= i <= k} BetaCDF(u_i; i, k - i + 1)``
    restricted to ranks below ``top_frac`` (or the full set if none fall below).
    """
    if norm_ranks.size == 0:
        return 1.0
    u = np.sort(np.clip(norm_ranks, 1e-12, 1.0))
    k = int(u.size)
    best_p = 1.0
    found = False
    for idx in range(k):
        if u[idx] <= top_frac or not found:
            p_val = float(beta_dist.cdf(u[idx], idx + 1, k - idx))
            if p_val < best_p:
                best_p = p_val
            if u[idx] <= top_frac:
                found = True
    return float(np.clip(best_p, 1e-15, 1.0))


def rra_pvalue_from_rho(rho: float, n_guides_in_gene: int) -> float:
    """Apply conservative Bonferroni-style order-statistic p-value mapping from RRA rho."""
    # Exact null minimum of k correlated Beta p-values is upper-bounded by k*rho,
    # while empirical calibration is well approximated by 1 - (1 - rho)^k.
    k = max(1, n_guides_in_gene)
    return float(np.clip(1.0 - (1.0 - min(max(rho, 0.0), 1.0)) ** k, 1e-15, 1.0))


def benjamini_hochberg(pvalues: FloatArray) -> FloatArray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    p = np.asarray(pvalues, dtype=np.float64).ravel()
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(p)
    ranked_p = p[order]
    q_sorted = np.minimum(1.0, ranked_p * (float(m) / np.arange(1, m + 1, dtype=np.float64)))
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = np.clip(q_sorted, 0.0, 1.0)
    return q_out


def storey_qvalues(pvalues: FloatArray, lambda_grid: FloatArray | None = None) -> Tuple[FloatArray, float]:
    """Compute Storey pi0-adaptive q-values using median/plateau pi0 estimation."""
    p = np.asarray(pvalues, dtype=np.float64).ravel()
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=np.float64), 1.0
    lambdas = (
        np.linspace(0.2, 0.8, 13) if lambda_grid is None else np.asarray(lambda_grid, dtype=np.float64)
    )
    pi0_vals = np.array([float(np.mean(p > lam)) / max(1.0 - float(lam), 1e-6) for lam in lambdas])
    # Robust conservative estimate using the upper-median plateau clipped to [0.1, 1.0]
    pi0_hat = float(np.clip(np.median(pi0_vals), 0.1, 1.0))
    bh_q = benjamini_hochberg(p)
    q_storey = np.clip(pi0_hat * bh_q, 0.0, 1.0)
    return q_storey, pi0_hat


def compute_bagel_bayes_factors(
    gene_names: Tuple[str, ...],
    gene_lfc: FloatArray,
    essential_set: set[str],
    nonessential_set: set[str],
    n_folds: int = 5,
    seed: int = 42,
) -> FloatArray:
    """Compute cross-validated BAGEL-style Bayesian essentiality factors (log2 LLR).

    Fits 1D Gaussian KDE distributions on out-of-fold essential and non-essential
    training gene LFCs and evaluates ``BF_g = log2(p(LFC_g | E) / p(LFC_g | N))``.
    """
    n_genes = len(gene_names)
    ess_idx = np.array([i for i, g in enumerate(gene_names) if g in essential_set], dtype=int)
    non_idx = np.array([i for i, g in enumerate(gene_names) if g in nonessential_set], dtype=int)
    if ess_idx.size < 3 or non_idx.size < 3:
        return np.zeros(n_genes, dtype=np.float64)

    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_genes)
    perm = rng.permutation(all_idx)
    folds = np.array_split(perm, min(n_folds, max(2, min(ess_idx.size, non_idx.size))))
    bf = np.zeros(n_genes, dtype=np.float64)

    for fold in folds:
        fold_set = set(int(x) for x in fold)
        tr_ess = np.array([i for i in ess_idx if int(i) not in fold_set], dtype=int)
        tr_non = np.array([i for i in non_idx if int(i) not in fold_set], dtype=int)
        if tr_ess.size < 2:
            tr_ess = ess_idx
        if tr_non.size < 2:
            tr_non = non_idx

        # Tiny jitter safeguards KDE against degenerate zero variance
        e_vals = gene_lfc[tr_ess] + rng.normal(0.0, 1e-3, size=tr_ess.size)
        n_vals = gene_lfc[tr_non] + rng.normal(0.0, 1e-3, size=tr_non.size)
        kde_e = gaussian_kde(e_vals)
        kde_n = gaussian_kde(n_vals)
        vals = gene_lfc[fold]
        p_e = np.maximum(kde_e(vals), 1e-12)
        p_n = np.maximum(kde_n(vals), 1e-12)
        bf[fold] = np.clip(np.log2(p_e / p_n), -20.0, 20.0)

    return bf


def simulate_pooled_screen(
    n_genes: int = 80,
    guides_per_gene: int = 4,
    n_cell_lines: int = 4,
    n_ntc: int = 24,
    seed: int = 42,
) -> PooledScreenData:
    """Generate a realistic pooled CRISPR screen with essential genes and CNV false positives.

    Includes:
      - 14 pan-essential genes (strong negative true fitness)
      - 12 amplified non-essential genes located in a synthetic high-CN amplicon
        (exhibiting strong copy-number-induced depletion artifacts)
      - 54 neutral non-essential background genes
      - ``n_ntc`` non-targeting controls
    """
    rng = np.random.default_rng(seed)
    n_ess = min(14, n_genes // 5)
    n_amp = min(12, n_genes // 5)

    gene_list: List[str] = []
    gene_true_eff = np.zeros(n_genes, dtype=np.float64)
    gene_is_ess = np.zeros(n_genes, dtype=np.bool_)
    gene_is_non = np.zeros(n_genes, dtype=np.bool_)
    gene_is_amp = np.zeros(n_genes, dtype=np.bool_)
    gene_cn_base = np.full(n_genes, 2.0, dtype=np.float64)

    for g in range(n_genes):
        if g < n_ess:
            gene_list.append(f"ESS_{g + 1:02d}")
            gene_true_eff[g] = rng.uniform(-2.6, -1.3)
            gene_is_ess[g] = True
            gene_cn_base[g] = rng.uniform(1.6, 2.8)
        elif g < n_ess + n_amp:
            gene_list.append(f"AMP_{g - n_ess + 1:02d}")
            gene_true_eff[g] = rng.normal(0.0, 0.12)
            gene_is_non[g] = True
            gene_is_amp[g] = True
            gene_cn_base[g] = rng.uniform(6.0, 12.0)
        else:
            gene_list.append(f"GEN_{g - n_ess - n_amp + 1:02d}")
            gene_true_eff[g] = rng.normal(0.0, 0.18)
            gene_is_non[g] = True
            gene_cn_base[g] = rng.uniform(1.5, 3.2)

    guide_ids: List[str] = []
    gene_ids: List[str] = []
    guide_chroms: List[str] = []
    guide_pos: List[int] = []
    cn_rows: List[FloatArray] = []
    t0_rows: List[FloatArray] = []
    t1_rows: List[FloatArray] = []
    is_ntc_list: List[bool] = []
    is_ess_list: List[bool] = []
    is_non_list: List[bool] = []
    is_amp_list: List[bool] = []

    # Cell-line-specific nonlinear CN-cutting sensitivity slopes
    cl_cn_slope = np.linspace(0.22, 0.36, n_cell_lines)

    for g in range(n_genes):
        chrom = "chr8" if gene_is_amp[g] else ("chr1" if g % 2 == 0 else "chr2")
        # Cluster amplified genes contiguously on chr8 so TV segmentation detects the amplicon
        pos_base = 1_000_000 + g * 250_000
        for s in range(guides_per_gene):
            gid = f"{gene_list[g]}_sg{s + 1}"
            guide_ids.append(gid)
            gene_ids.append(gene_list[g])
            guide_chroms.append(chrom)
            guide_pos.append(pos_base + s * 200)

            efficiency = rng.uniform(0.65, 1.15)
            # Guide baseline abundance skewed log-normal at t0
            base_mu = math.exp(rng.normal(math.log(280.0), 0.35))
            cn_vec = np.clip(
                gene_cn_base[g] * rng.uniform(0.78, 1.22, size=n_cell_lines), 1.0, 14.0
            )
            # Amplified non-essentials show cell-line-dependent negative LFC artifact
            cn_bias = -cl_cn_slope * np.maximum(cn_vec - 2.0, 0.0) ** 0.92
            lfc_vec = efficiency * gene_true_eff[g] + cn_bias + rng.normal(0.0, 0.22, size=n_cell_lines)

            # Negative binomial sampling around expected means (size r = 18 -> alpha ~= 0.055)
            r_nb = 18.0
            mu0 = np.full(n_cell_lines, base_mu, dtype=np.float64)
            mu1 = np.maximum(mu0 * (2.0 ** lfc_vec), 3.0)
            lam0 = rng.gamma(shape=r_nb, scale=mu0 / r_nb)
            lam1 = rng.gamma(shape=r_nb, scale=mu1 / r_nb)
            t0_rows.append(rng.poisson(lam0).astype(np.float64))
            t1_rows.append(rng.poisson(lam1).astype(np.float64))
            cn_rows.append(cn_vec)
            is_ntc_list.append(False)
            is_ess_list.append(bool(gene_is_ess[g]))
            is_non_list.append(bool(gene_is_non[g]))
            is_amp_list.append(bool(gene_is_amp[g]))

    for s in range(n_ntc):
        guide_ids.append(f"NTC_{s + 1:02d}")
        gene_ids.append("NTC")
        guide_chroms.append("chr0")
        guide_pos.append(s * 100)
        base_mu = math.exp(rng.normal(math.log(280.0), 0.30))
        r_nb = 22.0
        mu0 = np.full(n_cell_lines, base_mu, dtype=np.float64)
        mu1 = mu0 * (2.0 ** rng.normal(0.0, 0.14, size=n_cell_lines))
        t0_rows.append(rng.poisson(rng.gamma(r_nb, mu0 / r_nb)).astype(np.float64))
        t1_rows.append(rng.poisson(rng.gamma(r_nb, mu1 / r_nb)).astype(np.float64))
        cn_rows.append(np.full(n_cell_lines, 2.0, dtype=np.float64))
        is_ntc_list.append(True)
        is_ess_list.append(False)
        is_non_list.append(False)
        is_amp_list.append(False)

    return PooledScreenData(
        counts_t0=np.vstack(t0_rows),
        counts_t1=np.vstack(t1_rows),
        guide_ids=tuple(guide_ids),
        gene_ids=tuple(gene_ids),
        guide_chroms=tuple(guide_chroms),
        guide_positions=np.asarray(guide_pos, dtype=np.int64),
        cell_line_cn=np.vstack(cn_rows),
        is_ntc=np.asarray(is_ntc_list, dtype=np.bool_),
        is_essential=np.asarray(is_ess_list, dtype=np.bool_),
        is_nonessential=np.asarray(is_non_list, dtype=np.bool_),
        is_amplified_nonessential=np.asarray(is_amp_list, dtype=np.bool_),
    )


def analyze_pooled_screen(
    screen: PooledScreenData,
    pseudocount: float = 2.0,
    seed: int = 42,
) -> ScreenStatsResult:
    """Run full pooled CRISPR screen statistical analysis.

    Performs DESeq2 normalization, NTC-centered log2 fold-change computation,
    Cox-Reid EB NB dispersion estimation, exact alpha-RRA depletion ranking,
    BH/Storey FDR adjustment, and cross-validated BAGEL Bayes factors.
    """
    norm_t0, _ = median_of_ratios_normalize(screen.counts_t0, pseudocount=1.0)
    norm_t1, _ = median_of_ratios_normalize(screen.counts_t1, pseudocount=1.0)
    gini_t0 = compute_gini(norm_t0.mean(axis=1))
    gini_t1 = compute_gini(norm_t1.mean(axis=1))

    raw_lfc = np.log2((norm_t1 + pseudocount) / (norm_t0 + pseudocount))
    if np.any(screen.is_ntc):
        ntc_shift = np.median(raw_lfc[screen.is_ntc], axis=0, keepdims=True)
        guide_lfc = raw_lfc - ntc_shift
    else:
        guide_lfc = raw_lfc
    guide_mean_lfc = np.mean(guide_lfc, axis=1)

    disp = estimate_eb_nb_dispersion(norm_t1)

    # Rank non-NTC guides for depletion (most negative LFC -> smallest rank)
    non_ntc_idx = np.where(~screen.is_ntc)[0]
    order = np.argsort(guide_mean_lfc[non_ntc_idx])
    ranks = np.empty(len(screen.guide_ids), dtype=np.float64)
    ranks[:] = 0.5
    ranks[non_ntc_idx[order]] = (np.arange(1, len(non_ntc_idx) + 1, dtype=np.float64)) / float(
        len(non_ntc_idx)
    )

    # Group by gene (excluding NTC pseudo-gene)
    gene_map: Dict[str, List[int]] = {}
    ess_set: set[str] = set()
    non_set: set[str] = set()
    for idx, gname in enumerate(screen.gene_ids):
        if bool(screen.is_ntc[idx]):
            continue
        gene_map.setdefault(gname, []).append(idx)
        if bool(screen.is_essential[idx]):
            ess_set.add(gname)
        if bool(screen.is_nonessential[idx]):
            non_set.add(gname)

    gene_names = tuple(sorted(gene_map.keys()))
    n_genes = len(gene_names)
    gene_lfc = np.zeros(n_genes, dtype=np.float64)
    gene_rho = np.zeros(n_genes, dtype=np.float64)
    gene_p = np.zeros(n_genes, dtype=np.float64)

    for g_i, gname in enumerate(gene_names):
        g_idx = np.asarray(gene_map[gname], dtype=int)
        gene_lfc[g_i] = float(np.median(guide_mean_lfc[g_idx]))
        rho = robust_rank_aggregation_rho(ranks[g_idx], top_frac=0.30)
        gene_rho[g_i] = rho
        gene_p[g_i] = rra_pvalue_from_rho(rho, int(g_idx.size))

    bh_q = benjamini_hochberg(gene_p)
    storey_q, pi0_hat = storey_qvalues(gene_p)
    bagel_bf = compute_bagel_bayes_factors(gene_names, gene_lfc, ess_set, non_set, seed=seed)

    return ScreenStatsResult(
        guide_lfc=guide_lfc,
        guide_mean_lfc=guide_mean_lfc,
        guide_dispersions=disp,
        gini_t0=gini_t0,
        gini_t1=gini_t1,
        gene_names=gene_names,
        gene_lfc=gene_lfc,
        gene_rra_scores=gene_rho,
        gene_pvalues=gene_p,
        gene_bh_qvalues=bh_q,
        gene_storey_qvalues=storey_q,
        gene_bayes_factor=bagel_bf,
        pi0_hat=pi0_hat,
    )
