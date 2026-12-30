"""Combinatorial dual-guide epistasis, synthetic lethality, matrix completion, and clustering.

Implements:
  1. Four canonical genetic interaction models:
       - Bliss independence: ``W_AB - W_A * W_B / W_NT``
       - Multiplicative / GI epsilon residual against a quadratic baseline
       - Highest Single Agent (HSA): ``W_AB - min(W_A, W_B)``
       - Loewe dose-equivalence synergy using Cas13d knockdown strength curves
  2. Smyth limma Empirical Bayes moderated t-test (trigamma prior df estimation).
  3. Soft-Impute iterative SVD nuclear-norm minimization for sparse GI matrices.
  4. Normalized Graph Laplacian spectral clustering + Fiedler value + silhouette.
  5. Hypergeometric pathway enrichment with Benjamini-Hochberg FDR.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import polygamma
from scipy.stats import hypergeom
from scipy.stats import t as t_dist

from casiplex.models import BoolArray, DualGuideScreenData, EpistasisResult, FloatArray, IntArray
from casiplex.screen_stats import benjamini_hochberg


def simulate_dual_guide_screen(
    n_genes: int = 16,
    n_replicates: int = 4,
    n_pathways: int = 4,
    seed: int = 42,
) -> DualGuideScreenData:
    """Simulate a combinatorial dual-guide CRISPR screen with synthetic lethal complexes.

    Constructs ``n_pathways`` co-functional gene modules with realistic within-module
    buffering/epistatic suppression (positive GI) and cross-module synthetic
    lethal pairs (strong negative GI).
    """
    rng = np.random.default_rng(seed)
    genes = tuple(f"G{i + 1:02d}" for i in range(n_genes))
    pathway_labels = np.array([i % n_pathways for i in range(n_genes)], dtype=np.int64)

    # Plant ground-truth symmetric GI matrix
    true_gi = np.zeros((n_genes, n_genes), dtype=np.float64)
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            pi, pj = int(pathway_labels[i]), int(pathway_labels[j])
            if pi == pj:
                # Same complex -> mild buffering / masking epistasis (+GI)
                val = rng.uniform(0.14, 0.30)
            elif (pi, pj) in {(0, 1), (1, 0), (2, 3), (3, 2)}:
                # Redundant parallel pathways -> strong synthetic lethality (-GI)
                if rng.random() < 0.72:
                    val = rng.uniform(-0.48, -0.24)
                else:
                    val = rng.normal(0.0, 0.04)
            else:
                val = rng.normal(0.0, 0.04)
            true_gi[i, j] = val
            true_gi[j, i] = val

    # Single-gene fitness values W_i in [0.60, 1.05]
    single_w = rng.uniform(0.66, 1.00, size=n_genes)
    w_nt = 1.0

    pairs_a: List[int] = []
    pairs_b: List[int] = []
    w_a_rows: List[FloatArray] = []
    w_b_rows: List[FloatArray] = []
    w_ab_rows: List[FloatArray] = []
    kd_a_rows: List[FloatArray] = []
    kd_b_rows: List[FloatArray] = []

    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            pairs_a.append(i)
            pairs_b.append(j)
            wa_mu = float(single_w[i])
            wb_mu = float(single_w[j])
            gi = float(true_gi[i, j])
            # Multiplicative baseline plus subtle quadratic curvature + planted GI
            expected = wa_mu * wb_mu / w_nt + 0.04 * (1.0 - wa_mu) * (1.0 - wb_mu)
            wab_mu = float(np.clip(expected + gi, 0.05, 1.25))

            w_a_rows.append(np.clip(wa_mu + rng.normal(0.0, 0.035, size=n_replicates), 0.05, 1.3))
            w_b_rows.append(np.clip(wb_mu + rng.normal(0.0, 0.035, size=n_replicates), 0.05, 1.3))
            w_ab_rows.append(np.clip(wab_mu + rng.normal(0.0, 0.045, size=n_replicates), 0.03, 1.3))
            kd_a_rows.append(rng.uniform(0.65, 0.96, size=n_replicates))
            kd_b_rows.append(rng.uniform(0.65, 0.96, size=n_replicates))

    return DualGuideScreenData(
        genes=genes,
        pair_gene_a=np.asarray(pairs_a, dtype=np.int64),
        pair_gene_b=np.asarray(pairs_b, dtype=np.int64),
        w_a=np.vstack(w_a_rows),
        w_b=np.vstack(w_b_rows),
        w_ab=np.vstack(w_ab_rows),
        w_nt=w_nt,
        kd_a=np.vstack(kd_a_rows),
        kd_b=np.vstack(kd_b_rows),
        true_gi_matrix=true_gi,
        pathway_labels=pathway_labels,
    )


def compute_interaction_metrics(
    w_a: FloatArray,
    w_b: FloatArray,
    w_ab: FloatArray,
    w_nt: float = 1.0,
    kd_a: FloatArray | None = None,
    kd_b: FloatArray | None = None,
) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute Bliss, multiplicative GI residual, HSA, and Loewe synergy scores.

    Negative scores indicate synthetic lethality / synergy (stronger growth
    defect than expected); positive scores indicate buffering / epistasis.
    """
    bliss = w_ab - (w_a * w_b) / max(w_nt, 1e-9)
    hsa = w_ab - np.minimum(w_a, w_b)

    # Fit quadratic expected baseline f(w_a, w_b) via IRLS-like weighted ridge regression
    x_pred = np.column_stack(
        [
            np.ones(w_a.size, dtype=np.float64),
            w_a.ravel() * w_b.ravel(),
            (w_nt - w_a.ravel()) * (w_nt - w_b.ravel()),
        ]
    )
    y_flat = w_ab.ravel()
    coef = np.linalg.solve(x_pred.T @ x_pred + 1e-2 * np.eye(3), x_pred.T @ y_flat)
    expected_gi = (x_pred @ coef).reshape(w_ab.shape)
    gi_scores = w_ab - expected_gi

    # Loewe-style dose equivalence using normalized knockdown strengths (if provided)
    if kd_a is not None and kd_b is not None:
        da = np.clip(kd_a, 0.05, 0.99)
        db = np.clip(kd_b, 0.05, 0.99)
        effect_a = np.maximum(w_nt - w_a, 1e-4)
        effect_b = np.maximum(w_nt - w_b, 1e-4)
        effect_ab = np.maximum(w_nt - w_ab, 1e-4)
        # Estimate equivalent single-guide dose for observed combined effect
        ci = 0.5 * (da * (effect_a / effect_ab) + db * (effect_b / effect_ab))
        # Map combination index CI < 1 -> negative synergy, CI > 1 -> positive buffering
        loewe = np.log2(np.clip(ci, 0.08, 12.0)) * 0.25
    else:
        loewe = bliss.copy()

    return bliss, gi_scores, hsa, loewe


def limma_moderated_ttest(sample_matrix: FloatArray) -> Tuple[FloatArray, FloatArray, float, float]:
    """Smyth (2004) limma Empirical Bayes moderated one-sample t-test.

    Estimates prior degrees of freedom ``d_0`` and prior variance ``s_0^2`` by
    matching the distribution of ``log(s_g^2)`` to a scaled Fisher-z distribution
    via exact trigamma inversion.

    Args:
        sample_matrix: Replicate interaction matrix of shape ``(n_pairs, n_reps)``.

    Returns:
        Tuple ``(moderated_t, two_sided_pvalues, d0_hat, s0_sq_hat)``.
    """
    mat = np.asarray(sample_matrix, dtype=np.float64)
    n_pairs, n_rep = mat.shape
    df = max(1, n_rep - 1)
    means = np.mean(mat, axis=1)
    if n_rep < 2:
        se = np.full(n_pairs, max(float(np.std(means)), 1e-3))
        t_stat = means / se
        p_vals = 2.0 * (1.0 - t_dist.cdf(np.abs(t_stat), df=1))
        return t_stat, p_vals, 1.0, float(np.mean(se ** 2))

    s2 = np.maximum(np.var(mat, axis=1, ddof=1), 1e-8)
    z = np.log(s2)
    z_bar = float(np.mean(z))
    z_var = float(np.var(z, ddof=1)) if n_pairs > 1 else 0.5

    # Match z_var = trigamma(df/2) + trigamma(d0/2)
    target_tri = z_var - float(polygamma(1, df / 2.0))
    if target_tri <= 1e-4:
        d0 = 100.0
    else:
        res = minimize_scalar(
            lambda d: (float(polygamma(1, d / 2.0)) - target_tri) ** 2,
            bounds=(0.5, 200.0),
            method="bounded",
        )
        d0 = float(res.x)

    log_s02 = (
        z_bar
        - float(polygamma(0, df / 2.0))
        + float(polygamma(0, d0 / 2.0))
        + math.log(df / d0)
    )
    s02 = float(np.clip(math.exp(log_s02), 1e-8, 1e2))
    s2_post = (d0 * s02 + df * s2) / (d0 + df)

    mod_t = means / np.sqrt(s2_post / float(n_rep))
    p_vals = 2.0 * (1.0 - t_dist.cdf(np.abs(mod_t), df=d0 + df))
    return mod_t, np.clip(p_vals, 1e-15, 1.0), d0, s02


def soft_impute_completion(
    matrix_obs: FloatArray,
    observed_mask: BoolArray,
    lam: float = 0.35,
    max_iter: int = 80,
    tol: float = 1e-5,
    zero_diagonal: bool = False,
) -> FloatArray:
    """Complete a sparse symmetric GI matrix using Soft-Impute nuclear-norm minimization.

    Alternates replacing unobserved entries with the current low-rank estimate
    and applying singular-value soft-thresholding ``max(sigma_k - lam, 0)``.
    """
    mat = np.zeros_like(matrix_obs, dtype=np.float64)
    obs = np.asarray(observed_mask, dtype=np.bool_)
    mat[obs] = matrix_obs[obs]

    z = mat.copy()
    for _ in range(max_iter):
        work = z.copy()
        work[obs] = mat[obs]
        # Enforce symmetry throughout iterates
        work = 0.5 * (work + work.T)
        u, s, vt = np.linalg.svd(work, full_matrices=False)
        s_shrunk = np.maximum(s - lam, 0.0)
        z_new = (u * s_shrunk) @ vt
        z_new = 0.5 * (z_new + z_new.T)
        if zero_diagonal:
            np.fill_diagonal(z_new, 0.0)
        if np.linalg.norm(z_new - z) < tol * (1.0 + np.linalg.norm(z)):
            z = z_new
            break
        z = z_new
    if zero_diagonal:
        np.fill_diagonal(z, 0.0)
    return z


def _kmeans_lloyd(x: FloatArray, k: int, n_init: int = 8, seed: int = 42) -> IntArray:
    """Deterministic multi-start k-means++ clustering returning integer labels."""
    n = x.shape[0]
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    best_labels = np.zeros(n, dtype=np.int64)
    best_inertia = math.inf

    for _ in range(n_init):
        # k-means++ seeding
        centers = np.empty((k, x.shape[1]), dtype=np.float64)
        centers[0] = x[rng.integers(0, n)]
        for c in range(1, k):
            d2 = np.min(np.sum((x[:, np.newaxis, :] - centers[np.newaxis, :c, :]) ** 2, axis=2), axis=1)
            probs = d2 / max(float(np.sum(d2)), 1e-12)
            centers[c] = x[rng.choice(n, p=probs)]

        labels = np.zeros(n, dtype=np.int64)
        for _it in range(40):
            dists = np.sum((x[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1).astype(np.int64)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = x[mask].mean(axis=0)

        inertia = float(np.sum((x - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels

    return best_labels


def compute_silhouette(x: FloatArray, labels: IntArray) -> float:
    """Compute mean silhouette coefficient in ``[-1, 1]`` for clustering quality."""
    n = x.shape[0]
    unique = np.unique(labels)
    if unique.size < 2 or unique.size >= n:
        return 0.0
    dists = np.sqrt(np.maximum(np.sum((x[:, np.newaxis, :] - x[np.newaxis, :, :]) ** 2, axis=2), 0.0))
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ci = labels[i]
        same = (labels == ci) & (np.arange(n) != i)
        a = float(np.mean(dists[i, same])) if np.any(same) else 0.0
        b = math.inf
        for cj in unique:
            if cj == ci:
                continue
            other = labels == cj
            if np.any(other):
                b = min(b, float(np.mean(dists[i, other])))
        denom = max(a, b, 1e-12)
        scores[i] = (b - a) / denom
    return float(np.mean(scores))


def spectral_gi_clustering(
    gi_matrix: FloatArray,
    n_clusters: int = 4,
    seed: int = 42,
) -> Tuple[IntArray, float, float]:
    """Cluster genes by GI profile similarity using the normalized graph Laplacian.

    Constructs an affinity matrix from centered cosine/Pearson GI-profile
    similarity, forms ``L_sym = I - D^{-1/2} A D^{-1/2}``, extracts the bottom
    ``n_clusters`` eigenvectors, and computes the Fiedler algebraic connectivity
    and silhouette score.
    """
    n = gi_matrix.shape[0]
    # GI-profile correlation similarity emphasizes shared co-functional partners
    centered = gi_matrix - np.mean(gi_matrix, axis=1, keepdims=True)
    norms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-9)
    unit = centered / norms
    corr = unit @ unit.T
    affinity = np.exp(2.0 * (corr - 1.0))
    np.fill_diagonal(affinity, 0.0)

    deg = np.maximum(affinity.sum(axis=1), 1e-12)
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    l_sym = np.eye(n) - (inv_sqrt_d[:, np.newaxis] * affinity * inv_sqrt_d[np.newaxis, :])
    l_sym = 0.5 * (l_sym + l_sym.T)

    evals, evecs = np.linalg.eigh(l_sym)
    fiedler = float(evals[1]) if n > 1 else 0.0
    k = max(2, min(n_clusters, n))
    emb = evecs[:, :k]
    emb_norms = np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    emb_norm = emb / emb_norms

    labels = _kmeans_lloyd(emb_norm, k=k, seed=seed)
    sil = compute_silhouette(emb_norm, labels)
    return labels, fiedler, sil


def pathway_enrichment_hypergeom(
    hit_pairs: List[Tuple[int, int]],
    pathway_labels: IntArray,
    n_genes: int,
) -> Tuple[Dict[str, object], ...]:
    """Test enrichment of synthetic-lethal pairs across pathway-pair categories."""
    pathway_pair_total: Dict[Tuple[int, int], int] = {}
    pathway_pair_hits: Dict[Tuple[int, int], int] = {}
    total_pairs = 0
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            key = (min(int(pathway_labels[i]), int(pathway_labels[j])),
                   max(int(pathway_labels[i]), int(pathway_labels[j])))
            pathway_pair_total[key] = pathway_pair_total.get(key, 0) + 1
            total_pairs += 1

    for a, b in hit_pairs:
        key = (min(int(pathway_labels[a]), int(pathway_labels[b])),
               max(int(pathway_labels[a]), int(pathway_labels[b])))
        pathway_pair_hits[key] = pathway_pair_hits.get(key, 0) + 1

    total_hits = len(hit_pairs)
    rows: List[Dict[str, object]] = []
    pvals: List[float] = []
    for key in sorted(pathway_pair_total):
        m_cat = pathway_pair_total[key]
        k_obs = pathway_pair_hits.get(key, 0)
        p_val = float(hypergeom.sf(k_obs - 1, total_pairs, m_cat, total_hits)) if k_obs > 0 else 1.0
        pvals.append(p_val)
        rows.append(
            {
                "pathway_pair": f"P{key[0]}-P{key[1]}",
                "observed_hits": k_obs,
                "category_pairs": m_cat,
                "expected_hits": round(total_hits * (m_cat / max(total_pairs, 1)), 2),
                "p_value": p_val,
            }
        )
    qvals = benjamini_hochberg(np.asarray(pvals, dtype=np.float64))
    for row, q in zip(rows, qvals):
        row["q_value"] = float(q)
    rows.sort(key=lambda r: float(str(r["p_value"])))
    return tuple(rows)


def analyze_dual_guide_epistasis(
    data: DualGuideScreenData,
    q_threshold: float = 0.05,
    gi_threshold: float = 0.14,
    mask_fraction: float = 0.25,
    n_clusters: int = 4,
    seed: int = 42,
) -> EpistasisResult:
    """Execute full combinatorial dual-guide epistasis and network decomposition."""
    bliss, gi, hsa, loewe = compute_interaction_metrics(
        data.w_a, data.w_b, data.w_ab, w_nt=data.w_nt, kd_a=data.kd_a, kd_b=data.kd_b
    )
    mod_t, pvals, _d0, _s02 = limma_moderated_ttest(gi)
    qvals = benjamini_hochberg(pvals)
    gi_mean = gi.mean(axis=1)

    sl_mask = (gi_mean <= -gi_threshold) & (qvals <= q_threshold)
    buf_mask = (gi_mean >= gi_threshold) & (qvals <= q_threshold)

    n_genes = len(data.genes)
    gi_mat = np.zeros((n_genes, n_genes), dtype=np.float64)
    for idx in range(len(data.pair_gene_a)):
        a = int(data.pair_gene_a[idx])
        b = int(data.pair_gene_b[idx])
        gi_mat[a, b] = gi_mean[idx]
        gi_mat[b, a] = gi_mean[idx]

    # Masked Soft-Impute completion benchmark
    rng = np.random.default_rng(seed)
    obs_mask = np.zeros((n_genes, n_genes), dtype=np.bool_)
    hold_mask = np.zeros((n_genes, n_genes), dtype=np.bool_)
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            if rng.random() < mask_fraction:
                hold_mask[i, j] = True
                hold_mask[j, i] = True
            else:
                obs_mask[i, j] = True
                obs_mask[j, i] = True

    completed = soft_impute_completion(gi_mat, obs_mask, lam=0.22, zero_diagonal=True)
    if np.any(hold_mask):
        rmse = float(np.sqrt(np.mean((completed[hold_mask] - gi_mat[hold_mask]) ** 2)))
    else:
        rmse = 0.0

    labels, fiedler, sil = spectral_gi_clustering(gi_mat, n_clusters=n_clusters, seed=seed)
    sl_pairs = [
        (int(data.pair_gene_a[i]), int(data.pair_gene_b[i]))
        for i in range(len(sl_mask))
        if bool(sl_mask[i])
    ]
    enrichments = pathway_enrichment_hypergeom(sl_pairs, data.pathway_labels, n_genes)

    return EpistasisResult(
        genes=data.genes,
        bliss_scores=bliss.mean(axis=1),
        gi_scores=gi_mean,
        hsa_scores=hsa.mean(axis=1),
        loewe_scores=loewe.mean(axis=1),
        moderated_t=mod_t,
        p_values=pvals,
        q_values=qvals,
        synthetic_lethal_mask=sl_mask,
        buffering_mask=buf_mask,
        gi_matrix=gi_mat,
        completed_gi_matrix=completed,
        completion_rmse=rmse,
        cluster_labels=labels,
        fiedler_value=fiedler,
        silhouette_score=sil,
        pathway_enrichments=enrichments,
    )
