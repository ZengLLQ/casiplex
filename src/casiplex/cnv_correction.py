"""Copy-number bias deconvolution (CERES-style spline ALS) and TV-1D segmentation.

Separates true gene essentiality from DNA double-strand-break / amplicon
copy-number cutting artifacts observed in pooled CRISPR screens across
aneuploid cell lines:
    LFC_{i, j} = g_{gene(i)} + f_j(CN_{i, j}) + eps_{i, j}
where ``f_j`` is a monotonically non-increasing spline curve per cell line
enforced via piecewise-linear basis regression + Pool Adjacent Violators (PAVA)
isotonic projection. Also includes 1D Total Variation (fused lasso) ADMM
segmentation along chromosomal coordinates to localize amplicon-driven biases.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from casiplex.models import (
    BoolArray,
    CNVCorrectionResult,
    FloatArray,
    PooledScreenData,
)


def pava_isotonic_decreasing(y: FloatArray, weights: FloatArray | None = None) -> FloatArray:
    """Pool Adjacent Violators Algorithm (PAVA) for monotonically non-increasing fit.

    Solves ``min sum_k w_k (z_k - y_k)^2`` subject to ``z_1 >= z_2 >= ... >= z_m``.

    Args:
        y: Input target vector.
        weights: Optional non-negative weights (uniform if omitted).

    Returns:
        Monotonically non-increasing array of the same shape as ``y``.
    """
    vals = np.asarray(y, dtype=np.float64).ravel()
    n = vals.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()

    # Maintain stack of blocks: [weighted_sum, total_weight, start_idx, end_idx]
    blocks: List[List[float]] = []
    for i in range(n):
        blocks.append([float(w[i] * vals[i]), float(max(w[i], 1e-12)), float(i), float(i)])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean < curr_mean:
                merged = [
                    blocks[-2][0] + blocks[-1][0],
                    blocks[-2][1] + blocks[-1][1],
                    blocks[-2][2],
                    blocks[-1][3],
                ]
                blocks[-2] = merged
                blocks.pop()
            else:
                break

    out = np.empty(n, dtype=np.float64)
    for wsum, wtot, start, end in blocks:
        out[int(start) : int(end) + 1] = wsum / wtot
    return out


def _piecewise_linear_basis(cn_values: FloatArray, knots: FloatArray) -> FloatArray:
    """Evaluate hat-function piecewise-linear B-spline basis on ``cn_values``."""
    x = np.clip(cn_values, knots[0], knots[-1])
    k = knots.size
    basis = np.zeros((x.size, k), dtype=np.float64)
    for j in range(k):
        if j > 0:
            left_mask = (x >= knots[j - 1]) & (x <= knots[j])
            basis[left_mask, j] = (x[left_mask] - knots[j - 1]) / (knots[j] - knots[j - 1])
        if j < k - 1:
            right_mask = (x > knots[j]) & (x <= knots[j + 1])
            basis[right_mask, j] = (knots[j + 1] - x[right_mask]) / (knots[j + 1] - knots[j])
    # Exact boundary assignment
    basis[x == knots[0], 0] = 1.0
    basis[x == knots[-1], -1] = 1.0
    return basis


def _second_diff_matrix(k: int) -> FloatArray:
    """Construct ``(k-2, k)`` finite-difference curvature penalty matrix."""
    if k < 3:
        return np.zeros((0, k), dtype=np.float64)
    d = np.zeros((k - 2, k), dtype=np.float64)
    for i in range(k - 2):
        d[i, i] = 1.0
        d[i, i + 1] = -2.0
        d[i, i + 2] = 1.0
    return d


def tv_1d_denoise_admm(
    signal: FloatArray,
    lam: float = 0.6,
    rho: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> FloatArray:
    """1D Total Variation (fused lasso) denoising via exact ADMM splitting.

    Minimizes ``0.5 * ||x - y||_2^2 + lam * ||D x||_1`` where ``D`` is the
    first-difference operator, yielding piecewise-constant chromosomal segments.
    """
    y = np.asarray(signal, dtype=np.float64).ravel()
    n = y.size
    if n < 3 or lam <= 0.0:
        return y.copy()

    # Build tridiagonal system (I + rho * D^T D) once
    diag = np.full(n, 1.0 + 2.0 * rho, dtype=np.float64)
    diag[0] = 1.0 + rho
    diag[-1] = 1.0 + rho
    off = np.full(n - 1, -rho, dtype=np.float64)
    mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)

    x = y.copy()
    z = np.diff(x)
    u = np.zeros_like(z)
    thresh = lam / rho

    for it in range(max_iter):
        # D^T (z - u)
        v = z - u
        dt_v = np.zeros(n, dtype=np.float64)
        dt_v[0] = -v[0]
        dt_v[1:-1] = v[:-1] - v[1:]
        dt_v[-1] = v[-1]

        x_new = np.asarray(np.linalg.solve(mat, y + rho * dt_v), dtype=np.float64)
        dx = np.diff(x_new)
        # Soft-thresholding proximal step
        tmp = dx + u
        z_new = np.sign(tmp) * np.maximum(np.abs(tmp) - thresh, 0.0)
        u_new = u + dx - z_new

        primal_diff = float(np.linalg.norm(x_new - x))
        dual_diff = float(np.linalg.norm(z_new - z))
        if it > 0 and max(primal_diff, dual_diff) < tol * (1.0 + float(np.linalg.norm(x))):
            x = x_new
            break
        x, z, u = x_new, z_new, u_new

    return x


def roc_auc_score_binary(labels: BoolArray, scores: FloatArray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC without external ML libraries."""
    y = np.asarray(labels, dtype=np.bool_).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos = s[y]
    neg = s[~y]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    # Exact pairwise comparison with 0.5 tie handling
    diff = pos[:, np.newaxis] - neg[np.newaxis, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def durbin_watson_stat(residuals: FloatArray) -> float:
    """Compute Durbin-Watson lag-1 autocorrelation statistic (ideal uncorrelated = 2.0)."""
    r = np.asarray(residuals, dtype=np.float64).ravel()
    if r.size < 2:
        return 2.0
    denom = float(np.sum(r * r))
    if denom <= 1e-12:
        return 2.0
    return float(np.sum(np.diff(r) ** 2) / denom)


def deconvolve_cnv_bias(
    screen: PooledScreenData,
    raw_guide_lfc: FloatArray,
    n_knots: int = 7,
    smooth_lambda: float = 1.5,
    gene_ridge: float = 0.05,
    n_als_iter: int = 12,
    tv_lambda: float = 0.45,
) -> CNVCorrectionResult:
    """Jointly deconvolve cell-line copy-number bias and true gene fitness via spline ALS.

    Args:
        screen: Pooled screen metadata including per-guide/cell-line copy number.
        raw_guide_lfc: Matrix of shape ``(n_guides, n_cell_lines)``.
        n_knots: Number of piecewise-linear spline knots spanning CN range.
        smooth_lambda: Second-difference smoothness penalty on CN curves.
        gene_ridge: Ridge penalty regularizing gene fitness estimates.
        n_als_iter: Number of alternating least-squares passes.
        tv_lambda: Total-variation penalty for chromosomal breakpoint segmentation.

    Returns:
        :class:`CNVCorrectionResult` with corrected LFC matrix, fitted CN curves,
        segmentation breakpoints, and ROC-AUC / Durbin-Watson diagnostics.
    """
    non_ntc_mask = ~screen.is_ntc
    lfc = np.asarray(raw_guide_lfc, dtype=np.float64)[non_ntc_mask]
    cn = np.asarray(screen.cell_line_cn, dtype=np.float64)[non_ntc_mask]
    g_ids = [screen.gene_ids[i] for i in range(len(screen.gene_ids)) if non_ntc_mask[i]]
    is_ess = screen.is_essential[non_ntc_mask]
    is_amp = screen.is_amplified_nonessential[non_ntc_mask]

    n_guides, n_cl = lfc.shape
    gene_names = tuple(sorted(set(g_ids)))
    g_to_idx: Dict[str, int] = {g: i for i, g in enumerate(gene_names)}
    guide_gene_idx = np.array([g_to_idx[g] for g in g_ids], dtype=np.int64)
    n_genes = len(gene_names)

    cn_min = float(max(1.0, np.min(cn)))
    cn_max = float(max(cn_min + 1.0, np.max(cn)))
    knots = np.linspace(cn_min, cn_max, n_knots)
    d2 = _second_diff_matrix(n_knots)
    pen = smooth_lambda * (d2.T @ d2) + 1e-4 * np.eye(n_knots)

    basis_per_cl = [_piecewise_linear_basis(cn[:, j], knots) for j in range(n_cl)]
    theta = np.zeros((n_cl, n_knots), dtype=np.float64)
    # Initialize gene_fitness at 0 so the first pass immediately captures the
    # population-level CN cutting curve across amplified non-essential loci.
    gene_fitness = np.zeros(n_genes, dtype=np.float64)

    # Alternating Least Squares (ALS) with PAVA monotonically non-increasing CN curves
    # Anchor f_j(CN <= 2.0) = 0 so diploid baseline remains unbiased.
    anchor_idx = int(np.argmin(np.abs(knots - 2.0)))
    for _ in range(n_als_iter):
        # Step 1: update cell-line spline coefficients theta_j given gene_fitness
        for j in range(n_cl):
            resid_j = lfc[:, j] - gene_fitness[guide_gene_idx]
            bj = basis_per_cl[j]
            lhs = bj.T @ bj + pen
            rhs = bj.T @ resid_j
            raw_curve = np.asarray(np.linalg.solve(lhs, rhs), dtype=np.float64)
            weights_j = np.maximum(bj.sum(axis=0), 0.1)
            mono_curve = pava_isotonic_decreasing(raw_curve, weights=weights_j)
            # Zero-anchor at diploid CN = 2 so diploid genes suffer zero shift
            mono_curve = mono_curve - mono_curve[anchor_idx]
            mono_curve[: anchor_idx + 1] = np.maximum(mono_curve[: anchor_idx + 1], 0.0)
            theta[j] = mono_curve

        # Step 2: update gene fitness g_i given cell-line CN bias
        bias_mat = np.column_stack([basis_per_cl[j] @ theta[j] for j in range(n_cl)])
        residual = lfc - bias_mat
        for g in range(n_genes):
            mask = guide_gene_idx == g
            vals = residual[mask]
            gene_fitness[g] = float(np.sum(vals) / (vals.size + gene_ridge))

    cn_bias_matrix = np.column_stack([basis_per_cl[j] @ theta[j] for j in range(n_cl)])
    corrected_lfc = lfc - cn_bias_matrix

    # Evaluate CN curve on clean grid for reporting & ASCII plotting
    cn_grid = np.linspace(cn_min, cn_max, 25)
    grid_basis = _piecewise_linear_basis(cn_grid, knots)
    cn_curves = np.vstack([grid_basis @ theta[j] for j in range(n_cl)])

    # Sort genes by chromosomal coordinate for TV-1D amplicon segmentation
    chrom_pos = screen.guide_positions[non_ntc_mask]
    chroms = [screen.guide_chroms[i] for i in range(len(screen.guide_chroms)) if non_ntc_mask[i]]
    gene_order_keys: List[Tuple[str, int, str]] = []
    gene_raw_mean = np.zeros(n_genes, dtype=np.float64)
    gene_corr_mean = np.zeros(n_genes, dtype=np.float64)
    for g_i, gname in enumerate(gene_names):
        mask = guide_gene_idx == g_i
        gene_raw_mean[g_i] = float(np.mean(lfc[mask]))
        gene_corr_mean[g_i] = float(np.mean(corrected_lfc[mask]))
        first_idx = int(np.where(mask)[0][0])
        gene_order_keys.append((chroms[first_idx], int(chrom_pos[first_idx]), gname))

    sort_idx = np.argsort([k[0] + f"_{k[1]:012d}" for k in gene_order_keys])
    ordered_raw = gene_raw_mean[sort_idx]
    ordered_corr = gene_corr_mean[sort_idx]
    segmented = tv_1d_denoise_admm(ordered_raw, lam=tv_lambda)
    bps = tuple(int(i + 1) for i in range(segmented.size - 1) if abs(segmented[i + 1] - segmented[i]) > 0.25)

    # Diagnostic ROC-AUC: distinguish pan-essential from amplified non-essential genes
    eval_mask = is_ess | is_amp
    if np.any(is_ess) and np.any(is_amp):
        # Negative LFC signals essentiality, so pass -LFC as positive-class score
        auc_raw = roc_auc_score_binary(is_ess[eval_mask], -np.mean(lfc[eval_mask], axis=1))
        auc_corr = roc_auc_score_binary(
            is_ess[eval_mask], -np.mean(corrected_lfc[eval_mask], axis=1)
        )
    else:
        auc_raw = 0.5
        auc_corr = 0.5

    # Spatial autocorrelation along genomic coordinate (non-essential background)
    non_ess_ord = np.array([g for g in sort_idx if not gene_names[g].startswith("ESS_")], dtype=int)
    dw_raw = durbin_watson_stat(gene_raw_mean[non_ess_ord]) if non_ess_ord.size > 2 else 2.0
    dw_corr = durbin_watson_stat(ordered_corr) if ordered_corr.size > 2 else 2.0

    # Variance of amplified non-essential artifacts explained by CN curve
    amp_var_raw = float(np.var(lfc[is_amp])) if np.any(is_amp) else float(np.var(lfc))
    amp_var_corr = (
        float(np.var(corrected_lfc[is_amp])) if np.any(is_amp) else float(np.var(corrected_lfc))
    )
    var_expl = float(np.clip(1.0 - amp_var_corr / max(amp_var_raw, 1e-12), 0.0, 1.0))

    return CNVCorrectionResult(
        corrected_lfc=corrected_lfc,
        raw_lfc=lfc,
        gene_fitness=gene_fitness,
        cn_bias_matrix=cn_bias_matrix,
        cn_grid=cn_grid,
        cn_curves=cn_curves,
        gene_names=gene_names,
        segmented_lfc=segmented,
        breakpoints=bps,
        roc_auc_raw=auc_raw,
        roc_auc_corrected=auc_corr,
        durbin_watson_raw=dw_raw,
        durbin_watson_corrected=dw_corr,
        variance_explained=var_expl,
    )
