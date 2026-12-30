"""Strict 7-bit ASCII terminal visualizers for Windows cp1252 and headless CI safety.

Every rendered string strictly uses ASCII codes 0-127 (`*`, `+`, `-`, `|`, `#`,
`=`, `.`, `:`, `v`, `^`, letters, digits, spaces) with zero Unicode box-drawing
or emoji characters.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from casiplex.models import (
    ActiveLearningResult,
    BenchmarkCheck,
    CNVCorrectionResult,
    CollateralTrajectory,
    EpistasisResult,
    FloatArray,
    GuideCandidate,
    SensitivityReport,
)


def is_ascii7(text: str) -> bool:
    """Return True if every character in ``text`` has code point <= 127."""
    return all(ord(ch) < 128 for ch in text)


def _ensure_ascii7(text: str) -> str:
    """Sanitize fallback ensuring rendered visual output is always 7-bit ASCII."""
    return text.encode("ascii", errors="replace").decode("ascii")


def render_accessibility_profile(
    unpaired_probs: FloatArray,
    top_guides: Sequence[GuideCandidate],
    width: int = 64,
    height: int = 7,
) -> str:
    """Render RNA McCaskill unpaired accessibility curve with top guide footprints."""
    n = len(unpaired_probs)
    bins = np.array_split(unpaired_probs, min(width, n))
    vals = np.array([float(np.mean(b)) for b in bins], dtype=np.float64)
    w = len(vals)

    lines = [f"RNA Target Accessibility Profile (len={n} nt, P_unpaired in [0, 1])"]
    for row in range(height, -1, -1):
        thr = row / float(height)
        chars = ["#" if v >= thr - 1e-6 else " " for v in vals]
        label = f"{thr:4.2f} |"
        lines.append(label + "".join(chars))
    lines.append("     +" + "-" * w)
    lines.append(f"      0{' ' * max(1, w - 8)}{n} nt")

    for rank, g in enumerate(top_guides[:5], start=1):
        track = ["."] * w
        c0 = int(round((g.start / max(n - 1, 1)) * (w - 1)))
        c1 = int(round((g.end / max(n - 1, 1)) * (w - 1)))
        for idx in range(max(0, c0), min(w, c1 + 1)):
            track[idx] = "="
        lines.append(
            f"  g{rank}: |{''.join(track)}| {g.start:3d}-{g.end:<3d} score={g.composite_score:.3f}"
        )
    return _ensure_ascii7("\n".join(lines))


def render_mismatch_heatmap(
    mm_matrix: FloatArray,
    spacer_seq: str,
) -> str:
    """Render 23-nt Cas13d positional single-mismatch knockdown retention heatmap."""
    ramp = " .:-=+*#%@"
    alphabet = "ACGU"
    lines = ["Cas13d Single-Mismatch Knockdown Retention (rows=alt base, cols=spacer 5'->3')"]
    pos_hdr = "     " + "".join(str((i + 1) % 10) for i in range(len(spacer_seq)))
    seq_hdr = "     " + spacer_seq
    lines.append(pos_hdr)
    lines.append(seq_hdr)
    for row_idx, base in enumerate(alphabet):
        chars: List[str] = []
        for col in range(mm_matrix.shape[0]):
            v = float(np.clip(mm_matrix[col, row_idx], 0.0, 1.0))
            chars.append(ramp[min(len(ramp) - 1, int(round(v * (len(ramp) - 1))))])
        lines.append(f"  {base}: " + "".join(chars))
    lines.append("  Scale: ' '=0.0 (abolished) .. '@'=1.0 (full activity)")
    return _ensure_ascii7("\n".join(lines))


def render_collateral_curve(
    traj: CollateralTrajectory,
    ssa_t: FloatArray | None = None,
    ssa_mean_nm: FloatArray | None = None,
    gain: float = 2.5,
    width: int = 60,
    height: int = 10,
) -> str:
    """Plot Cas13d HEPN collateral fluorescence curve (and optional Gillespie SSA overlay)."""
    t = traj.time_s
    y = traj.fluorescence
    y_max = max(float(np.max(y)), 1.0)
    if ssa_mean_nm is not None:
        y_max = max(y_max, float(np.max(ssa_mean_nm * gain)))

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for ti, yi in zip(t, y):
        c = int(round((ti / max(float(t[-1]), 1e-6)) * (width - 1)))
        r = int(round((yi / y_max) * (height - 1)))
        grid[height - 1 - max(0, min(height - 1, r))][max(0, min(width - 1, c))] = "*"

    if ssa_t is not None and ssa_mean_nm is not None:
        for ti, yi in zip(ssa_t, ssa_mean_nm * gain):
            c = int(round((ti / max(float(t[-1]), 1e-6)) * (width - 1)))
            r = int(round((yi / y_max) * (height - 1)))
            rr = height - 1 - max(0, min(height - 1, r))
            cc = max(0, min(width - 1, c))
            grid[rr][cc] = "x" if grid[rr][cc] == "*" else "o"

    lines = ["Cas13d HEPN Collateral Fluorescence ('*'=ODE Radau, 'o'=SSA mean, 'x'=overlap)"]
    for r_idx, row in enumerate(grid):
        val = y_max * (1.0 - r_idx / float(max(height - 1, 1)))
        lines.append(f"{val:7.1f} |" + "".join(row))
    lines.append("        +" + "-" * width)
    lines.append(f"         0s{' ' * max(1, width - 12)}{t[-1]:.0f}s")
    return _ensure_ascii7("\n".join(lines))


def render_cnv_correction_plot(cnv: CNVCorrectionResult, width: int = 56, height: int = 8) -> str:
    """Plot fitted cell-line copy-number cutting artifact curves f_j(CN)."""
    y_min = float(min(np.min(cnv.cn_curves), -0.5))
    y_max = float(max(np.max(cnv.cn_curves), 0.2))
    span = max(y_max - y_min, 1e-6)
    grid = [[" " for _ in range(width)] for _ in range(height)]
    markers = "*+o#"

    for cl_i in range(min(cnv.cn_curves.shape[0], len(markers))):
        mk = markers[cl_i]
        for x_val, y_val in zip(cnv.cn_grid, cnv.cn_curves[cl_i]):
            x_span = max(cnv.cn_grid[-1] - cnv.cn_grid[0], 1e-6)
            c = int(round(((x_val - cnv.cn_grid[0]) / x_span) * (width - 1)))
            r = int(round(((y_val - y_min) / span) * (height - 1)))
            grid[height - 1 - max(0, min(height - 1, r))][max(0, min(width - 1, c))] = mk

    lines = [
        f"CNV Bias Curves f_j(CN) | ROC-AUC raw={cnv.roc_auc_raw:.3f} -> corr={cnv.roc_auc_corrected:.3f}"
    ]
    for r_idx, row in enumerate(grid):
        val = y_max - (r_idx / float(max(height - 1, 1))) * span
        lines.append(f"{val:+6.2f} |" + "".join(row))
    lines.append("       +" + "-" * width)
    lines.append(f"        CN={cnv.cn_grid[0]:.1f}{' ' * max(1, width - 16)}CN={cnv.cn_grid[-1]:.1f}")
    return _ensure_ascii7("\n".join(lines))


def render_gi_heatmap(epi: EpistasisResult, max_dim: int = 16) -> str:
    """Render symmetric combinatorial dual-guide Genetic Interaction (GI) heatmap."""
    order = np.argsort(epi.cluster_labels)
    n = min(len(order), max_dim)
    order = order[:n]
    mat = epi.gi_matrix[np.ix_(order, order)]
    vmax = max(float(np.max(np.abs(mat))), 0.25)

    def _sym(val: float) -> str:
        norm = val / vmax
        if norm <= -0.60:
            return "S"
        if norm <= -0.25:
            return "-"
        if norm >= 0.55:
            return "B"
        if norm >= 0.25:
            return "+"
        return "."

    lines = [
        f"GI Epistasis Heatmap (ordered by spectral clusters; Fiedler={epi.fiedler_value:.3f}, "
        f"sil={epi.silhouette_score:.3f})"
    ]
    header = "       " + " ".join(f"{epi.genes[int(i)]:>3s}" for i in order)
    lines.append(header)
    for r_i, g_idx in enumerate(order):
        cl = int(epi.cluster_labels[int(g_idx)])
        row_syms = " ".join("  0" if r_i == c_i else f"  {_sym(float(mat[r_i, c_i]))}" for c_i in range(n))
        lines.append(f"{epi.genes[int(g_idx)]:>4s} c{cl}{row_syms}")
    lines.append("Legend: 'S'=strong SL, '-'=mild SL, '.'=neutral, '+'=mild buffering, 'B'=strong buffering")
    return _ensure_ascii7("\n".join(lines))


def render_causal_dag_edges(
    gene_names: Sequence[str],
    w_adj: FloatArray,
    max_edges: int = 18,
) -> str:
    """Render directed causal GRN edges sorted by absolute regulatory weight."""
    edges: List[Tuple[float, str, str]] = []
    d = len(gene_names)
    for i in range(d):
        for j in range(d):
            if i != j and abs(float(w_adj[i, j])) > 1e-6:
                edges.append((float(w_adj[i, j]), gene_names[i], gene_names[j]))
    edges.sort(key=lambda e: abs(e[0]), reverse=True)
    lines = [f"Inferred Causal GRN Directed Edges (showing {min(len(edges), max_edges)}/{len(edges)})"]
    if not edges:
        lines.append("  (no edges above threshold)")
    for w, src, dst in edges[:max_edges]:
        sign = "+" if w >= 0.0 else "-"
        arrow = "==>" if abs(w) >= 0.55 else "-->"
        lines.append(f"  {src:>4s} {arrow} {dst:<4s}  weight={w:+.3f} ({'act' if sign == '+' else 'rep'})")
    return _ensure_ascii7("\n".join(lines))


def render_active_learning_curve(al: ActiveLearningResult, width: int = 44) -> str:
    """Compare cumulative synthetic-lethal hit discovery for EI/UCB vs Random."""
    max_hit = max(max(al.cumulative_hits_ei), max(al.cumulative_hits_ucb), max(al.cumulative_hits_random), 1)
    lines = [
        f"Active Learning Synthetic-Lethal Hit Discovery (EI/Random enrichment={al.enrichment_ratio:.2f}x)"
    ]
    for r, h_ei, h_ucb, h_rnd in zip(
        al.rounds, al.cumulative_hits_ei, al.cumulative_hits_ucb, al.cumulative_hits_random
    ):
        b_ei = "#" * int(round((h_ei / max_hit) * width))
        b_rn = "." * int(round((h_rnd / max_hit) * width))
        lines.append(f"  R{r} EI  ({h_ei:2d}): {b_ei}")
        lines.append(f"  R{r} UCB ({h_ucb:2d}): {'+' * int(round((h_ucb / max_hit) * width))}")
        lines.append(f"  R{r} RND ({h_rnd:2d}): {b_rn}")
    return _ensure_ascii7("\n".join(lines))


def render_sobol_bars(report: SensitivityReport, width: int = 34) -> str:
    """Render Jansen-Sobol first-order (S1) and total-order (ST) horizontal bars."""
    max_val = max(float(np.max(report.sobol_st)), float(np.max(report.sobol_s1)), 0.1)
    lines = [
        f"Global Sensitivity Analysis (n_base={report.n_base_samples}, "
        f"mean={report.output_mean:.1f}, std={report.output_std:.1f})"
    ]
    for i, name in enumerate(report.param_names):
        s1 = float(report.sobol_s1[i])
        st = float(report.sobol_st[i])
        n_s1 = max(0, min(width, int(round((max(s1, 0.0) / max_val) * width))))
        n_st = max(n_s1, min(width, int(round((max(st, 0.0) / max_val) * width))))
        bar = "#" * n_s1 + "+" * (n_st - n_s1)
        lines.append(
            f"  {name:<14s} |{bar:<{width}s}| S1={s1:5.3f} ST={st:5.3f} mu*={report.morris_mu_star[i]:6.1f}"
        )
    lines.append("  Legend: '#' = first-order S1, '+' = interaction (ST - S1)")
    return _ensure_ascii7("\n".join(lines))


def render_benchmark_table(checks: Sequence[BenchmarkCheck]) -> str:
    """Render pass/fail verification benchmark summary table in strict 7-bit ASCII."""
    lines = [
        "+------+----------------------------------------+-----------+------------+--------+",
        "| ID   | Benchmark Check                        | Measured  | Threshold  | Status |",
        "+------+----------------------------------------+-----------+------------+--------+",
    ]
    for c in checks:
        status = "PASS" if c.passed else "FAIL"
        lines.append(
            f"| {c.check_id:<4s} | {c.name[:38]:<38s} | {c.measured:9.4g} | "
            f"{c.threshold[:10]:<10s} | {status:<6s} |"
        )
    lines.append("+------+----------------------------------------+-----------+------------+--------+")
    passed = sum(1 for c in checks if c.passed)
    lines.append(f"Summary: {passed}/{len(checks)} quantitative checks passed.")
    return _ensure_ascii7("\n".join(lines))
