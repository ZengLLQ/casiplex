"""Example 2: Pooled CRISPR screen statistics, CNV spline deconvolution, and dual-guide epistasis."""

from __future__ import annotations

import numpy as np

from casiplex.ascii_viz import render_cnv_correction_plot, render_gi_heatmap
from casiplex.cnv_correction import deconvolve_cnv_bias
from casiplex.epistasis import analyze_dual_guide_epistasis, simulate_dual_guide_screen
from casiplex.screen_stats import analyze_pooled_screen, simulate_pooled_screen


def main() -> None:
    screen = simulate_pooled_screen(n_genes=80, guides_per_gene=4, n_cell_lines=4, seed=42)
    stats = analyze_pooled_screen(screen, seed=42)
    cnv = deconvolve_cnv_bias(screen, stats.guide_lfc)

    print(
        f"Pooled screen: Gini t0={stats.gini_t0:.3f}, t1={stats.gini_t1:.3f}, "
        f"pi0={stats.pi0_hat:.3f}, median NB dispersion={float(np.median(stats.guide_dispersions)):.4f}"
    )
    print(render_cnv_correction_plot(cnv))
    print(
        f"TV-1D amplicon breakpoints={cnv.breakpoints} | "
        f"Amp variance explained={cnv.variance_explained:.2%}"
    )

    dg = simulate_dual_guide_screen(n_genes=16, n_replicates=4, n_pathways=4, seed=42)
    epi = analyze_dual_guide_epistasis(dg, mask_fraction=0.25, seed=42)
    print()
    print(render_gi_heatmap(epi))
    print(
        f"Synthetic lethal={int(np.sum(epi.synthetic_lethal_mask))}, "
        f"Buffering={int(np.sum(epi.buffering_mask))}, "
        f"Soft-Impute RMSE={epi.completion_rmse:.4f}"
    )
    for row in epi.pathway_enrichments[:3]:
        print(
            f"  Pathway pair {row['pathway_pair']}: {row['observed_hits']}/{row['category_pairs']} "
            f"(q={float(row['q_value']):.2e})"
        )


if __name__ == "__main__":
    main()
