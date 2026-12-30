"""Example 4: Multiplex NSGA-II library optimization, Bayesian active learning, and Sobol UQ."""

from __future__ import annotations

from casiplex.active_learning import run_active_learning_campaign
from casiplex.ascii_viz import (
    render_active_learning_curve,
    render_benchmark_table,
    render_sobol_bars,
)
from casiplex.benchmarks import run_all_benchmarks
from casiplex.epistasis import simulate_dual_guide_screen
from casiplex.guide_scorer import score_transcript_guides
from casiplex.io_formats import generate_synthetic_transcriptome
from casiplex.library_design import optimize_multiplex_library
from casiplex.sensitivity import analyze_cas13d_sensitivity


def main() -> None:
    target, txs = generate_synthetic_transcriptome(seed=42)
    guides, _ = score_transcript_guides(target, txs, step=3, max_candidates=40)
    lib = optimize_multiplex_library(guides, k=4, seed=42)
    print(f"Submodular top-4: {', '.join(lib.submodular_guide_ids)} (obj={lib.submodular_objective:.3f})")
    print(f"NSGA-II Pareto frontier size={len(lib.pareto_indices)}")
    print(
        f"crRNA Array 2-opt annealing: {lib.array_layout.initial_cross_energy:.2f} -> "
        f"{lib.array_layout.optimized_cross_energy:.2f} kcal/mol "
        f"(-{lib.array_layout.energy_reduction_pct:.1f}%)"
    )

    dg = simulate_dual_guide_screen(n_genes=16, n_replicates=4, n_pathways=4, seed=42)
    al = run_active_learning_campaign(dg, init_frac=0.18, n_rounds=4, batch_size=8, seed=42)
    print("\n" + render_active_learning_curve(al))
    print(
        f"GP hyperparameters: lengthscale={al.gp_lengthscale:.3f}, noise={al.gp_noise:.4f} | "
        f"next batch: {', '.join(f'{a}:{b}' for a, b in al.next_batch_pairs[:5])}"
    )

    sens = analyze_cas13d_sensitivity(n_base=64, seed=42)
    print("\n" + render_sobol_bars(sens))

    checks = run_all_benchmarks(seed=42)
    print("\n" + render_benchmark_table(checks))


if __name__ == "__main__":
    main()
