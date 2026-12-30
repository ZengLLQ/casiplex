"""Command-line interface for Casiplex with 9 rich subcommands and 7-bit ASCII output."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np

from casiplex.active_learning import run_active_learning_campaign
from casiplex.ascii_viz import (
    render_accessibility_profile,
    render_active_learning_curve,
    render_benchmark_table,
    render_causal_dag_edges,
    render_cnv_correction_plot,
    render_collateral_curve,
    render_gi_heatmap,
    render_mismatch_heatmap,
    render_sobol_bars,
)
from casiplex.benchmarks import run_all_benchmarks
from casiplex.causal_grn import infer_causal_grn
from casiplex.cnv_correction import deconvolve_cnv_bias
from casiplex.collateral_kinetics import (
    calibrate_collateral_params,
    compare_solvers,
    gillespie_collateral_ssa,
    simulate_droplet_lod,
    solve_collateral_radau,
)
from casiplex.epistasis import analyze_dual_guide_epistasis, simulate_dual_guide_screen
from casiplex.guide_scorer import mismatch_knockdown_matrix, score_transcript_guides
from casiplex.io_formats import (
    generate_synthetic_transcriptome,
    read_fasta_transcripts,
    write_json_report,
)
from casiplex.library_design import optimize_multiplex_library
from casiplex.models import CasiplexConfig, CollateralParams
from casiplex.perturbseq import analyze_perturbseq, simulate_perturbseq
from casiplex.pipeline import run_demo_pipeline
from casiplex.screen_stats import analyze_pooled_screen, simulate_pooled_screen
from casiplex.sensitivity import analyze_cas13d_sensitivity


def _cmd_design(args: argparse.Namespace) -> int:
    if args.fasta:
        txs = read_fasta_transcripts(args.fasta)
        target = txs[0]
    else:
        target, txs = generate_synthetic_transcriptome(seed=args.seed)

    guides, unpaired = score_transcript_guides(
        target,
        txs,
        spacer_length=args.spacer_len,
        temperature_c=args.temp,
        step=args.step,
        max_candidates=60,
    )
    print(
        f"=== Casiplex Guide Design: {target.transcript_id} "
        f"({target.gene_id}, {len(target.sequence)} nt) ==="
    )
    print(render_accessibility_profile(unpaired, guides[: args.top_k]))
    print()
    print("Rank | Guide ID          | Pos     | GC   | dG_dup | dG_opn | Spec  | Cov   | Score | Penalties")
    print("-" * 98)
    for rank, g in enumerate(guides[: args.top_k], start=1):
        pen = ",".join(g.penalties) if g.penalties else "none"
        print(
            f"{rank:4d} | {g.guide_id:<17s} | {g.start:3d}-{g.end:<3d} | {g.gc_fraction:.2f} "
            f"| {g.dg_duplex:6.1f} | {g.dg_open:6.2f} | {g.specificity_score:.3f} "
            f"| {g.isoform_coverage:.3f} | {g.composite_score:.3f} | {pen}"
        )
    print()
    mm = mismatch_knockdown_matrix(guides[0].spacer_seq, guides[0].target_seq, temperature_c=args.temp)
    print(render_mismatch_heatmap(mm, guides[0].spacer_seq))
    if args.output:
        write_json_report(args.output, {"target": target.transcript_id, "top_guides": guides[: args.top_k]})
    return 0


def _cmd_collateral(args: argparse.Namespace) -> int:
    params = CollateralParams(target_nm=args.target_nm, rnp_nm=args.rnp_nm, reporter_nm=args.reporter_nm)
    t_eval = np.linspace(0.0, args.duration, 61)
    traj = solve_collateral_radau(params, t_eval)
    cmp_res = compare_solvers(params, t_eval)
    ssa_p = CollateralParams(target_nm=args.target_nm, rnp_nm=10.0, reporter_nm=120.0, k_cat_trans_s=4.0)
    ssa_t, ssa_mean, _ = gillespie_collateral_ssa(
        ssa_p, volume_pl=20.0, t_end_s=min(args.duration, 120.0), n_trajectories=16, n_grid=25, seed=args.seed
    )
    lod = simulate_droplet_lod(params, n_droplets=120, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    noisy = np.maximum(0.0, traj.fluorescence[::2] + rng.normal(0.0, 2.0, size=len(t_eval[::2])))
    cal = calibrate_collateral_params(t_eval[::2], noisy, params, n_starts=2, seed=args.seed)

    print("=== Casiplex HEPN Collateral Kinetics ===")
    print(render_collateral_curve(traj, ssa_t, ssa_mean, gain=params.fluorescence_gain))
    print(
        f"Solver cross-check rel L2={cmp_res['rel_l2_diff']:.2e} | "
        f"max mass err={max(traj.mass_error_rnp, traj.mass_error_target, traj.mass_error_reporter):.2e}"
    )
    ci_lo, ci_hi = (
        tuple(float(v) for v in cal["k_cat_ci95"])
        if isinstance(cal["k_cat_ci95"], (tuple, list))
        else (0.0, 0.0)
    )
    print(
        f"Droplet digital LoD95={lod['lod95_pm']:.3f} pM | "
        f"TRF fit k_cat={cal['k_cat_hat']:.2f} s^-1 (95% CI {ci_lo:.2f}-{ci_hi:.2f})"
    )
    if args.output:
        write_json_report(
            args.output,
            {"solver_check": cmp_res, "lod95_pm": lod["lod95_pm"], "k_cat_hat": cal["k_cat_hat"]},
        )
    return 0


def _cmd_screen(args: argparse.Namespace) -> int:
    screen = simulate_pooled_screen(n_genes=args.genes, guides_per_gene=4, n_cell_lines=4, seed=args.seed)
    stats = analyze_pooled_screen(screen, seed=args.seed)
    cnv = deconvolve_cnv_bias(screen, stats.guide_lfc)

    print("=== Casiplex Pooled Screen Statistics & CNV Deconvolution ===")
    print(
        f"Gini t0={stats.gini_t0:.3f}, t1={stats.gini_t1:.3f} | "
        f"Storey pi0={stats.pi0_hat:.3f} | "
        f"Median NB disp={float(np.median(stats.guide_dispersions)):.4f}"
    )
    print(
        f"CNV ALS: ROC-AUC {cnv.roc_auc_raw:.3f} -> {cnv.roc_auc_corrected:.3f} | "
        f"DW {cnv.durbin_watson_raw:.2f} -> {cnv.durbin_watson_corrected:.2f} | "
        f"Amp var explained={cnv.variance_explained:.2%} | TV breakpoints={len(cnv.breakpoints)}"
    )
    print(render_cnv_correction_plot(cnv))
    print("\nTop 8 depleted genes (post-CNV fitness vs raw LFC):")
    order = np.argsort(cnv.gene_fitness)[:8]
    for idx in order:
        g_name = cnv.gene_names[int(idx)]
        print(f"  {g_name:<8s} fitness={cnv.gene_fitness[int(idx)]:+6.3f}")
    if args.output:
        write_json_report(
            args.output,
            {
                "gini_t0": stats.gini_t0,
                "roc_auc_raw": cnv.roc_auc_raw,
                "roc_auc_corrected": cnv.roc_auc_corrected,
                "breakpoints": list(cnv.breakpoints),
            },
        )
    return 0


def _cmd_epistasis(args: argparse.Namespace) -> int:
    dg = simulate_dual_guide_screen(n_genes=args.genes, n_replicates=4, n_pathways=4, seed=args.seed)
    epi = analyze_dual_guide_epistasis(dg, seed=args.seed)
    print("=== Casiplex Combinatorial Dual-Guide Epistasis ===")
    print(
        f"Pairs={len(epi.gi_scores)} | Synthetic Lethal={int(np.sum(epi.synthetic_lethal_mask))} | "
        f"Buffering={int(np.sum(epi.buffering_mask))} | Soft-Impute RMSE={epi.completion_rmse:.4f}"
    )
    print(render_gi_heatmap(epi))
    if epi.pathway_enrichments:
        print("\nTop pathway-pair enrichments:")
        for row in epi.pathway_enrichments[:4]:
            print(
                f"  {row['pathway_pair']}: hits={row['observed_hits']}/{row['category_pairs']} "
                f"exp={row['expected_hits']} q={float(str(row['q_value'])):.3e}"
            )
    if args.output:
        write_json_report(
            args.output,
            {
                "sl_count": int(np.sum(epi.synthetic_lethal_mask)),
                "buffering_count": int(np.sum(epi.buffering_mask)),
                "completion_rmse": epi.completion_rmse,
                "fiedler_value": epi.fiedler_value,
            },
        )
    return 0


def _cmd_perturbseq(args: argparse.Namespace) -> int:
    data = simulate_perturbseq(n_genes=args.genes, cells_per_target=55, n_ntc_cells=90, seed=args.seed)
    ps = analyze_perturbseq(data, seed=args.seed)
    grn = infer_causal_grn(data, ps.assigned_guide, escaped_mask=ps.mixscape_escaped_mask)

    print("=== Casiplex Single-Cell Perturb-seq & Causal GRN ===")
    print(
        f"Guide EM acc={ps.assignment_accuracy:.3f} | MIMOSCA GCV lambda={ps.mimosca_lambda:.3f} | "
        f"Mixscape escape AUROC={ps.mixscape_auroc:.3f} | "
        f"Escaped frac={float(np.mean(ps.mixscape_escaped_mask[data.true_assignment < args.genes])):.2%}"
    )
    print(
        f"Causal DAG: Obs F1={grn.metrics_obs['f1']:.3f} "
        f"(SHD={grn.metrics_obs['shd']:.0f}, h={grn.acyclicity_obs:.2e}) | "
        f"Int NOTEARS F1={grn.metrics_int['f1']:.3f} "
        f"(SHD={grn.metrics_int['shd']:.0f}, h={grn.acyclicity_int:.2e}) | "
        f"PC F1={grn.metrics_pc['f1']:.3f}"
    )
    print(render_causal_dag_edges(grn.gene_names, grn.w_interventional))
    if args.output:
        write_json_report(
            args.output,
            {
                "assignment_accuracy": ps.assignment_accuracy,
                "mixscape_auroc": ps.mixscape_auroc,
                "metrics_obs": grn.metrics_obs,
                "metrics_int": grn.metrics_int,
                "metrics_pc": grn.metrics_pc,
            },
        )
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    target, txs = generate_synthetic_transcriptome(seed=args.seed)
    guides, _ = score_transcript_guides(target, txs, step=3, max_candidates=40)
    lib = optimize_multiplex_library(guides, k=args.k, seed=args.seed)
    dg = simulate_dual_guide_screen(n_genes=16, n_replicates=4, n_pathways=4, seed=args.seed)
    al = run_active_learning_campaign(dg, seed=args.seed)

    print("=== Casiplex Multiplex Library Optimization & Active Learning ===")
    print(
        f"Submodular top-{args.k}: {', '.join(lib.submodular_guide_ids)} "
        f"(obj={lib.submodular_objective:.3f})"
    )
    print(
        f"NSGA-II Pareto frontier size={len(lib.pareto_indices)} | "
        f"balanced: {', '.join(lib.pareto_guide_ids)}"
    )
    print(
        f"crRNA Array 2-opt SA: cross-energy {lib.array_layout.initial_cross_energy:.2f} -> "
        f"{lib.array_layout.optimized_cross_energy:.2f} kcal/mol "
        f"(-{lib.array_layout.energy_reduction_pct:.1f}%)"
    )
    print(render_active_learning_curve(al))
    print("Next-round GP-EI pairs:", ", ".join(f"{a}:{b}" for a, b in al.next_batch_pairs[:6]))
    if args.output:
        write_json_report(
            args.output,
            {
                "submodular_guide_ids": list(lib.submodular_guide_ids),
                "pareto_size": len(lib.pareto_indices),
                "array_reduction_pct": lib.array_layout.energy_reduction_pct,
                "enrichment_ratio": al.enrichment_ratio,
            },
        )
    return 0


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    rep = analyze_cas13d_sensitivity(n_base=args.samples, seed=args.seed)
    print("=== Casiplex Global Sensitivity Analysis (Jansen-Sobol + Morris) ===")
    print(render_sobol_bars(rep))
    if args.output:
        write_json_report(
            args.output,
            {
                "param_names": list(rep.param_names),
                "sobol_s1": rep.sobol_s1,
                "sobol_st": rep.sobol_st,
                "morris_mu_star": rep.morris_mu_star,
            },
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    checks = run_all_benchmarks(seed=args.seed)
    print("=== Casiplex Quantitative Verification Benchmarks ===")
    print(render_benchmark_table(checks))
    if args.output:
        write_json_report(args.output, {"benchmarks": [c.__dict__ for c in checks]})
    return 0 if all(c.passed for c in checks) else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = CasiplexConfig(seed=args.seed, sobol_samples=64)
    res = run_demo_pipeline(cfg)
    print("=== CASIPLEX END-TO-END PORTFOLIO DEMO ===")
    print(
        f"Target: {res['target_transcript'].transcript_id} | Top guide: {res['guides'][0].guide_id} "
        f"(score={res['guides'][0].composite_score:.3f}) | MLP 5-fold CV r={res['mlp_cv_corr']:.3f}"
    )
    print()
    print(render_accessibility_profile(res["unpaired_probs"], res["guides"][:4]))
    print()
    print(
        render_collateral_curve(
            res["collateral_traj"],
            res["ssa_t"],
            res["ssa_mean_nm"],
            gain=res["collateral_params"].fluorescence_gain,
        )
    )
    print()
    print(render_cnv_correction_plot(res["cnv_correction"]))
    print()
    print(render_gi_heatmap(res["epistasis"]))
    print()
    print(render_causal_dag_edges(res["causal_grn"].gene_names, res["causal_grn"].w_interventional))
    print()
    print(render_active_learning_curve(res["active_learning"]))
    print()
    print(render_sobol_bars(res["sensitivity"]))
    print()
    print(render_benchmark_table(res["benchmarks"]))
    if args.output:
        write_json_report(
            args.output,
            {
                "top_guide": res["guides"][0].guide_id,
                "lod95_pm": res["droplet_lod"]["lod95_pm"],
                "roc_auc_corrected": res["cnv_correction"].roc_auc_corrected,
                "gi_completion_rmse": res["epistasis"].completion_rmse,
                "mixscape_auroc": res["perturbseq_result"].mixscape_auroc,
                "grn_f1_int": res["causal_grn"].metrics_int["f1"],
                "al_enrichment": res["active_learning"].enrichment_ratio,
                "benchmarks_passed": sum(1 for c in res["benchmarks"] if c.passed),
            },
        )
    return 0 if all(c.passed for c in res["benchmarks"]) else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level Casiplex argparse CLI parser."""
    parser = argparse.ArgumentParser(
        prog="casiplex",
        description=(
            "Casiplex: RNA-targeting CRISPR-Cas13d guide biophysics, collateral cleavage kinetics, "
            "combinatorial epistasis, and single-cell Perturb-seq causal inference."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_des = sub.add_parser(
        "design", help="Score Cas13d guides with McCaskill accessibility and off-targets."
    )
    p_des.add_argument("--fasta", type=str, default=None, help="Optional FASTA file of transcripts.")
    p_des.add_argument("--spacer-len", type=int, default=23)
    p_des.add_argument("--temp", type=float, default=37.0)
    p_des.add_argument("--step", type=int, default=3)
    p_des.add_argument("--top-k", type=int, default=5)
    p_des.add_argument("--seed", type=int, default=42)
    p_des.add_argument("--output", type=str, default=None)
    p_des.set_defaults(func=_cmd_design)

    p_col = sub.add_parser(
        "collateral", help="Simulate HEPN trans-cleavage ODE, Gillespie SSA, LoD, and TRF fit."
    )
    p_col.add_argument("--target-nm", type=float, default=0.4)
    p_col.add_argument("--rnp-nm", type=float, default=20.0)
    p_col.add_argument("--reporter-nm", type=float, default=450.0)
    p_col.add_argument("--duration", type=float, default=240.0)
    p_col.add_argument("--seed", type=int, default=42)
    p_col.add_argument("--output", type=str, default=None)
    p_col.set_defaults(func=_cmd_collateral)

    p_scr = sub.add_parser("screen", help="Run pooled screen NB-EB stats, RRA, BAGEL, and CNV deconvolution.")
    p_scr.add_argument("--genes", type=int, default=80)
    p_scr.add_argument("--seed", type=int, default=42)
    p_scr.add_argument("--output", type=str, default=None)
    p_scr.set_defaults(func=_cmd_screen)

    p_epi = sub.add_parser(
        "epistasis", help="Score dual-guide synthetic lethality, completion, and clustering."
    )
    p_epi.add_argument("--genes", type=int, default=16)
    p_epi.add_argument("--seed", type=int, default=42)
    p_epi.add_argument("--output", type=str, default=None)
    p_epi.set_defaults(func=_cmd_epistasis)

    p_ps = sub.add_parser("perturbseq", help="Run Perturb-seq EM, MIMOSCA, Mixscape, and NOTEARS causal DAG.")
    p_ps.add_argument("--genes", type=int, default=6)
    p_ps.add_argument("--seed", type=int, default=42)
    p_ps.add_argument("--output", type=str, default=None)
    p_ps.set_defaults(func=_cmd_perturbseq)

    p_opt = sub.add_parser("optimize", help="Optimize multiplex crRNA arrays and run active learning.")
    p_opt.add_argument("--k", type=int, default=4)
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.add_argument("--output", type=str, default=None)
    p_opt.set_defaults(func=_cmd_optimize)

    p_sen = sub.add_parser(
        "sensitivity", help="Run Jansen-Sobol and Morris global sensitivity analysis."
    )
    p_sen.add_argument("--samples", type=int, default=64)
    p_sen.add_argument("--seed", type=int, default=42)
    p_sen.add_argument("--output", type=str, default=None)
    p_sen.set_defaults(func=_cmd_sensitivity)

    p_ben = sub.add_parser("benchmark", help="Run all 10 quantitative verification benchmarks.")
    p_ben.add_argument("--seed", type=int, default=42)
    p_ben.add_argument("--output", type=str, default=None)
    p_ben.set_defaults(func=_cmd_benchmark)

    p_dem = sub.add_parser("demo", help="Execute full integrated Casiplex showcase.")
    p_dem.add_argument("--seed", type=int, default=42)
    p_dem.add_argument("--output", type=str, default=None)
    p_dem.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning POSIX exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
