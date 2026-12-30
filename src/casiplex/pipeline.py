"""High-level orchestration pipeline tying all Casiplex subsystems together."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from casiplex.active_learning import run_active_learning_campaign
from casiplex.benchmarks import run_all_benchmarks
from casiplex.causal_grn import infer_causal_grn
from casiplex.cnv_correction import deconvolve_cnv_bias
from casiplex.collateral_kinetics import (
    calibrate_collateral_params,
    gillespie_collateral_ssa,
    simulate_droplet_lod,
    solve_collateral_radau,
)
from casiplex.epistasis import analyze_dual_guide_epistasis, simulate_dual_guide_screen
from casiplex.guide_scorer import (
    cross_validate_knockdown_mlp,
    extract_guide_features,
    mismatch_knockdown_matrix,
    score_transcript_guides,
)
from casiplex.io_formats import generate_synthetic_transcriptome
from casiplex.library_design import optimize_multiplex_library
from casiplex.models import CasiplexConfig, CollateralParams
from casiplex.perturbseq import analyze_perturbseq, simulate_perturbseq
from casiplex.screen_stats import analyze_pooled_screen, simulate_pooled_screen
from casiplex.sensitivity import analyze_cas13d_sensitivity


def run_demo_pipeline(config: CasiplexConfig | None = None) -> Dict[str, Any]:
    """Execute the full integrated Casiplex workflow across all 7 subsystems.

    Returns a rich dictionary containing structured result objects suitable for
    terminal ASCII rendering, JSON serialization, or programmatic inspection.
    """
    cfg = config or CasiplexConfig()
    rng = np.random.default_rng(cfg.seed)

    # 1. Cas13d guide design + mismatch profile + residual MLP CV
    target_tx, transcriptome = generate_synthetic_transcriptome(seed=cfg.seed)
    guides, unpaired = score_transcript_guides(
        target_tx,
        transcriptome,
        spacer_length=cfg.spacer_length,
        direct_repeat=cfg.direct_repeat,
        temperature_c=cfg.temperature_c,
        na_molar=cfg.na_molar,
        mg_molar=cfg.mg_molar,
        step=3,
        max_candidates=60,
    )
    top_guide = guides[0]
    mm_mat = mismatch_knockdown_matrix(
        top_guide.spacer_seq, top_guide.target_seq, temperature_c=cfg.temperature_c
    )
    feat_mat = np.vstack([extract_guide_features(g) for g in guides])
    y_synth = np.clip(
        np.array([g.biophysics_score for g in guides]) + rng.normal(0.0, 0.04, size=len(guides)),
        0.02,
        0.98,
    )
    mlp_rmse, mlp_corr, _ = cross_validate_knockdown_mlp(
        feat_mat, y_synth, n_folds=5, epochs=120, seed=cfg.seed
    )

    # 2. Collateral trans-cleavage kinetics + Gillespie SSA + droplet LoD + TRF fit
    col_params = CollateralParams(target_nm=0.4, rnp_nm=20.0, reporter_nm=450.0)
    t_eval = np.linspace(0.0, 300.0, 61)
    traj = solve_collateral_radau(col_params, t_eval)
    ssa_t, ssa_mean, _ssa_std = gillespie_collateral_ssa(
        CollateralParams(target_nm=0.4, rnp_nm=10.0, reporter_nm=120.0, k_cat_trans_s=4.0),
        volume_pl=20.0,
        t_end_s=120.0,
        n_trajectories=16,
        n_grid=25,
        seed=cfg.seed,
    )
    lod_res = simulate_droplet_lod(col_params, n_droplets=120, seed=cfg.seed)
    noisy_y = np.maximum(0.0, traj.fluorescence[::2] + rng.normal(0.0, 2.0, size=len(t_eval[::2])))
    cal_res = calibrate_collateral_params(t_eval[::2], noisy_y, col_params, n_starts=2, seed=cfg.seed)

    # 3. Pooled screen statistics & CNV spline-ALS deconvolution
    screen = simulate_pooled_screen(n_genes=80, guides_per_gene=4, n_cell_lines=4, seed=cfg.seed)
    screen_res = analyze_pooled_screen(screen, seed=cfg.seed)
    cnv_res = deconvolve_cnv_bias(screen, screen_res.guide_lfc)

    # 4. Combinatorial dual-guide epistasis, Soft-Impute, spectral clustering
    dg = simulate_dual_guide_screen(n_genes=16, n_replicates=4, n_pathways=4, seed=cfg.seed)
    epi_res = analyze_dual_guide_epistasis(dg, seed=cfg.seed)

    # 5. Perturb-seq EM + MIMOSCA + Mixscape + Interventional NOTEARS causal DAG
    ps_data = simulate_perturbseq(n_genes=6, cells_per_target=55, n_ntc_cells=90, seed=cfg.seed)
    ps_res = analyze_perturbseq(ps_data, seed=cfg.seed)
    grn_res = infer_causal_grn(ps_data, ps_res.assigned_guide, escaped_mask=ps_res.mixscape_escaped_mask)

    # 6. Multiplex library optimization & Bayesian active learning
    lib_res = optimize_multiplex_library(guides, k=4, temperature_c=cfg.temperature_c, seed=cfg.seed)
    al_res = run_active_learning_campaign(dg, seed=cfg.seed)

    # 7. Global sensitivity analysis & quantitative verification benchmarks
    sens_res = analyze_cas13d_sensitivity(col_params, n_base=cfg.sobol_samples // 2, seed=cfg.seed)
    bench_checks = run_all_benchmarks(seed=cfg.seed)

    return {
        "target_transcript": target_tx,
        "guides": guides,
        "unpaired_probs": unpaired,
        "mismatch_matrix": mm_mat,
        "mlp_cv_rmse": mlp_rmse,
        "mlp_cv_corr": mlp_corr,
        "collateral_params": col_params,
        "collateral_traj": traj,
        "ssa_t": ssa_t,
        "ssa_mean_nm": ssa_mean,
        "droplet_lod": lod_res,
        "calibration": cal_res,
        "screen_stats": screen_res,
        "cnv_correction": cnv_res,
        "epistasis": epi_res,
        "perturbseq_result": ps_res,
        "causal_grn": grn_res,
        "library_opt": lib_res,
        "active_learning": al_res,
        "sensitivity": sens_res,
        "benchmarks": bench_checks,
    }
