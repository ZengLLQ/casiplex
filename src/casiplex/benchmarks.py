"""Ten quantitative verification, conservation-law, and theoretical-bound benchmarks."""

from __future__ import annotations

from typing import List

import numpy as np

from casiplex.active_learning import run_active_learning_campaign
from casiplex.causal_grn import acyclicity_constraint, infer_causal_grn
from casiplex.cnv_correction import deconvolve_cnv_bias
from casiplex.collateral_kinetics import (
    calibrate_collateral_params,
    compare_solvers,
    gillespie_collateral_ssa,
    solve_collateral_radau,
)
from casiplex.epistasis import analyze_dual_guide_epistasis, simulate_dual_guide_screen
from casiplex.io_formats import generate_synthetic_transcriptome
from casiplex.models import BenchmarkCheck, CollateralParams
from casiplex.perturbseq import analyze_perturbseq, simulate_perturbseq
from casiplex.screen_stats import analyze_pooled_screen, simulate_pooled_screen
from casiplex.sensitivity import jansen_sobol_indices
from casiplex.thermodynamics import analyze_rna_structure


def run_all_benchmarks(seed: int = 42) -> List[BenchmarkCheck]:
    """Execute all 10 Casiplex quantitative correctness and performance benchmarks."""
    checks: List[BenchmarkCheck] = []

    # B01: McCaskill partition symmetry and probability stochasticity
    target, _txs = generate_synthetic_transcriptome(seed=seed)
    fold = analyze_rna_structure(target.sequence[:65], temperature_c=37.0, max_span=35)
    sym_err = float(np.max(np.abs(fold.pair_prob_matrix - fold.pair_prob_matrix.T)))
    row_max = float(np.max(fold.pair_prob_matrix.sum(axis=1)))
    p_valid = (
        sym_err < 1e-12
        and row_max <= 1.0 + 1e-9
        and float(np.min(fold.unpaired_probs)) >= 0.0
        and float(np.max(fold.unpaired_probs)) <= 1.0
    )
    checks.append(
        BenchmarkCheck(
            check_id="B01",
            name="McCaskill symmetry & stochasticity",
            metric_name="sym_err",
            measured=sym_err,
            threshold="< 1e-10",
            passed=p_valid,
        )
    )

    # B02: Cas13d HEPN ODE mass conservation and Radau vs Dormand-Prince RK45 agreement
    params = CollateralParams(target_nm=0.4, rnp_nm=20.0, reporter_nm=450.0)
    t_eval = np.linspace(0.0, 240.0, 49)
    cmp_res = compare_solvers(params, t_eval)
    max_mass_err = max(
        cmp_res["radau_mass_err_rnp"],
        cmp_res["radau_mass_err_target"],
        cmp_res["radau_mass_err_reporter"],
        cmp_res["rk45_mass_err_rnp"],
        cmp_res["rk45_mass_err_target"],
        cmp_res["rk45_mass_err_reporter"],
    )
    checks.append(
        BenchmarkCheck(
            check_id="B02",
            name="Cas13d ODE mass conservation & RK45",
            metric_name="rel_l2_diff",
            measured=cmp_res["rel_l2_diff"],
            threshold="< 1e-3",
            passed=cmp_res["rel_l2_diff"] < 1e-3 and max_mass_err < 1e-6,
        )
    )

    # B03: Gillespie SSA mean convergence to deterministic ODE trajectory
    ssa_p = CollateralParams(target_nm=0.5, rnp_nm=10.0, reporter_nm=120.0, k_cat_trans_s=4.0)
    t_ssa, mean_nm, _std_nm = gillespie_collateral_ssa(
        ssa_p, volume_pl=20.0, t_end_s=120.0, n_trajectories=20, n_grid=25, seed=seed
    )
    det_traj = solve_collateral_radau(ssa_p, t_ssa)
    det_cleaved = det_traj.states[:, 7]
    ssa_rel_err = float(np.mean(np.abs(mean_nm - det_cleaved)) / max(float(np.max(det_cleaved)), 1.0))
    checks.append(
        BenchmarkCheck(
            check_id="B03",
            name="Gillespie SSA vs ODE mean agreement",
            metric_name="mean_rel_err",
            measured=ssa_rel_err,
            threshold="< 0.15",
            passed=ssa_rel_err < 0.15,
        )
    )

    # B04: Inverse TRF calibration parameter recovery on noisy fluorescence data
    rng = np.random.default_rng(seed)
    t_cal = np.linspace(0.0, 240.0, 31)
    true_p = CollateralParams(k_on_nm_inv_s=0.09, k_cat_trans_s=11.0, km_trans_nm=170.0)
    y_true = solve_collateral_radau(true_p, t_cal).fluorescence
    y_noisy = np.maximum(0.0, y_true + rng.normal(0.0, 2.0, size=y_true.size))
    cal = calibrate_collateral_params(
        t_cal,
        y_noisy,
        CollateralParams(k_on_nm_inv_s=0.07, k_cat_trans_s=9.0, km_trans_nm=200.0),
        n_starts=2,
        seed=seed,
    )
    fit_rel_rmse = float(str(cal["rmse"])) / max(float(np.max(y_true)), 1.0)
    checks.append(
        BenchmarkCheck(
            check_id="B04",
            name="TRF fluorescence calibration fit",
            metric_name="rel_rmse",
            measured=fit_rel_rmse,
            threshold="< 0.05",
            passed=fit_rel_rmse < 0.05,
        )
    )

    # B05: CNV spline-ALS deconvolution ROC-AUC lift on amplified non-essential decoys
    scr = simulate_pooled_screen(n_genes=80, guides_per_gene=4, n_cell_lines=4, seed=seed)
    st = analyze_pooled_screen(scr, seed=seed)
    cnv = deconvolve_cnv_bias(scr, st.guide_lfc)
    auc_gain = cnv.roc_auc_corrected - cnv.roc_auc_raw
    checks.append(
        BenchmarkCheck(
            check_id="B05",
            name="CNV spline-ALS ROC-AUC improvement",
            metric_name="auc_corr",
            measured=cnv.roc_auc_corrected,
            threshold=">= 0.90",
            passed=cnv.roc_auc_corrected >= 0.90 and auc_gain >= 0.05,
        )
    )

    # B06: Soft-Impute matrix completion accuracy on sparse GI screen
    dg = simulate_dual_guide_screen(n_genes=16, n_replicates=4, n_pathways=4, seed=seed)
    epi = analyze_dual_guide_epistasis(dg, mask_fraction=0.25, seed=seed)
    zero_rmse = float(np.sqrt(np.mean(epi.gi_matrix ** 2)))
    checks.append(
        BenchmarkCheck(
            check_id="B06",
            name="Soft-Impute GI completion RMSE",
            metric_name="rmse",
            measured=epi.completion_rmse,
            threshold=f"< {zero_rmse:.2f}",
            passed=epi.completion_rmse < zero_rmse * 0.85,
        )
    )

    # B07: Perturb-seq guide assignment EM accuracy & Mixscape escape AUROC
    ps_data = simulate_perturbseq(n_genes=6, cells_per_target=55, n_ntc_cells=90, seed=seed)
    ps_res = analyze_perturbseq(ps_data, seed=seed)
    checks.append(
        BenchmarkCheck(
            check_id="B07",
            name="Mixscape escape detection AUROC",
            metric_name="auroc",
            measured=ps_res.mixscape_auroc,
            threshold=">= 0.80",
            passed=ps_res.mixscape_auroc >= 0.80 and ps_res.assignment_accuracy >= 0.95,
        )
    )

    # B08: Interventional NOTEARS acyclicity & causal DAG recovery F1
    grn = infer_causal_grn(ps_data, ps_res.assigned_guide, escaped_mask=ps_res.mixscape_escaped_mask)
    h_check, _ = acyclicity_constraint(grn.w_interventional)
    checks.append(
        BenchmarkCheck(
            check_id="B08",
            name="NOTEARS causal DAG acyclicity & F1",
            metric_name="f1_int",
            measured=grn.metrics_int["f1"],
            threshold=">= 0.55",
            passed=h_check < 1e-5 and grn.metrics_int["f1"] >= 0.55,
        )
    )

    # B09: Active learning GP-EI hit enrichment over random batch screening
    al = run_active_learning_campaign(dg, init_frac=0.18, n_rounds=4, batch_size=8, seed=seed)
    checks.append(
        BenchmarkCheck(
            check_id="B09",
            name="GP-EI active learning enrichment",
            metric_name="enrichment",
            measured=al.enrichment_ratio,
            threshold=">= 1.15x",
            passed=al.enrichment_ratio >= 1.15,
        )
    )

    # B10: Analytical Ishigami Sobol total-order sum theorem (sum ST_i >= 1 - eps)
    def _ishigami(x: np.ndarray) -> float:
        a, b = 7.0, 0.1
        return float(np.sin(x[0]) + a * np.sin(x[1]) ** 2 + b * (x[2] ** 4) * np.sin(x[0]))

    sobol_rep = jansen_sobol_indices(
        _ishigami,
        [(-np.pi, np.pi)] * 3,
        ("x1", "x2", "x3"),
        n_base=256,
        n_bootstrap=40,
        seed=seed,
    )
    st_sum = float(np.sum(sobol_rep.sobol_st))
    checks.append(
        BenchmarkCheck(
            check_id="B10",
            name="Sobol Ishigami total-order sum",
            metric_name="sum_ST",
            measured=st_sum,
            threshold=">= 0.95",
            passed=st_sum >= 0.95 and float(sobol_rep.sobol_st[1]) > 0.30,
        )
    )

    return checks
