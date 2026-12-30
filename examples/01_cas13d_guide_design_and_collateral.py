"""Example 1: Cas13d RNA-targeting guide design, collateral kinetics, and TRF calibration."""

from __future__ import annotations

import numpy as np

from casiplex.ascii_viz import (
    render_accessibility_profile,
    render_collateral_curve,
    render_mismatch_heatmap,
)
from casiplex.collateral_kinetics import (
    calibrate_collateral_params,
    compare_solvers,
    gillespie_collateral_ssa,
    simulate_droplet_lod,
    solve_collateral_radau,
)
from casiplex.guide_scorer import (
    cross_validate_knockdown_mlp,
    extract_guide_features,
    mismatch_knockdown_matrix,
    score_transcript_guides,
)
from casiplex.io_formats import generate_synthetic_transcriptome
from casiplex.models import CollateralParams


def main() -> None:
    target, transcriptome = generate_synthetic_transcriptome(seed=42)
    guides, unpaired = score_transcript_guides(target, transcriptome, step=3, max_candidates=60)
    print(f"Designed {len(guides)} Cas13d guides for {target.transcript_id} ({len(target.sequence)} nt)")
    print(render_accessibility_profile(unpaired, guides[:4]))

    top = guides[0]
    print(
        f"\nTop guide {top.guide_id}: pos={top.start}-{top.end}, dG_dup={top.dg_duplex:.2f}, "
        f"dG_open={top.dg_open:.2f}, spec={top.specificity_score:.3f}, cov={top.isoform_coverage:.2f}"
    )
    mm = mismatch_knockdown_matrix(top.spacer_seq, top.target_seq)
    print(render_mismatch_heatmap(mm, top.spacer_seq))

    rng = np.random.default_rng(42)
    feats = np.vstack([extract_guide_features(g) for g in guides])
    y_raw = np.array([g.biophysics_score for g in guides]) + rng.normal(0.0, 0.03, len(guides))
    y = np.clip(y_raw, 0.02, 0.98)
    rmse, corr, _ = cross_validate_knockdown_mlp(feats, y, n_folds=5, epochs=120, seed=42)
    print(f"\nResidual MLP 5-fold CV: RMSE={rmse:.4f}, Pearson r={corr:.3f}")

    params = CollateralParams(target_nm=0.4, rnp_nm=20.0, reporter_nm=450.0)
    t_eval = np.linspace(0.0, 240.0, 49)
    traj = solve_collateral_radau(params, t_eval)
    chk = compare_solvers(params, t_eval)
    ssa_t, ssa_mean, _ = gillespie_collateral_ssa(
        CollateralParams(target_nm=0.4, rnp_nm=10.0, reporter_nm=120.0, k_cat_trans_s=4.0),
        volume_pl=20.0,
        t_end_s=120.0,
        n_trajectories=16,
        n_grid=25,
        seed=42,
    )
    print("\n" + render_collateral_curve(traj, ssa_t, ssa_mean, gain=params.fluorescence_gain))
    print(f"Radau vs RK45 rel L2 diff={chk['rel_l2_diff']:.2e}")

    lod = simulate_droplet_lod(params, n_droplets=120, seed=42)
    noisy = np.maximum(0.0, traj.fluorescence[::2] + rng.normal(0.0, 2.0, len(t_eval[::2])))
    cal = calibrate_collateral_params(t_eval[::2], noisy, params, n_starts=2, seed=42)
    ci_lo, ci_hi = cal["k_cat_ci95"]
    print(
        f"Droplet digital LoD95={lod['lod95_pm']:.3f} pM | "
        f"k_cat_hat={cal['k_cat_hat']:.2f} s^-1 (95% CI {ci_lo:.2f}-{ci_hi:.2f})"
    )


if __name__ == "__main__":
    main()
