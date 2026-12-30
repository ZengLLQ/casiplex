"""Unit tests for data models, validation invariants, and strict 7-bit ASCII visualizers."""

from __future__ import annotations

import numpy as np
import pytest

from casiplex.ascii_viz import (
    is_ascii7,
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
from casiplex.exceptions import (
    ScreenDataError,
    SequenceValidationError,
    ThermodynamicsError,
)
from casiplex.models import CasiplexConfig, PooledScreenData, Transcript
from casiplex.pipeline import run_demo_pipeline


def test_model_validation_guards() -> None:
    with pytest.raises(SequenceValidationError):
        Transcript("t1", "g1", "ACGU", exon_bounds=((0, 10),))
    with pytest.raises(SequenceValidationError):
        Transcript("t1", "", "ACGU")
    with pytest.raises(ThermodynamicsError):
        CasiplexConfig(temperature_c=120.0)
    with pytest.raises(ThermodynamicsError):
        CasiplexConfig(na_molar=0.0)
    with pytest.raises(ScreenDataError):
        PooledScreenData(
            counts_t0=np.zeros((2, 2)),
            counts_t1=np.zeros((3, 2)),
            guide_ids=("g1", "g2"),
            gene_ids=("A", "B"),
            guide_chroms=("chr1", "chr1"),
            guide_positions=np.array([10, 20]),
            cell_line_cn=np.full((2, 2), 2.0),
            is_ntc=np.array([False, False]),
            is_essential=np.array([False, False]),
            is_nonessential=np.array([True, True]),
            is_amplified_nonessential=np.array([False, False]),
        )


def test_all_ascii_visualizers_emit_strict_7bit_ascii() -> None:
    res = run_demo_pipeline(CasiplexConfig(seed=42, sobol_samples=32))
    outputs = [
        render_accessibility_profile(res["unpaired_probs"], res["guides"][:4]),
        render_mismatch_heatmap(res["mismatch_matrix"], res["guides"][0].spacer_seq),
        render_collateral_curve(
            res["collateral_traj"],
            res["ssa_t"],
            res["ssa_mean_nm"],
            gain=res["collateral_params"].fluorescence_gain,
        ),
        render_cnv_correction_plot(res["cnv_correction"]),
        render_gi_heatmap(res["epistasis"]),
        render_causal_dag_edges(res["causal_grn"].gene_names, res["causal_grn"].w_interventional),
        render_active_learning_curve(res["active_learning"]),
        render_sobol_bars(res["sensitivity"]),
        render_benchmark_table(res["benchmarks"]),
    ]
    for out in outputs:
        assert len(out) > 20
        assert is_ascii7(out), f"Non-ASCII character detected in:\n{out[:200]}"
