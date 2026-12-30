"""Unit tests for submodular selection, NSGA-II, crRNA array annealing, and GP active learning."""

from __future__ import annotations

import numpy as np
import pytest

from casiplex.active_learning import (
    MaternGaussianProcess,
    expected_improvement,
    run_active_learning_campaign,
    upper_confidence_bound,
)
from casiplex.epistasis import simulate_dual_guide_screen
from casiplex.exceptions import LibraryDesignError
from casiplex.guide_scorer import score_transcript_guides
from casiplex.io_formats import generate_synthetic_transcriptome
from casiplex.library_design import (
    crowding_distance,
    fast_non_dominated_sort,
    greedy_submodular_select,
    optimize_crrna_array_layout,
    optimize_multiplex_library,
)


def test_submodular_and_nsga2_mechanics() -> None:
    target, txs = generate_synthetic_transcriptome(seed=42)
    guides, _ = score_transcript_guides(target, txs, step=4, max_candidates=32)

    sel, obj = greedy_submodular_select(guides, k=4)
    assert len(sel) == 4 and len(set(sel)) == 4
    assert obj > 0.0
    with pytest.raises(LibraryDesignError):
        greedy_submodular_select(guides, k=0)

    # Known Pareto dominance geometry
    objs = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.6],
            [0.3, 0.3],  # dominated by [0.6, 0.6]
        ]
    )
    fronts = fast_non_dominated_sort(objs)
    assert set(fronts[0]) == {0, 1, 2}
    assert fronts[1] == [3]
    cd = crowding_distance(objs, fronts[0])
    assert np.isinf(cd[0]) or np.isinf(cd[1])


def test_crrna_array_annealing_and_multiplex_pipeline() -> None:
    target, txs = generate_synthetic_transcriptome(seed=42)
    guides, _ = score_transcript_guides(target, txs, step=3, max_candidates=30)
    lib = optimize_multiplex_library(guides, k=4, seed=42)
    assert len(lib.submodular_guide_ids) == 4
    assert len(lib.pareto_indices) >= 1
    assert lib.array_layout.optimized_cross_energy <= lib.array_layout.initial_cross_energy + 1e-9

    layout = optimize_crrna_array_layout(guides[:8], n_iterations=250, seed=42)
    assert set(layout.ordered_guide_ids) == {g.guide_id for g in guides[:8]}
    assert layout.optimized_cross_energy <= layout.initial_cross_energy + 1e-9


def test_matern_gp_and_active_learning_enrichment() -> None:
    rng = np.random.default_rng(42)
    x = rng.uniform(-2.0, 2.0, size=(24, 1))
    y = np.sin(x[:, 0]) + rng.normal(0.0, 0.05, size=24)
    gp = MaternGaussianProcess()
    gp.fit(x, y, tune=True)
    mu, sd = gp.predict(np.array([[0.0], [1.5], [3.5]]))
    assert abs(float(mu[0])) < 0.35
    assert float(sd[2]) > float(sd[0])  # higher uncertainty away from training data

    ei = expected_improvement(mu, sd, best_y=float(np.max(y)))
    ucb = upper_confidence_bound(mu, sd, beta=1.5)
    assert np.all(ei >= 0.0)
    assert np.all(ucb >= mu)

    dg = simulate_dual_guide_screen(n_genes=16, n_replicates=4, n_pathways=4, seed=42)
    al = run_active_learning_campaign(dg, init_frac=0.18, n_rounds=4, batch_size=8, seed=42)
    assert len(al.rounds) == 5
    assert al.cumulative_hits_ei[-1] >= al.cumulative_hits_random[-1]
    assert al.enrichment_ratio >= 1.15
    assert len(al.next_batch_pairs) == 8
