"""Unit tests for Cas13d guide scoring, off-target indexing, and residual MLP."""

from __future__ import annotations

import numpy as np

from casiplex.guide_scorer import (
    CAS13D_SEED_PROFILE_23,
    ResidualKnockdownMLP,
    TranscriptomeOffTargetIndex,
    cross_validate_knockdown_mlp,
    extract_guide_features,
    has_g_quadruplex,
    has_homopolymer,
    mismatch_knockdown_matrix,
    score_transcript_guides,
)
from casiplex.io_formats import generate_synthetic_transcriptome
from casiplex.models import reverse_complement_rna


def test_motif_detectors() -> None:
    assert has_g_quadruplex("AAAGGGAUGGGAUGGGA")
    assert not has_g_quadruplex("ACGUACGUACGUACGU")
    assert has_homopolymer("ACGUUUUACG", min_len=4)
    assert not has_homopolymer("ACGUACGU", min_len=4)


def test_mismatch_matrix_seed_sensitivity() -> None:
    spacer = "ACGUACGUACGUACGUACGUACG"
    target = reverse_complement_rna(spacer)
    mm = mismatch_knockdown_matrix(spacer, target)
    assert mm.shape == (23, 4)
    # Exact match column entries must equal 1.0
    alpha = "ACGU"
    for i in range(23):
        exact_base = target[22 - i]
        assert np.isclose(mm[i, alpha.index(exact_base)], 1.0)
    # Peak seed region (index 16) drops harder on mismatches than 5' flank (index 0)
    seed_drop = 1.0 - float(np.mean(mm[16]))
    flank_drop = 1.0 - float(np.mean(mm[0]))
    assert CAS13D_SEED_PROFILE_23[16] > CAS13D_SEED_PROFILE_23[0]
    assert seed_drop > flank_drop


def test_off_target_index_detects_paralog() -> None:
    target, txs = generate_synthetic_transcriptome(seed=42)
    idx = TranscriptomeOffTargetIndex(txs, spacer_length=23, seed_len=5, max_edits=3)
    # Construct spacer targeting the NRAS-shared region inside KRAS exon3
    shared_target = txs[0].sequence[125:148]
    spacer = reverse_complement_rna(shared_target)
    hits, spec, records = idx.scan_off_targets(spacer, on_target_gene="KRAS")
    assert hits >= 1
    assert 0.0 < spec < 1.0
    assert any(r["gene_id"] == "NRAS" for r in records)


def test_score_transcript_guides_ranking_and_penalties() -> None:
    target, txs = generate_synthetic_transcriptome(seed=42)
    guides, unpaired = score_transcript_guides(target, txs, step=3, max_candidates=60)
    assert len(guides) >= 30
    assert len(unpaired) == len(target.sequence)
    scores = [g.composite_score for g in guides]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert any(len(g.penalties) > 0 for g in guides)
    # Guides hitting skipped exon2 should have lower isoform coverage than constitutive exon1/3
    assert any(g.isoform_coverage < 0.99 for g in guides)
    assert any(g.isoform_coverage > 0.99 for g in guides)


def test_residual_mlp_backprop_and_cv() -> None:
    target, txs = generate_synthetic_transcriptome(seed=42)
    guides, _ = score_transcript_guides(target, txs, step=4, max_candidates=45)
    feats = np.vstack([extract_guide_features(g) for g in guides])
    y = np.array([g.biophysics_score for g in guides], dtype=np.float64)

    mlp = ResidualKnockdownMLP(n_features=feats.shape[1], hidden_dim=12, seed=7)
    losses = mlp.fit(feats, y, epochs=220, lr=0.04)
    assert losses[-1] < losses[0] * 0.25

    rmse, corr, oof = cross_validate_knockdown_mlp(feats, y, n_folds=5, epochs=120, seed=42)
    assert oof.shape == y.shape
    assert rmse < 0.15
    assert corr > 0.60
