"""Unit tests for RNA:RNA thermodynamics, MFE folding, and McCaskill partition function."""

from __future__ import annotations

import numpy as np
import pytest

from casiplex.exceptions import SequenceValidationError, ThermodynamicsError
from casiplex.models import DEFAULT_CASRX_DR, normalize_rna, reverse_complement_rna
from casiplex.thermodynamics import (
    analyze_rna_structure,
    cross_hybridization_energy,
    crrna_folding_analysis,
    duplex_thermodynamics,
    effective_salt_molar,
    fold_rna_mfe,
    mccaskill_partition,
    single_mismatch_penalty,
    window_opening_energy,
)


def test_normalize_and_reverse_complement() -> None:
    assert normalize_rna("acgtT") == "ACGUU"
    assert reverse_complement_rna("AUGC") == "GCAU"
    with pytest.raises(SequenceValidationError):
        normalize_rna("ACGN")
    with pytest.raises(SequenceValidationError):
        normalize_rna("   ")


def test_duplex_thermodynamics_and_salt_dependence() -> None:
    spacer = "GGCCACUGUCGAAGUAGCUCAGA"
    target = reverse_complement_rna(spacer)
    dh, ds, dg_low, tm_low = duplex_thermodynamics(spacer, target, na_molar=0.05, mg_molar=0.0)
    _, _, dg_high, tm_high = duplex_thermodynamics(spacer, target, na_molar=0.5, mg_molar=0.01)
    assert dh < -120.0
    assert ds < -300.0
    assert dg_high < dg_low  # Higher salt stabilizes RNA:RNA duplex
    assert tm_high > tm_low
    assert effective_salt_molar(0.1, 0.01) > effective_salt_molar(0.1, 0.0)


def test_mismatch_penalty_hierarchy() -> None:
    assert single_mismatch_penalty("G", "C") == 0.0
    wobble = single_mismatch_penalty("G", "U")
    purine = single_mismatch_penalty("G", "G")
    assert 0.0 < wobble < purine
    with pytest.raises(SequenceValidationError):
        duplex_thermodynamics("ACGU", "ACG")


def test_fold_rna_mfe_hairpin_recovery() -> None:
    hairpin = "GGGGGGUUUUCCCCCC"
    mfe, db, pairs = fold_rna_mfe(hairpin)
    assert mfe < -8.0
    assert db.count("(") == db.count(")")
    assert len(pairs) >= 5
    # Verify dot-bracket nesting consistency
    depth = 0
    for ch in db:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        assert depth >= 0
    assert depth == 0


def test_mccaskill_partition_symmetry_and_bounds() -> None:
    seq = "GGGCCCUUAGGGCCCCAAAAAGGGGGCCUU"
    p_mat, unpaired, log_q = mccaskill_partition(seq, temperature_c=37.0, max_span=30)
    assert np.allclose(p_mat, p_mat.T, atol=1e-12)
    assert np.all(p_mat >= 0.0) and np.all(p_mat <= 1.0)
    assert np.all(p_mat.sum(axis=1) <= 1.0 + 1e-9)
    assert np.all(unpaired >= 0.0) and np.all(unpaired <= 1.0)
    assert np.isfinite(log_q) and log_q >= 0.0

    # Hairpin stem bases should be less unpaired than loop AAAA
    fold = analyze_rna_structure("GGGGGGAAAAACCCCCC")
    assert float(np.mean(fold.unpaired_probs[6:11])) > float(np.mean(fold.unpaired_probs[:5]))


def test_opening_energy_and_crrna_interference() -> None:
    unpaired = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.1])
    dg_open_hi = window_opening_energy(unpaired, 0, 3)
    dg_open_lo = window_opening_energy(unpaired, 3, 6)
    assert dg_open_lo > dg_open_hi >= 0.0
    with pytest.raises(ThermodynamicsError):
        window_opening_energy(unpaired, 4, 2)

    dg_cr, dr_frac, db = crrna_folding_analysis(DEFAULT_CASRX_DR, "CUACGUACGACUGAUGACUAGCU")
    assert dg_cr <= 0.0
    assert 0.0 <= dr_frac <= 1.0
    assert len(db) == len(DEFAULT_CASRX_DR) + 23

    # Complementary spacers exhibit strongly negative cross-hybridization energy
    s1 = "GGCCGGCCGGCCGGCCGGCCGGC"
    s2 = reverse_complement_rna(s1)
    assert cross_hybridization_energy(s1, s2) < -15.0
    assert cross_hybridization_energy("AAAAAAAAAAAAAAA", "AAAAAAAAAAAAAAA") == 0.0
