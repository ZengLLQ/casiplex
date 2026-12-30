"""CRISPR-Cas13d (CasRx) guide-RNA biophysical scoring, off-target search, and MLP calibration.

Models RfxCas13d RNA-targeting specificity using:
  1. Target-RNA McCaskill accessibility energy (dG_open) and RNA:RNA duplex dG.
  2. crRNA direct-repeat/spacer interference from stacking-aware MFE folding.
  3. Position-specific Cas13d seed/central mismatch intolerance profile (nt 15-21 peak).
  4. Motif liability filters (U6 Pol-III terminator UUUU, G-quadruplex, homopolymers, GC extremes).
  5. Spaced-seed k-mer transcriptome index with banded edit-distance verification and
     Boltzmann occupancy off-target specificity index.
  6. Multi-isoform constitutive coverage scoring.
  7. Pure-NumPy L2-regularized Residual MLP knockdown predictor trained with exact
     analytic backpropagation and k-fold cross-validation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from casiplex.exceptions import SequenceValidationError
from casiplex.models import (
    DEFAULT_CASRX_DR,
    FloatArray,
    GuideCandidate,
    Transcript,
    normalize_rna,
    reverse_complement_rna,
)
from casiplex.thermodynamics import (
    GAS_CONST_KCAL,
    T0_KELVIN,
    analyze_rna_structure,
    crrna_folding_analysis,
    duplex_thermodynamics,
    single_mismatch_penalty,
    window_opening_energy,
)

# Empirical RfxCas13d positional mismatch intolerance weights for a 23-nt spacer
# (5'->3' spacer coords; central region positions 15-21 strongly govern cleavage).
CAS13D_SEED_PROFILE_23: Tuple[float, ...] = (
    0.20, 0.24, 0.28, 0.32, 0.36,
    0.42, 0.46, 0.50, 0.55, 0.58,
    0.62, 0.66, 0.72, 0.80, 0.90,
    0.98, 1.00, 0.97, 0.94, 0.88,
    0.80, 0.52, 0.35,
)

# Mild RfxCas13d PFS preference (weakly disfavors G immediately 3' of target in some orthologs)
PFS_BONUS: Dict[str, float] = {"A": 0.03, "U": 0.02, "C": 0.02, "G": -0.02}


def positional_sensitivity_profile(spacer_length: int) -> Tuple[float, ...]:
    """Interpolate the empirical RfxCas13d mismatch intolerance profile to ``spacer_length``."""
    x_src = np.linspace(0.0, 1.0, len(CAS13D_SEED_PROFILE_23))
    x_dst = np.linspace(0.0, 1.0, spacer_length)
    interp = np.interp(x_dst, x_src, np.asarray(CAS13D_SEED_PROFILE_23, dtype=np.float64))
    return tuple(float(round(v, 4)) for v in interp)


def has_g_quadruplex(seq: str) -> bool:
    """Detect canonical putative G-quadruplex motifs ``G{3,}N{1,7}G{3,}N{1,7}G{3,}``."""
    rna = normalize_rna(seq)
    n = len(rna)
    runs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if rna[i] == "G":
            j = i
            while j < n and rna[j] == "G":
                j += 1
            if j - i >= 3:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if len(runs) < 3:
        return False
    for a in range(len(runs) - 2):
        gap1 = runs[a + 1][0] - runs[a][1]
        gap2 = runs[a + 2][0] - runs[a + 1][1]
        if 1 <= gap1 <= 7 and 1 <= gap2 <= 7:
            return True
    return False


def has_homopolymer(seq: str, min_len: int = 4) -> bool:
    """Return True if sequence contains any homopolymer run of length >= ``min_len``."""
    rna = normalize_rna(seq)
    return any(base * min_len in rna for base in "ACGU")


def mismatch_knockdown_matrix(
    spacer_rna: str,
    target_rna: str,
    temperature_c: float = 37.0,
) -> FloatArray:
    """Compute predicted relative knockdown activity for every single-base substitution.

    Args:
        spacer_rna: Guide spacer sequence (5'->3').
        target_rna: Matched target sequence (5'->3').
        temperature_c: Assay temperature in Celsius.

    Returns:
        Array of shape ``(len(spacer), 4)`` ordered by alphabet ``(A, C, G, U)``
        giving predicted relative knockdown fraction in ``[0, 1]``.
    """
    sp = normalize_rna(spacer_rna)
    tg = normalize_rna(target_rna)
    if len(sp) != len(tg):
        raise SequenceValidationError("Spacer and target lengths must match.")
    n = len(sp)
    weights = positional_sensitivity_profile(n)
    rt_eff = 2.1 * GAS_CONST_KCAL * (temperature_c + T0_KELVIN)
    alphabet = "ACGU"
    mat = np.ones((n, 4), dtype=np.float64)

    for i in range(n):
        tg_idx = n - 1 - i
        b_sp = sp[i]
        for j, alt_tg in enumerate(alphabet):
            if alt_tg == tg[tg_idx]:
                mat[i, j] = 1.0
                continue
            ddg = single_mismatch_penalty(b_sp, alt_tg)
            # Combine thermodynamic destabilization with positional Cas13d sensitivity
            eff_pen = ddg * (0.45 + 1.15 * weights[i])
            mat[i, j] = float(math.exp(-eff_pen / rt_eff))
    return mat


def _banded_edit_distance(a: str, b: str, max_dist: int = 3) -> int:
    """Compute Levenshtein distance banded by ``max_dist`` (returns ``max_dist + 1`` if exceeded)."""
    m, n = len(a), len(b)
    if abs(m - n) > max_dist:
        return max_dist + 1
    big = max_dist + 1
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [big] * (n + 1)
        lo = max(0, i - max_dist)
        hi = min(n, i + max_dist)
        if lo == 0:
            curr[0] = i
        row_min = curr[0]
        ai = a[i - 1]
        for j in range(max(1, lo), hi + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return big
        prev = curr
    return prev[n]


class TranscriptomeOffTargetIndex:
    """Spaced-seed k-mer index for fast Cas13d transcriptome off-target discovery.

    Indexes multiple non-overlapping seed blocks of length ``seed_len`` so any
    alignment within ``max_edits`` mismatches is guaranteed by the pigeonhole
    principle to share at least one exact seed hit.
    """

    def __init__(
        self,
        transcripts: Sequence[Transcript],
        spacer_length: int = 23,
        seed_len: int = 5,
        max_edits: int = 3,
    ) -> None:
        self.transcripts = tuple(transcripts)
        self.spacer_length = spacer_length
        self.seed_len = seed_len
        self.max_edits = max_edits
        self._index: Dict[str, List[Tuple[int, int]]] = {}
        self._build_index()

    def _build_index(self) -> None:
        k = self.seed_len
        for t_idx, tx in enumerate(self.transcripts):
            seq = tx.sequence
            n = len(seq)
            for pos in range(0, max(0, n - k + 1)):
                kmer = seq[pos : pos + k]
                self._index.setdefault(kmer, []).append((t_idx, pos))

    def scan_off_targets(
        self,
        spacer_rna: str,
        on_target_gene: str,
        temperature_c: float = 37.0,
    ) -> Tuple[int, float, List[Dict[str, object]]]:
        """Search all non-target genes for near-cognate Cas13d binding sites.

        Args:
            spacer_rna: Guide spacer sequence (5'->3').
            on_target_gene: Gene ID excluded as intended on-target.
            temperature_c: Assay temperature in Celsius.

        Returns:
            Tuple ``(hit_count, specificity_score, hit_records)``.
        """
        sp = normalize_rna(spacer_rna)
        ideal_target = reverse_complement_rna(sp)
        length = len(ideal_target)
        k = self.seed_len
        rt_eff = 2.0 * GAS_CONST_KCAL * (temperature_c + T0_KELVIN)
        weights = positional_sensitivity_profile(length)

        candidate_positions: Dict[Tuple[int, int], int] = {}
        # Partition target into consecutive seeds (pigeonhole coverage up to max_edits)
        n_seeds = min(self.max_edits + 1, max(1, length // k))
        for s_idx in range(n_seeds):
            offset = s_idx * k
            seed = ideal_target[offset : offset + k]
            if len(seed) < k:
                continue
            for t_idx, pos in self._index.get(seed, ()):
                tx = self.transcripts[t_idx]
                if tx.gene_id == on_target_gene:
                    continue
                start = pos - offset
                if start < 0 or start + length > len(tx.sequence):
                    continue
                candidate_positions[(t_idx, start)] = 1

        hits: List[Dict[str, object]] = []
        risk_sum = 0.0
        for t_idx, start in candidate_positions:
            tx = self.transcripts[t_idx]
            sub = tx.sequence[start : start + length]
            dist = _banded_edit_distance(ideal_target, sub, max_dist=self.max_edits)
            if dist <= self.max_edits:
                if len(sub) == length:
                    # Positional weighted mismatch penalty for exact-length alignments
                    ddg = 0.0
                    for idx in range(length):
                        if sp[idx] != reverse_complement_rna(sub[length - 1 - idx]):
                            ddg += single_mismatch_penalty(sp[idx], sub[length - 1 - idx]) * (
                                0.55 + 0.9 * weights[idx]
                            )
                else:
                    ddg = 2.8 * dist
                occ = math.exp(-ddg / rt_eff)
                expr_weight = math.log1p(tx.tpm) / math.log1p(10.0)
                risk_sum += occ * max(0.25, expr_weight)
                hits.append(
                    {
                        "transcript_id": tx.transcript_id,
                        "gene_id": tx.gene_id,
                        "start": start,
                        "edit_distance": dist,
                        "ddg_kcal_mol": round(ddg, 3),
                        "risk": round(occ, 4),
                    }
                )

        hits.sort(key=lambda r: float(str(r["risk"])), reverse=True)
        specificity = 1.0 / (1.0 + risk_sum)
        return len(hits), float(np.clip(specificity, 0.0, 1.0)), hits[:20]


def compute_isoform_coverage(
    target_seq: str,
    gene_transcripts: Sequence[Transcript],
) -> float:
    """Compute fraction of a gene's isoforms containing exact ``target_seq``."""
    if not gene_transcripts:
        return 1.0
    total_w = sum(max(tx.tpm, 1.0) for tx in gene_transcripts)
    hit_w = sum(max(tx.tpm, 1.0) for tx in gene_transcripts if target_seq in tx.sequence)
    return float(hit_w / total_w)


def extract_guide_features(candidate: GuideCandidate) -> FloatArray:
    """Build a 12-dimensional standardized biophysical feature vector for ML scoring."""
    sp = candidate.spacer_seq
    gc_dev = abs(candidate.gc_fraction - 0.50)
    seed_sub = sp[13:21] if len(sp) >= 21 else sp[-8:]
    seed_gc = (seed_sub.count("G") + seed_sub.count("C")) / max(1, len(seed_sub))
    return np.asarray(
        [
            candidate.dg_duplex / 40.0,
            candidate.dg_open / 12.0,
            candidate.dg_crrna_fold / 8.0,
            candidate.dg_effective / 35.0,
            candidate.dr_pairing_fraction,
            candidate.gc_fraction,
            gc_dev,
            seed_gc,
            (candidate.tm_c - 55.0) / 25.0,
            candidate.isoform_coverage,
            candidate.specificity_score,
            float(len(candidate.penalties)) / 3.0,
        ],
        dtype=np.float64,
    )


def score_transcript_guides(
    target_transcript: Transcript,
    transcriptome: Sequence[Transcript],
    spacer_length: int = 23,
    direct_repeat: str = DEFAULT_CASRX_DR,
    temperature_c: float = 37.0,
    na_molar: float = 0.15,
    mg_molar: float = 0.005,
    step: int = 3,
    max_candidates: int = 120,
    index: TranscriptomeOffTargetIndex | None = None,
) -> Tuple[List[GuideCandidate], FloatArray]:
    """Scan a target mRNA and score candidate Cas13d guides biophysically.

    Args:
        target_transcript: Primary transcript to target.
        transcriptome: Full collection of transcripts for isoform & off-target checks.
        spacer_length: Guide spacer length (default 23 nt for RfxCas13d).
        direct_repeat: Direct repeat RNA hairpin sequence.
        temperature_c: Assay temperature in Celsius.
        na_molar: Monovalent ionic concentration (M).
        mg_molar: Divalent Mg2+ concentration (M).
        step: Sliding-window stride along target transcript.
        max_candidates: Maximum number of windows evaluated for speed.
        index: Optional prebuilt off-target index.

    Returns:
        Tuple ``(ranked_guides, target_unpaired_probs)``.
    """
    seq = target_transcript.sequence
    if len(seq) < spacer_length + 1:
        raise SequenceValidationError(
            f"Transcript length ({len(seq)}) must exceed spacer_length ({spacer_length})."
        )

    fold = analyze_rna_structure(seq, temperature_c=temperature_c, max_span=36)
    gene_txs = [tx for tx in transcriptome if tx.gene_id == target_transcript.gene_id]
    if not gene_txs:
        gene_txs = [target_transcript]
    ot_index = index or TranscriptomeOffTargetIndex(
        transcriptome, spacer_length=spacer_length, seed_len=5, max_edits=3
    )
    seed_prof = positional_sensitivity_profile(spacer_length)

    max_start = len(seq) - spacer_length
    starts = list(range(0, max_start + 1, max(1, step)))
    if len(starts) > max_candidates:
        stride_idx = np.linspace(0, len(starts) - 1, max_candidates, dtype=int)
        starts = [starts[int(i)] for i in stride_idx]

    candidates: List[GuideCandidate] = []
    for k, start in enumerate(starts):
        end = start + spacer_length
        target_sub = seq[start:end]
        spacer = reverse_complement_rna(target_sub)
        pfs_base = seq[end] if end < len(seq) else "A"

        gc_frac = (spacer.count("G") + spacer.count("C")) / spacer_length
        _, _, dg_dup, tm_c = duplex_thermodynamics(
            spacer,
            target_sub,
            temperature_c=temperature_c,
            na_molar=na_molar,
            mg_molar=mg_molar,
        )
        dg_open = window_opening_energy(
            fold.unpaired_probs, start, end, temperature_c=temperature_c
        )
        dg_cr, dr_pair_frac, _ = crrna_folding_analysis(
            direct_repeat, spacer, temperature_c=temperature_c
        )
        # Net effective hybridization favors negative dg_dup, low dg_open, low crRNA self-fold
        dg_eff = dg_dup + dg_open - 0.5 * dg_cr

        penalties: List[str] = []
        penalty_val = 0.0
        if "UUUU" in spacer:
            penalties.append("pol3_u6_terminator")
            penalty_val += 0.32
        if has_g_quadruplex(spacer):
            penalties.append("g_quadruplex")
            penalty_val += 0.25
        elif has_homopolymer(spacer, min_len=4):
            penalties.append("homopolymer_4")
            penalty_val += 0.08
        if gc_frac < 0.30 or gc_frac > 0.72:
            penalties.append("gc_extreme")
            penalty_val += 0.16
        if dr_pair_frac > 0.25:
            penalties.append("dr_spacer_interference")
            penalty_val += 0.22

        # Smooth logistic components mapping biophysics -> [0, 1]
        access_score = 1.0 / (1.0 + math.exp((dg_open - 4.5) / 1.8))
        duplex_score = 1.0 / (1.0 + math.exp((dg_dup + 27.0) / 4.5))
        gc_score = math.exp(-((gc_frac - 0.50) / 0.18) ** 2)
        fold_score = math.exp(-2.8 * dr_pair_frac) * (1.0 / (1.0 + math.exp(-(dg_cr + 4.0) / 1.5)))
        biophysics = (
            0.34 * access_score
            + 0.28 * duplex_score
            + 0.20 * gc_score
            + 0.18 * fold_score
            + PFS_BONUS.get(pfs_base, 0.0)
            - penalty_val
        )
        biophysics = float(np.clip(biophysics, 0.02, 0.99))

        cov = compute_isoform_coverage(target_sub, gene_txs)
        ot_hits, spec, _ = ot_index.scan_off_targets(
            spacer, on_target_gene=target_transcript.gene_id, temperature_c=temperature_c
        )
        composite = float(np.clip(0.55 * biophysics + 0.30 * spec + 0.15 * cov, 0.0, 1.0))

        candidates.append(
            GuideCandidate(
                guide_id=f"{target_transcript.gene_id}_g{k:03d}_{start}",
                gene_id=target_transcript.gene_id,
                transcript_id=target_transcript.transcript_id,
                start=start,
                end=end,
                spacer_seq=spacer,
                target_seq=target_sub,
                pfs_base=pfs_base,
                gc_fraction=float(gc_frac),
                dg_duplex=float(dg_dup),
                dg_open=float(dg_open),
                dg_crrna_fold=float(dg_cr),
                dg_effective=float(dg_eff),
                dr_pairing_fraction=float(dr_pair_frac),
                tm_c=float(tm_c),
                isoform_coverage=float(cov),
                off_target_hits=ot_hits,
                specificity_score=spec,
                biophysics_score=biophysics,
                composite_score=composite,
                penalties=tuple(penalties),
                position_sensitivity=seed_prof,
            )
        )

    candidates.sort(key=lambda g: g.composite_score, reverse=True)
    return candidates, fold.unpaired_probs


class ResidualKnockdownMLP:
    """Two-layer residual MLP regressor trained with exact NumPy backpropagation.

    Predicts experimental Cas13d knockdown efficiency from standardized
    12-dimensional biophysical guide feature vectors using tanh residual blocks
    and L2 weight decay (AdamW-style parameter updates).
    """

    def __init__(
        self,
        n_features: int = 12,
        hidden_dim: int = 16,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        scale1 = math.sqrt(2.0 / (n_features + hidden_dim))
        self.w1: FloatArray = rng.normal(0.0, scale1, size=(n_features, hidden_dim))
        self.b1: FloatArray = np.zeros(hidden_dim, dtype=np.float64)
        scale2 = math.sqrt(2.0 / (2.0 * hidden_dim))
        self.w2: FloatArray = rng.normal(0.0, scale2, size=(hidden_dim, hidden_dim))
        self.b2: FloatArray = np.zeros(hidden_dim, dtype=np.float64)
        self.w_out: FloatArray = rng.normal(0.0, 0.25, size=(hidden_dim, 1))
        self.b_out: FloatArray = np.zeros(1, dtype=np.float64)
        self.mu: FloatArray = np.zeros(n_features, dtype=np.float64)
        self.sigma: FloatArray = np.ones(n_features, dtype=np.float64)

    def _standardize(self, x: FloatArray) -> FloatArray:
        return (x - self.mu) / self.sigma

    def _forward(self, xs: FloatArray) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        h1 = np.tanh(xs @ self.w1 + self.b1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.tanh(z2) + 0.5 * h1
        logits = h2 @ self.w_out + self.b_out
        preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return h1, z2, h2, preds.ravel()

    def predict(self, x: FloatArray) -> FloatArray:
        """Predict Cas13d knockdown efficiency in ``(0, 1)``."""
        _, _, _, preds = self._forward(self._standardize(x))
        return preds

    def fit(
        self,
        x: FloatArray,
        y: FloatArray,
        epochs: int = 240,
        lr: float = 0.03,
        weight_decay: float = 1e-3,
    ) -> List[float]:
        """Train the residual MLP using full-batch AdamW with analytic gradients."""
        self.mu = x.mean(axis=0)
        self.sigma = np.maximum(x.std(axis=0), 1e-6)
        xs = self._standardize(x)
        yt = np.asarray(y, dtype=np.float64).ravel()
        n = float(len(yt))

        params = [self.w1, self.b1, self.w2, self.b2, self.w_out, self.b_out]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        losses: List[float] = []

        for step in range(1, epochs + 1):
            h1, z2, h2, preds = self._forward(xs)
            diff = preds - yt
            loss = float(0.5 * np.mean(diff * diff))
            losses.append(loss)

            # Analytic chain rule backprop
            d_logits = (diff * preds * (1.0 - preds) / n).reshape(-1, 1)
            g_w_out = h2.T @ d_logits
            g_b_out = d_logits.sum(axis=0)

            d_h2 = d_logits @ self.w_out.T
            d_z2 = d_h2 * (1.0 - np.tanh(z2) ** 2)
            g_w2 = h1.T @ d_z2
            g_b2 = d_z2.sum(axis=0)

            d_h1 = d_z2 @ self.w2.T + 0.5 * d_h2
            d_z1 = d_h1 * (1.0 - h1 ** 2)
            g_w1 = xs.T @ d_z1
            g_b1 = d_z1.sum(axis=0)

            grads = [g_w1, g_b1, g_w2, g_b2, g_w_out, g_b_out]
            for idx, (p, g) in enumerate(zip(params, grads)):
                if p.ndim == 2:
                    g = g + weight_decay * p
                m[idx] = beta1 * m[idx] + (1.0 - beta1) * g
                v[idx] = beta2 * v[idx] + (1.0 - beta2) * (g * g)
                m_hat = m[idx] / (1.0 - beta1 ** step)
                v_hat = v[idx] / (1.0 - beta2 ** step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return losses


def cross_validate_knockdown_mlp(
    features: FloatArray,
    targets: FloatArray,
    n_folds: int = 5,
    epochs: int = 180,
    seed: int = 42,
) -> Tuple[float, float, FloatArray]:
    """Run k-fold cross-validation for :class:`ResidualKnockdownMLP`.

    Returns:
        Tuple ``(cv_rmse, cv_pearson_r, oof_predictions)``.
    """
    n = features.shape[0]
    if n < n_folds:
        raise ValueError(f"Need at least {n_folds} samples for {n_folds}-fold CV, got {n}.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    oof = np.zeros(n, dtype=np.float64)

    for fold_idx in range(n_folds):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[k] for k in range(n_folds) if k != fold_idx])
        model = ResidualKnockdownMLP(n_features=features.shape[1], seed=seed + fold_idx)
        model.fit(features[tr_idx], targets[tr_idx], epochs=epochs)
        oof[val_idx] = model.predict(features[val_idx])

    rmse = float(np.sqrt(np.mean((oof - targets) ** 2)))
    if np.std(oof) < 1e-12 or np.std(targets) < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(oof, targets)[0, 1])
    return rmse, corr, oof
