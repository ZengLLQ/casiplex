"""Core immutable data models and configuration schemas for Casiplex."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

from casiplex.exceptions import (
    LibraryDesignError,
    PerturbSeqError,
    ScreenDataError,
    SequenceValidationError,
    ThermodynamicsError,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

DEFAULT_CASRX_DR = "AACCCCUACCAACUGGUCGGGGUUUGAAAC"
VALID_RNA_BASES = frozenset("ACGU")


def normalize_rna(seq: str) -> str:
    """Normalize a nucleotide string to uppercase RNA alphabet (A, C, G, U).

    Args:
        seq: Input DNA or RNA sequence.

    Returns:
        Uppercase RNA string with thymine converted to uracil.

    Raises:
        SequenceValidationError: If the sequence is empty or contains invalid characters.
    """
    cleaned = seq.strip().upper().replace("T", "U")
    if not cleaned:
        raise SequenceValidationError("Sequence must not be empty.")
    invalid = sorted(set(cleaned) - VALID_RNA_BASES)
    if invalid:
        raise SequenceValidationError(f"Invalid RNA characters detected: {invalid}")
    return cleaned


def reverse_complement_rna(seq: str) -> str:
    """Compute the 5'-to-3' Watson-Crick RNA reverse complement.

    Args:
        seq: Validated or raw RNA/DNA sequence.

    Returns:
        Reverse complement in RNA alphabet (A<->U, C<->G).
    """
    norm = normalize_rna(seq)
    trans = str.maketrans("ACGU", "UGCA")
    return norm.translate(trans)[::-1]


@dataclass(frozen=True)
class Transcript:
    """Single mRNA transcript isoform annotated with exon spans and expression."""

    transcript_id: str
    gene_id: str
    sequence: str
    exon_bounds: Tuple[Tuple[int, int], ...] = ()
    is_principal: bool = True
    tpm: float = 10.0

    def __post_init__(self) -> None:
        norm = normalize_rna(self.sequence)
        object.__setattr__(self, "sequence", norm)
        if not self.transcript_id or not self.gene_id:
            raise SequenceValidationError("transcript_id and gene_id must be non-empty.")
        if self.tpm < 0.0:
            raise SequenceValidationError("tpm must be non-negative.")
        if self.exon_bounds:
            for start, end in self.exon_bounds:
                if start < 0 or end > len(norm) or start >= end:
                    raise SequenceValidationError(
                        f"Invalid exon span ({start}, {end}) for length {len(norm)}."
                    )


@dataclass(frozen=True)
class FoldingResult:
    """Thermodynamic RNA secondary structure and ensemble accessibility summary."""

    sequence: str
    mfe_kcal_mol: float
    dot_bracket: str
    base_pairs: Tuple[Tuple[int, int], ...]
    pair_prob_matrix: FloatArray
    unpaired_probs: FloatArray
    partition_log_q: float
    temperature_c: float

    def __post_init__(self) -> None:
        if len(self.dot_bracket) != len(self.sequence):
            raise ThermodynamicsError("dot_bracket length must match sequence length.")
        if self.unpaired_probs.shape[0] != len(self.sequence):
            raise ThermodynamicsError("unpaired_probs length must match sequence length.")


@dataclass(frozen=True)
class GuideCandidate:
    """Scored RNA-targeting Cas13d guide RNA candidate."""

    guide_id: str
    gene_id: str
    transcript_id: str
    start: int
    end: int
    spacer_seq: str
    target_seq: str
    pfs_base: str
    gc_fraction: float
    dg_duplex: float
    dg_open: float
    dg_crrna_fold: float
    dg_effective: float
    dr_pairing_fraction: float
    tm_c: float
    isoform_coverage: float
    off_target_hits: int
    specificity_score: float
    biophysics_score: float
    composite_score: float
    penalties: Tuple[str, ...] = ()
    position_sensitivity: Tuple[float, ...] = ()


@dataclass(frozen=True)
class CollateralParams:
    """Kinetic parameters for Cas13d cis-activation and HEPN trans-cleavage."""

    k_on_nm_inv_s: float = 0.08
    k_off_s: float = 0.005
    k_act_s: float = 0.15
    k_cis_s: float = 0.04
    k_cat_trans_s: float = 12.0
    km_trans_nm: float = 180.0
    k_decay_s: float = 1.5e-4
    target_nm: float = 0.5
    rnp_nm: float = 20.0
    reporter_nm: float = 500.0
    fluorescence_gain: float = 2.5

    def __post_init__(self) -> None:
        positive = {
            "k_on_nm_inv_s": self.k_on_nm_inv_s,
            "k_act_s": self.k_act_s,
            "k_cat_trans_s": self.k_cat_trans_s,
            "km_trans_nm": self.km_trans_nm,
            "rnp_nm": self.rnp_nm,
            "reporter_nm": self.reporter_nm,
            "fluorescence_gain": self.fluorescence_gain,
        }
        for name, val in positive.items():
            if val <= 0.0 or not np.isfinite(val):
                raise ValueError(f"Parameter {name} must be finite and positive, got {val}.")
        for name in ("k_off_s", "k_cis_s", "k_decay_s", "target_nm"):
            val = getattr(self, name)
            if val < 0.0 or not np.isfinite(val):
                raise ValueError(f"Parameter {name} must be finite and non-negative, got {val}.")


@dataclass(frozen=True)
class CollateralTrajectory:
    """Deterministic time-course output for the 6-state Cas13d collateral model."""

    time_s: FloatArray
    states: FloatArray
    fluorescence: FloatArray
    mass_error_rnp: float
    mass_error_target: float
    mass_error_reporter: float
    solver_name: str


@dataclass(frozen=True)
class PooledScreenData:
    """Count matrix and guide/gene metadata for a pooled CRISPR screen."""

    counts_t0: FloatArray
    counts_t1: FloatArray
    guide_ids: Tuple[str, ...]
    gene_ids: Tuple[str, ...]
    guide_chroms: Tuple[str, ...]
    guide_positions: IntArray
    cell_line_cn: FloatArray
    is_ntc: BoolArray
    is_essential: BoolArray
    is_nonessential: BoolArray
    is_amplified_nonessential: BoolArray

    def __post_init__(self) -> None:
        n_guides = len(self.guide_ids)
        if self.counts_t0.shape != self.counts_t1.shape:
            raise ScreenDataError("counts_t0 and counts_t1 shapes must match.")
        if self.counts_t0.shape[0] != n_guides:
            raise ScreenDataError("Row count of counts matrices must equal len(guide_ids).")
        if len(self.gene_ids) != n_guides or self.guide_positions.shape[0] != n_guides:
            raise ScreenDataError("Gene annotations must align with guide_ids.")
        if self.cell_line_cn.shape != self.counts_t0.shape:
            raise ScreenDataError("cell_line_cn shape must match counts matrices.")


@dataclass(frozen=True)
class ScreenStatsResult:
    """Gene-level and guide-level statistical output from pooled screen analysis."""

    guide_lfc: FloatArray
    guide_mean_lfc: FloatArray
    guide_dispersions: FloatArray
    gini_t0: float
    gini_t1: float
    gene_names: Tuple[str, ...]
    gene_lfc: FloatArray
    gene_rra_scores: FloatArray
    gene_pvalues: FloatArray
    gene_bh_qvalues: FloatArray
    gene_storey_qvalues: FloatArray
    gene_bayes_factor: FloatArray
    pi0_hat: float


@dataclass(frozen=True)
class CNVCorrectionResult:
    """Output of joint spline-ALS copy-number bias deconvolution and TV segmentation."""

    corrected_lfc: FloatArray
    raw_lfc: FloatArray
    gene_fitness: FloatArray
    cn_bias_matrix: FloatArray
    cn_grid: FloatArray
    cn_curves: FloatArray
    gene_names: Tuple[str, ...]
    segmented_lfc: FloatArray
    breakpoints: Tuple[int, ...]
    roc_auc_raw: float
    roc_auc_corrected: float
    durbin_watson_raw: float
    durbin_watson_corrected: float
    variance_explained: float


@dataclass(frozen=True)
class DualGuideScreenData:
    """Paired combinatorial dual-guide CRISPR screen data across replicates."""

    genes: Tuple[str, ...]
    pair_gene_a: IntArray
    pair_gene_b: IntArray
    w_a: FloatArray
    w_b: FloatArray
    w_ab: FloatArray
    w_nt: float
    kd_a: FloatArray
    kd_b: FloatArray
    true_gi_matrix: FloatArray
    pathway_labels: IntArray


@dataclass(frozen=True)
class EpistasisResult:
    """Combinatorial genetic interaction matrix, significance calls, and clusters."""

    genes: Tuple[str, ...]
    bliss_scores: FloatArray
    gi_scores: FloatArray
    hsa_scores: FloatArray
    loewe_scores: FloatArray
    moderated_t: FloatArray
    p_values: FloatArray
    q_values: FloatArray
    synthetic_lethal_mask: BoolArray
    buffering_mask: BoolArray
    gi_matrix: FloatArray
    completed_gi_matrix: FloatArray
    completion_rmse: float
    cluster_labels: IntArray
    fiedler_value: float
    silhouette_score: float
    pathway_enrichments: Tuple[Dict[str, object], ...] = ()


@dataclass(frozen=True)
class PerturbSeqData:
    """Single-cell Perturb-seq RNA expression, guide UMIs, and covariates."""

    expression: FloatArray
    guide_umis: FloatArray
    gene_names: Tuple[str, ...]
    guide_names: Tuple[str, ...]
    guide_to_target: IntArray
    covariates: FloatArray
    true_assignment: IntArray
    true_escaped: BoolArray
    true_adj: FloatArray


@dataclass(frozen=True)
class PerturbSeqResult:
    """Outputs of guide assignment EM, MIMOSCA ridge, Mixscape, and E-test."""

    assigned_guide: IntArray
    assignment_posterior: FloatArray
    assignment_accuracy: float
    mimosca_beta: FloatArray
    mimosca_lambda: float
    mixscape_ko_prob: FloatArray
    mixscape_escaped_mask: BoolArray
    mixscape_auroc: float
    debiased_beta: FloatArray
    energy_stats: FloatArray
    energy_pvalues: FloatArray
    energy_qvalues: FloatArray


@dataclass(frozen=True)
class CausalGRNResult:
    """Causal directed acyclic graph inferred from Perturb-seq interventions."""

    gene_names: Tuple[str, ...]
    w_observational: FloatArray
    w_interventional: FloatArray
    w_partial_corr: FloatArray
    acyclicity_obs: float
    acyclicity_int: float
    metrics_obs: Dict[str, float]
    metrics_int: Dict[str, float]
    metrics_pc: Dict[str, float]
    ode_time: FloatArray
    ode_knockdown_trajectories: FloatArray


@dataclass(frozen=True)
class ArrayLayoutResult:
    """Optimized multiplexed Cas13d pre-crRNA array ordering."""

    ordered_guide_ids: Tuple[str, ...]
    initial_cross_energy: float
    optimized_cross_energy: float
    energy_reduction_pct: float
    iterations: int


@dataclass(frozen=True)
class LibraryOptimizationResult:
    """Combined submodular, NSGA-II Pareto, and crRNA array optimization output."""

    submodular_guide_ids: Tuple[str, ...]
    submodular_objective: float
    pareto_indices: Tuple[int, ...]
    pareto_objectives: FloatArray
    pareto_guide_ids: Tuple[str, ...]
    array_layout: ArrayLayoutResult

    def __post_init__(self) -> None:
        if len(self.submodular_guide_ids) == 0:
            raise LibraryDesignError("submodular_guide_ids must not be empty.")


@dataclass(frozen=True)
class ActiveLearningResult:
    """Closed-loop Bayesian active-learning combinatorial screen benchmark."""

    rounds: Tuple[int, ...]
    cumulative_hits_ei: Tuple[int, ...]
    cumulative_hits_ucb: Tuple[int, ...]
    cumulative_hits_random: Tuple[int, ...]
    next_batch_pairs: Tuple[Tuple[str, str], ...]
    next_batch_scores: Tuple[float, ...]
    gp_lengthscale: float
    gp_noise: float
    enrichment_ratio: float


@dataclass(frozen=True)
class SensitivityReport:
    """Global Jansen-Sobol and Morris elementary-effects sensitivity summary."""

    param_names: Tuple[str, ...]
    sobol_s1: FloatArray
    sobol_st: FloatArray
    sobol_s1_ci: FloatArray
    sobol_st_ci: FloatArray
    morris_mu_star: FloatArray
    morris_sigma: FloatArray
    output_mean: float
    output_std: float
    n_base_samples: int


@dataclass(frozen=True)
class BenchmarkCheck:
    """Single quantitative verification check result."""

    check_id: str
    name: str
    metric_name: str
    measured: float
    threshold: str
    passed: bool
    details: str = ""


@dataclass
class CasiplexConfig:
    """Top-level configuration controlling reproducibility and solver budgets."""

    seed: int = 42
    temperature_c: float = 37.0
    na_molar: float = 0.15
    mg_molar: float = 0.005
    spacer_length: int = 23
    direct_repeat: str = DEFAULT_CASRX_DR
    top_k_guides: int = 5
    sobol_samples: int = 128
    extra: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.spacer_length < 18 or self.spacer_length > 30:
            raise SequenceValidationError("Cas13d spacer_length must be in [18, 30].")
        if not (0.0 <= self.temperature_c <= 95.0):
            raise ThermodynamicsError("temperature_c must be in [0, 95] C.")
        if self.na_molar <= 0.0 or self.mg_molar < 0.0:
            raise ThermodynamicsError("Ionic concentrations must satisfy Na+ > 0, Mg2+ >= 0.")
        if self.sobol_samples < 16:
            raise ValueError("sobol_samples must be >= 16.")
        self.direct_repeat = normalize_rna(self.direct_repeat)
        if not isinstance(self.seed, int):
            raise PerturbSeqError("seed must be an integer.")
