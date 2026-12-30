# Casiplex

[![CI](https://github.com/ZengLLQ/casiplex/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/casiplex/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Domain](https://img.shields.io/badge/domain-CRISPR--Cas13d%20%26%20Perturb--seq-teal)

**Casiplex** is a computational biophysics and functional genomics platform for RNA-targeting **CRISPR-Cas13d (CasRx)** guide-RNA scoring, HEPN collateral *trans*-cleavage enzyme kinetics, pooled combinatorial dual-guide **synthetic lethality & epistasis** screens, copy-number bias deconvolution, **single-cell Perturb-seq** escape deconvolution, **interventional causal GRN DAG discovery**, and Bayesian active-learning library design.

Implemented strictly with Python stdlib, `numpy`, and `scipy`, Casiplex executes deterministically across Linux, macOS, and Windows (Python 3.11 and 3.12) with pure **7-bit ASCII** terminal visualizers, structured JSON/TSV/FASTA I/O, and zero heavy native extensions.

---

## Table of Contents

1. [Architecture & Module Map](#architecture--module-map)
2. [Mathematical & Biophysical Formulations](#mathematical--biophysical-formulations)
3. [Subsystem-by-Subsystem Reference](#subsystem-by-subsystem-reference)
4. [Installation & Quick Start](#installation--quick-start)
5. [CLI Command Reference](#cli-command-reference)
6. [Python SDK Walkthroughs](#python-sdk-walkthroughs)
7. [Quantitative Verification Benchmarks](#quantitative-verification-benchmarks)
8. [Sample 7-bit ASCII Output](#sample-7-bit-ascii-output)
9. [Architectural Trade-offs, Assumptions & Limitations](#architectural-trade-offs-assumptions--limitations)

---

## Architecture & Module Map

```mermaid
flowchart LR
    subgraph S1["Subsystem 1: Cas13d Biophysics"]
        TH["thermodynamics.py\nTurner 2004 / MFE / McCaskill"]
        GS["guide_scorer.py\nOff-target / Seed / ResMLP"]
    end

    subgraph S2["Subsystem 2: Collateral Kinetics"]
        CK["collateral_kinetics.py\n8-state Radau / RK45 / Gillespie / TRF"]
    end

    subgraph S3["Subsystem 3: Pooled Screens & CNV"]
        SS["screen_stats.py\nDESeq2 / Cox-Reid NB / RRA / BAGEL"]
        CN["cnv_correction.py\nSpline-ALS + PAVA / TV-1D ADMM"]
    end

    subgraph S4["Subsystem 4: Dual-Guide Epistasis"]
        EP["epistasis.py\nBliss / GI / HSA / Loewe / limma\nSoft-Impute / Spectral"]
    end

    subgraph S5["Subsystem 5: Perturb-seq & Causal GRN"]
        PS["perturbseq.py\nGuide EM / MIMOSCA / Mixscape / E-test"]
        CG["causal_grn.py\nNOTEARS / Interventional / Hill ODE"]
    end

    subgraph S6["Subsystem 6: Design, AL & UQ"]
        LD["library_design.py\nSubmodular / NSGA-II / 2-opt SA"]
        AL["active_learning.py\nMatern-5/2 GP / EI / UCB"]
        UQ["sensitivity.py\nJansen-Sobol / Morris"]
    end

    subgraph S7["Subsystem 7: Runtime & CLI"]
        IO["io_formats.py"]
        VZ["ascii_viz.py"]
        BM["benchmarks.py"]
        PL["pipeline.py"]
        CL["cli.py"]
    end

    TH --> GS
    TH --> LD
    GS --> LD
    GS --> PL
    CK --> UQ
    CK --> BM
    SS --> CN
    SS --> EP
    CN --> PL
    EP --> AL
    PS --> CG
    LD --> PL
    AL --> PL
    UQ --> PL
    IO --> PL
    VZ --> CL
    BM --> PL
    PL --> CL
```

### End-to-End Execution Pipeline

```mermaid
sequenceDiagram
    participant U as User / CLI
    participant T as Thermodynamics & Scorer
    participant K as Collateral Kinetics
    participant S as Screen / CNV / Epistasis
    participant P as Perturb-seq & Causal GRN
    participant O as NSGA-II / GP-AL / Sobol

    U->>T: Score multi-isoform target mRNA + paralog index
    T-->>U: Ranked 23-nt spacers, dG_open, mismatch matrix, ResMLP CV
    U->>K: Simulate 8-state HEPN cis/trans cleavage & droplets
    K-->>U: Radau/RK45 trace, Gillespie LoD95, TRF + Raue 95% CI
    U->>S: Analyze pooled & dual-guide counts across cell lines
    S-->>U: RRA/BAGEL, CNV ROC-AUC lift, SL pairs, GI clusters
    U->>P: Deconvolve single-cell UMIs & escape subpopulations
    P-->>U: Debiased effects, NOTEARS DAG h(W)=0, Hill ODE trajectories
    U->>O: Optimize crRNA arrays, select next-round batch, run UQ
    O-->>U: Pareto frontier, 2-opt array order, EI enrichment, S1/ST bars
```

---

## Mathematical & Biophysical Formulations

### 1. RNA:RNA Nearest-Neighbor Thermodynamics & McCaskill Accessibility

Duplex enthalpy and entropy follow Turner 2004 nearest-neighbor stacks with monovalent/divalent salt equivalence:

$$[\mathrm{Na}^+]_{\mathrm{eff}} = [\mathrm{Na}^+] + 3.79\sqrt{[\mathrm{Mg}^{2+}]}, \qquad \Delta S_{\mathrm{salt}} = 0.368(N_{\mathrm{bp}} - 1)\ln[\mathrm{Na}^+]_{\mathrm{eff}}$$

$$\Delta G^\circ(T) = \Delta H^\circ - T\frac{\Delta S^\circ + \Delta S_{\mathrm{salt}}}{1000}, \qquad T_m = \frac{\Delta H^\circ}{\Delta S_{\mathrm{tot}} + R\ln(C_T/4)} - 273.15$$

Log-space McCaskill inside-outside dynamic programming computes the exact pairing partition function $Q_{i,j}$ and marginal base-pair probability matrix $P_{i,j}$ obeying $P = P^\top$ and $\sum_j P_{i,j} \le 1$:

$$P_{\mathrm{unpaired}}(k) = 1 - \sum_{j} P_{k,j}, \qquad \Delta G_{\mathrm{open}}([a, b)) = -0.45\,RT \sum_{k=a}^{b-1}\ln P_{\mathrm{unpaired}}(k)$$

Off-target specificity aggregates Boltzmann occupancy across spaced-seed k-mer hits verified by banded Levenshtein distance:

$$S_{\mathrm{OT}} = \frac{1}{1 + \sum_{h} w_{\mathrm{expr}}(h)\exp\!\left(-\Delta\Delta G_h / RT_{\mathrm{eff}}\right)}$$

### 2. Cas13d HEPN Collateral *trans*-Cleavage Enzyme Kinetics

The 8-state mass-conserving nonlinear ODE tracks free RNP ($E$), target RNA ($T$), inactive encounter complex ($ET$), HEPN-activated ribonuclease ($E^*$), inactivated enzyme ($D$), *cis*-cleaved target ($T_{\mathrm{cut}}$), intact quenched reporter ($R$), and cleaved fluorescent reporter ($F$):

$$\begin{aligned}
\frac{dE}{dt} &= -k_{\mathrm{on}}ET + k_{\mathrm{off}}ET_c + k_{\mathrm{cis}}E^* - k_d E \\
\frac{dT}{dt} &= -k_{\mathrm{on}}ET + k_{\mathrm{off}}ET_c + k_d(ET_c + E^*) \\
\frac{dET_c}{dt} &= k_{\mathrm{on}}ET - (k_{\mathrm{off}} + k_{\mathrm{act}} + k_d)ET_c \\
\frac{dE^*}{dt} &= k_{\mathrm{act}}ET_c - (k_{\mathrm{cis}} + k_d)E^* \\
\frac{dF}{dt} &= -\frac{dR}{dt} = \frac{k_{\mathrm{cat,trans}}\,E^*\,R}{K_{M,\mathrm{trans}} + R}
\end{aligned}$$

Exact conservation laws hold identically at all times:

$$E + ET_c + E^* + D = E_0, \qquad T + ET_c + E^* + T_{\mathrm{cut}} = T_0, \qquad R + F = R_0$$

Droplet digital sensitivity converts concentrations (nM) in droplet volume $V_{\mathrm{pL}}$ to discrete molecule counts via $N = c_{\mathrm{nM}} \cdot V_{\mathrm{pL}} \cdot 0.602214$ and simulates stochastic burst trajectories via exact Gillespie SSA, fitting a probit curve $P(\mathrm{pos} \mid C) = \Phi(\hat{\alpha} + \hat{\beta}\log_{10} C)$ for the 95% Limit of Detection ($\mathrm{LoD}_{95}$). Inverse calibration minimizes log-space residuals using Trust-Region Reflective (`trf`) least squares with Gauss-Newton Fisher Information $\mathcal{I} = J^\top J / \hat{\sigma}^2$ and Raue profile likelihood $\Delta\chi^2(\theta_k) \le 3.8415$.

### 3. Pooled CRISPR Screen Inference & Copy-Number Bias Deconvolution

Size factors follow DESeq2 median of ratios. Per-guide Negative Binomial dispersion $\alpha_g$ is estimated by maximizing the Cox-Reid adjusted profile likelihood:

$$\ell_{\mathrm{CR}}(\alpha) = \sum_{s=1}^{S}\log \mathrm{NB}(y_{gs}; \hat{\mu}_g, \alpha^{-1}) - \frac{1}{2}\log\!\left(\frac{S\hat{\mu}_g}{1 + \alpha\hat{\mu}_g}\right)$$

Shrunk toward a smooth mean-dispersion trend prior $\alpha_0(\mu_g)$ in log-space, gene depletion uses exact Beta-order-statistic $\alpha$-RRA ($\rho_g = \min_{i} F_{\mathrm{Beta}}(u_{(i)}; i, k-i+1)$), Storey $\pi_0$-adaptive $q$-values, and cross-validated Gaussian-KDE BAGEL Bayes factors.

Copy-number artifacts in aneuploid cancer lines are separated from true essentiality via joint spline-ALS with PAVA monotonically non-increasing projection anchored at diploid $\mathrm{CN}=2$:

$$\min_{g, \theta}\; \sum_{i,j}\left(\mathrm{LFC}_{ij} - g_{\mathrm{gene}(i)} - B(\mathrm{CN}_{ij})\theta_j\right)^2 + \lambda_s \sum_j \|D_2\theta_j\|_2^2 + \lambda_g \|g\|_2^2, \quad \theta_{j,1} \ge \dots \ge \theta_{j,K}$$

Chromosomal amplicons are segmented by 1D Total Variation (fused lasso) ADMM:

$$\min_{x}\; \frac{1}{2}\|x - y\|_2^2 + \lambda_{\mathrm{TV}}\|Dx\|_1$$

### 4. Combinatorial Dual-Guide Epistasis & Sparse Matrix Completion

All four interaction metrics are computed per gene pair $(A, B)$:
- **Bliss**: $I_{\mathrm{Bliss}} = W_{AB} - W_A W_B / W_{\mathrm{NT}}$
- **Multiplicative GI residual**: $\varepsilon_{AB} = W_{AB} - \hat{f}(W_A, W_B)$
- **HSA**: $I_{\mathrm{HSA}} = W_{AB} - \min(W_A, W_B)$
- **Loewe dose-equivalence**: $\mathrm{CI} = \tfrac{1}{2}\!\left(d_A \tfrac{E_A}{E_{AB}} + d_B \tfrac{E_B}{E_{AB}}\right)$

Pair significance uses Smyth (2004) limma moderated $t$-statistics via exact trigamma inversion for prior degrees of freedom $d_0$ and variance $s_0^2$. Missing entries in sparse symmetric GI matrices are imputed via Soft-Impute nuclear-norm minimization, and co-functional complexes are recovered via normalized graph Laplacian spectral clustering ($L_{\mathrm{sym}} = I - D^{-1/2}AD^{-1/2}$).

### 5. Single-Cell Perturb-seq & Interventional Causal GRN Discovery

Guide capture assignment uses Poisson-mixture EM separating foreground rates $\lambda_{\mathrm{fg},k}$ from ambient counts $\lambda_{\mathrm{bg},j}$. MIMOSCA estimates covariate-adjusted perturbation effects via Frisch-Waugh-Lovell residualization and SVD Generalized Cross-Validation (GCV). Mixscape subtracts local $k$-NN non-targeting control centroids and fits a 2-component Gaussian mixture EM to recover knock-down probability $p_{\mathrm{KO}}$.

Directed acyclic causal GRN inference solves NOTEARS with interventional target masking $M_{sj} = 0$ when gene $j$ is directly knocked down in cell $s$:

$$\min_{W}\; \frac{1}{2}\sum_{s,j}\frac{M_{sj}}{n_j}\left(X_{sj} - (XW)_{sj}\right)^2 + \lambda_1 \|W\|_1 \quad \text{s.t.} \quad h(W) = \operatorname{tr}\!\left(e^{W \circ W}\right) - d = 0$$

with exact analytical gradient $\nabla h(W) = 2\left(e^{W \circ W}\right)^\top \circ W$ integrated into an augmented Lagrangian L-BFGS-B solver, followed by nonlinear Hill-function ODE knockdown propagation.

### 6. Multi-Objective Library Optimization, GP Active Learning & Sobol UQ

- **Submodular facility-location selection**: monotone greedy optimization with $(1 - 1/e)$ approximation guarantee over composite quality and spatial coverage.
- **NSGA-II**: pure-NumPy evolutionary Pareto optimization across `(efficacy, specificity, spatial_spread, -cross_hybridization)`.
- **Pre-crRNA array layout**: simulated annealing (2-opt swaps) minimizing adjacent spacer cross-hybridization energy.
- **Matern-5/2 Gaussian Process**: exact Cholesky marginal log-likelihood tuning with Expected Improvement (EI), UCB, and Kriging Believer batch diversification.
- **Saltelli-Jansen Sobol indices**: $S_i = \mathrm{mean}(y_B(y_{AB}^{(i)} - y_A))/\mathrm{Var}(Y)$ and $S_{Ti} = \tfrac{1}{2}\mathrm{mean}((y_A - y_{AB}^{(i)})^2)/\mathrm{Var}(Y)$, paired with Morris $(\mu^*, \sigma)$ trajectories.

---

## Subsystem-by-Subsystem Reference

| Subsystem | Module | Key Classes & Functions |
| --- | --- | --- |
| Core Models | `models.py`, `exceptions.py` | `Transcript`, `GuideCandidate`, `CollateralParams`, `PooledScreenData`, `DualGuideScreenData`, `PerturbSeqData`, `CasiplexConfig`, domain exceptions |
| Cas13d Biophysics | `thermodynamics.py` | `duplex_thermodynamics`, `fold_rna_mfe`, `mccaskill_partition`, `window_opening_energy`, `crrna_folding_analysis`, `cross_hybridization_energy` |
| Guide Scoring & ML | `guide_scorer.py` | `TranscriptomeOffTargetIndex`, `mismatch_knockdown_matrix`, `score_transcript_guides`, `ResidualKnockdownMLP`, `cross_validate_knockdown_mlp` |
| Collateral Kinetics | `collateral_kinetics.py` | `solve_collateral_radau`, `solve_collateral_rk45`, `gillespie_collateral_ssa`, `simulate_droplet_lod`, `calibrate_collateral_params` |
| Pooled Screens | `screen_stats.py` | `compute_gini`, `median_of_ratios_normalize`, `estimate_eb_nb_dispersion`, `robust_rank_aggregation_rho`, `storey_qvalues`, `analyze_pooled_screen` |
| CNV Deconvolution | `cnv_correction.py` | `pava_isotonic_decreasing`, `tv_1d_denoise_admm`, `deconvolve_cnv_bias`, `roc_auc_score_binary`, `durbin_watson_stat` |
| Epistasis & GI Maps | `epistasis.py` | `compute_interaction_metrics`, `limma_moderated_ttest`, `soft_impute_completion`, `spectral_gi_clustering`, `pathway_enrichment_hypergeom` |
| Single-Cell Perturb-seq | `perturbseq.py` | `assign_guides_em`, `mimosca_ridge_gcv`, `mixscape_escape_deconvolution`, `energy_distance_test`, `analyze_perturbseq` |
| Causal GRN | `causal_grn.py` | `acyclicity_constraint`, `notears_dag_fit`, `partial_correlation_network`, `evaluate_graph_metrics`, `simulate_hill_grn_ode`, `infer_causal_grn` |
| Library Optimization | `library_design.py` | `greedy_submodular_select`, `fast_non_dominated_sort`, `crowding_distance`, `nsga2_optimize_library`, `optimize_crrna_array_layout` |
| Active Learning | `active_learning.py` | `MaternGaussianProcess`, `expected_improvement`, `upper_confidence_bound`, `build_pair_embeddings`, `run_active_learning_campaign` |
| Uncertainty & UQ | `sensitivity.py` | `jansen_sobol_indices`, `morris_screening`, `analyze_cas13d_sensitivity` |
| I/O, Viz & Runtime | `io_formats.py`, `ascii_viz.py`, `benchmarks.py`, `pipeline.py`, `cli.py` | FASTA/TSV/JSON I/O, 9 strict 7-bit ASCII renderers, 10 verification benchmarks, end-to-end orchestration, 9-subcommand CLI |

---

## Installation & Quick Start

```bash
git clone https://github.com/ZengLLQ/casiplex.git
cd casiplex
pip install -e ".[dev]"
```

Run the integrated demo or all 10 quantitative benchmarks:

```bash
casiplex demo --seed 42
casiplex benchmark --seed 42
```

Run the test suite, linting, type checking, and standalone examples:

```bash
pytest -v
flake8 src tests examples
mypy src
python examples/01_cas13d_guide_design_and_collateral.py
python examples/02_dual_guide_screen_cnv_epistasis.py
python examples/03_perturbseq_mixscape_causal_grn.py
python examples/04_multiplex_nsga2_active_learning_uq.py
```

---

## CLI Command Reference

| Subcommand | Purpose | Key Flags |
| --- | --- | --- |
| `design` | Cas13d guide thermodynamic scoring, isoform coverage, off-targets, mismatch heatmap | `--fasta`, `--spacer-len`, `--temp`, `--step`, `--top-k`, `--output` |
| `collateral` | 8-state HEPN ODE, RK45 cross-check, Gillespie SSA, droplet LoD95, TRF calibration | `--target-nm`, `--rnp-nm`, `--reporter-nm`, `--duration`, `--output` |
| `screen` | Pooled screen normalization, Cox-Reid NB-EB, RRA, BAGEL BF, CNV spline-ALS & TV-1D | `--genes`, `--seed`, `--output` |
| `epistasis` | Dual-guide Bliss/GI/HSA/Loewe, limma EB, Soft-Impute, spectral GI clustering | `--genes`, `--seed`, `--output` |
| `perturbseq` | Guide EM assignment, MIMOSCA GCV, Mixscape escape EM, NOTEARS causal DAG | `--genes`, `--seed`, `--output` |
| `optimize` | Submodular + NSGA-II Pareto frontier, crRNA 2-opt array layout, GP active learning | `--k`, `--seed`, `--output` |
| `sensitivity` | Saltelli-Jansen Sobol S1/ST indices and Morris screening on collateral kinetics | `--samples`, `--seed`, `--output` |
| `benchmark` | Runs all 10 quantitative verification checks and prints ASCII pass/fail table | `--seed`, `--output` |
| `demo` | Full integrated showcase across all subsystems with JSON telemetry export | `--seed`, `--output` |

---

## Python SDK Walkthroughs

```python
from casiplex import (
    CollateralParams,
    analyze_dual_guide_epistasis,
    deconvolve_cnv_bias,
    generate_synthetic_transcriptome,
    infer_causal_grn,
    analyze_perturbseq,
    analyze_pooled_screen,
    score_transcript_guides,
    simulate_dual_guide_screen,
    simulate_perturbseq,
    simulate_pooled_screen,
    solve_collateral_radau,
)

# 1. Design Cas13d RNA-targeting guides
target, transcriptome = generate_synthetic_transcriptome(seed=42)
guides, unpaired_probs = score_transcript_guides(target, transcriptome)
top = guides[0]
print(top.guide_id, top.dg_duplex, top.dg_open, top.specificity_score)

# 2. Simulate HEPN collateral trans-cleavage
import numpy as np
traj = solve_collateral_radau(CollateralParams(target_nm=0.4), np.linspace(0, 240, 49))
assert traj.mass_error_rnp < 1e-8

# 3. Pooled screen CNV bias removal & dual-guide epistasis
scr = simulate_pooled_screen(seed=42)
st = analyze_pooled_screen(scr)
cnv = deconvolve_cnv_bias(scr, st.guide_lfc)
dg = simulate_dual_guide_screen(seed=42)
epi = analyze_dual_guide_epistasis(dg)

# 4. Single-cell Perturb-seq & interventional NOTEARS causal DAG
ps_data = simulate_perturbseq(seed=42)
ps = analyze_perturbseq(ps_data)
grn = infer_causal_grn(ps_data, ps.assigned_guide, escaped_mask=ps.mixscape_escaped_mask)
print(grn.metrics_int, grn.acyclicity_int)
```

---

## Quantitative Verification Benchmarks

`casiplex benchmark` validates 10 mathematical, conservation-law, and statistical recovery theorems:

| ID | Benchmark | Criterion |
| --- | --- | --- |
| `B01` | McCaskill symmetry & stochasticity | `max |P - P^T| < 1e-10` and row sums `<= 1` |
| `B02` | Cas13d ODE mass conservation & RK45 agreement | `rel_l2_diff < 1e-3` and mass drift `< 1e-6` |
| `B03` | Gillespie SSA vs deterministic ODE mean | `mean_rel_err < 0.15` |
| `B04` | TRF fluorescence inverse calibration | `rel_rmse < 0.05` |
| `B05` | CNV spline-ALS ROC-AUC improvement | `ROC-AUC >= 0.90` and gain `>= +0.05` |
| `B06` | Soft-Impute GI completion RMSE | `< 0.85 * zero_baseline_rmse` |
| `B07` | Mixscape escape detection AUROC & EM acc | `AUROC >= 0.80` and guide EM acc `>= 0.95` |
| `B08` | NOTEARS causal DAG acyclicity & F1 | `h(W) < 1e-5` and `F1 >= 0.55` |
| `B09` | GP-EI active learning hit enrichment | `enrichment >= 1.15x` vs random sampling |
| `B10` | Ishigami Sobol total-order sum theorem | `sum(ST) >= 0.95` and `ST_2 > 0.30` |

---

## Sample 7-bit ASCII Output

```text
RNA Target Accessibility Profile (len=210 nt, P_unpaired in [0, 1])
1.00 |   #     #        #               ##
0.71 |  ##    ###  ##  ###     ###   #####  #
0.43 |##### ############## ###### #############
0.14 |#########################################
     +-----------------------------------------
      0                                      210 nt
  g1: |.......=========.......................|  36-59  score=0.842
```

All terminal visualizers pass strict `ord(ch) < 128` verification so Windows `cp1252`, SSH terminals, and headless CI pipelines never encounter encoding failures.

---

## Architectural Trade-offs, Assumptions & Limitations

1. **Secondary-Structure Loop Model**: The stacking-aware MFE and McCaskill routines omit pseudoknots and use a compact multibranch approximation for rapid transcriptome-scale scanning without external C binaries (`ViennaRNA`).
2. **Cas13d Empirical Seed Profile**: Positional mismatch weights reflect consensus RfxCas13d (CasRx) observations; species-specific orthologs (e.g., LwaCas13a, PspCas13b, Cas13bt) require recalibrating `CAS13D_SEED_PROFILE_23` or fitting `ResidualKnockdownMLP` on ortholog assay data.
3. **Collateral Assay Well-Mixedness**: The 8-state ODE assumes spatially homogeneous reaction volumes; macroscopic diffusion gradients inside large chamber diagnostics are not resolved.
4. **NOTEARS Acyclicity Scope**: Directed acyclic optimization assumes no instantaneous transcriptional feedback loops within a single snapshot; cyclic feedback dynamics are approximated via the post-hoc Hill ODE propagator.
5. **Research Decision-Support Only**: All guide designs, synthetic-lethality calls, and diagnostic LoD estimates are computational simulations intended for *in silico* research and benchmarking — not clinical diagnostic or wet-lab safety authorization without experimental validation.

---

## License

Released under the [MIT License](LICENSE).
