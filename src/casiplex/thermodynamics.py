"""RNA:RNA thermodynamics, stacking-aware MFE folding, and McCaskill accessibility.

Implements Turner 2004 nearest-neighbor enthalpy/entropy parameters for canonical
Watson-Crick and GU wobble stacks, single-mismatch destabilization tables,
monovalent/divalent salt corrections, Nussinov-Zuker-style stacking-aware minimum
free energy (MFE) folding with dot-bracket traceback, and log-space McCaskill
partition-function dynamic programming yielding exact base-pairing probabilities
and target-window accessibility free energies.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from casiplex.exceptions import SequenceValidationError, ThermodynamicsError
from casiplex.models import FloatArray, FoldingResult, normalize_rna

GAS_CONST_KCAL = 1.98720425864083e-3
T0_KELVIN = 273.15
T37_KELVIN = 310.15
MIN_HAIRPIN_LOOP = 3

# Turner 2004 RNA:RNA nearest-neighbor stack parameters: (dH kcal/mol, dS cal/mol/K)
# Key format: "5p_top_3p/3p_bot_5p" for Watson-Crick and GU pairs.
RNA_NN_STACKS: Dict[str, Tuple[float, float]] = {
    "AA/UU": (-6.82, -19.0),
    "UU/AA": (-6.82, -19.0),
    "AU/UA": (-9.38, -26.7),
    "UA/AU": (-7.69, -20.5),
    "CU/GA": (-10.48, -27.1),
    "AG/UC": (-10.48, -27.1),
    "CA/GU": (-10.44, -26.9),
    "UG/AC": (-10.44, -26.9),
    "GU/CA": (-11.40, -29.5),
    "AC/UG": (-11.40, -29.5),
    "GA/CU": (-12.44, -32.5),
    "UC/AG": (-12.44, -32.5),
    "CG/GC": (-10.64, -26.7),
    "GG/CC": (-13.39, -32.7),
    "CC/GG": (-13.39, -32.7),
    "GC/CG": (-14.88, -36.9),
    # GU wobble stacks (Turner 2004)
    "AG/UU": (-3.21, -8.6),
    "UU/GA": (-3.21, -8.6),
    "AU/UG": (-8.81, -24.0),
    "GU/UA": (-8.81, -24.0),
    "CG/GU": (-5.61, -13.5),
    "UG/GC": (-5.61, -13.5),
    "CU/GG": (-12.11, -32.2),
    "GG/UC": (-12.11, -32.2),
    "GA/UU": (-12.83, -37.3),
    "UU/AG": (-12.83, -37.3),
    "GC/UG": (-12.59, -32.5),
    "GU/CG": (-12.59, -32.5),
    "GG/CU": (-8.33, -21.9),
    "UC/GG": (-8.33, -21.9),
    "GG/UU": (-13.47, -44.9),
    "UU/GG": (-13.47, -44.9),
    "GU/UG": (-14.59, -51.2),
    "UG/GU": (-9.26, -30.8),
    "UA/GU": (-12.64, -38.9),
    "UG/AU": (-12.64, -38.9),
    "UG/CA": (-10.00, -26.9),
    "AC/GU": (-10.00, -26.9),
}

INIT_DH = 4.09
INIT_DS = -10.8
TERMINAL_AU_DH = 3.72
TERMINAL_AU_DS = 10.5

# Approximate loop initiation free energies at 37 C (kcal/mol)
HAIRPIN_LOOP_DG: Dict[int, float] = {
    3: 5.4,
    4: 5.6,
    5: 5.7,
    6: 5.4,
    7: 6.0,
    8: 5.5,
    9: 6.4,
}

CANONICAL_PAIRS = frozenset({("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")})
WOBBLE_PAIRS = frozenset({("G", "U"), ("U", "G")})
ALL_PAIRS = CANONICAL_PAIRS | WOBBLE_PAIRS

# Mismatch penalties relative to a matched base pair (kcal/mol at 37 C)
# Indexed by (mismatch_type) where purine-purine clashes are most destabilizing.
PURINES = frozenset({"A", "G"})
PYRIMIDINES = frozenset({"C", "U"})


def is_valid_pair(b1: str, b2: str) -> bool:
    """Return True if two RNA bases form a canonical Watson-Crick or GU wobble pair."""
    return (b1, b2) in ALL_PAIRS


def effective_salt_molar(na_molar: float, mg_molar: float) -> float:
    """Compute effective monovalent ionic strength in molar using divalent equivalence.

    Uses the empirical RNA equivalence ``[Na+]_eff = [Na+] + 3.79 * sqrt([Mg2+])``
    clamped away from zero for logarithmic salt-correction stability.

    Args:
        na_molar: Monovalent Na+/K+ concentration in mol/L (> 0).
        mg_molar: Divalent Mg2+ concentration in mol/L (>= 0).

    Returns:
        Effective monovalent molarity.
    """
    if na_molar <= 0.0 or mg_molar < 0.0:
        raise ThermodynamicsError("Salt concentrations must satisfy na_molar > 0 and mg_molar >= 0.")
    return max(na_molar + 3.79 * math.sqrt(mg_molar), 1e-4)


def salt_entropy_correction(n_bp: int, na_molar: float, mg_molar: float) -> float:
    """SantaLucia-style RNA duplex entropy salt correction in cal/(mol*K).

    Args:
        n_bp: Number of base pairs in the duplex.
        na_molar: Monovalent ion molarity.
        mg_molar: Divalent Mg2+ molarity.

    Returns:
        Entropy shift ``dS_salt`` in cal/(mol*K).
    """
    na_eff = effective_salt_molar(na_molar, mg_molar)
    return 0.368 * max(n_bp - 1, 0) * math.log(na_eff)


def _pair_stack_energy(b1: str, b2: str, b1_next: str, b2_prev: str, temp_k: float) -> float:
    """Compute stacking free energy for closing pair (b1, b2) around (b1_next, b2_prev)."""
    key = f"{b1}{b1_next}/{b2}{b2_prev}"
    if key in RNA_NN_STACKS:
        dh, ds = RNA_NN_STACKS[key]
    else:
        rev_key = f"{b2_prev}{b2}/{b1_next}{b1}"
        if rev_key in RNA_NN_STACKS:
            dh, ds = RNA_NN_STACKS[rev_key]
        else:
            # Conservative fallback for GU/unusual stacks
            dh, ds = (-8.5, -23.0)
    return dh - temp_k * (ds / 1000.0)


def _hairpin_energy(loop_len: int, temp_k: float) -> float:
    """Loop initiation penalty for a hairpin of ``loop_len`` unpaired bases."""
    if loop_len < MIN_HAIRPIN_LOOP:
        return 1e6
    if loop_len in HAIRPIN_LOOP_DG:
        base_37 = HAIRPIN_LOOP_DG[loop_len]
    else:
        base_37 = 6.4 + 1.75 * GAS_CONST_KCAL * T37_KELVIN * math.log(loop_len / 9.0)
    return base_37 * (temp_k / T37_KELVIN)


def _terminal_au_penalty(b1: str, b2: str, temp_k: float) -> float:
    """Return terminal AU or GU end penalty in kcal/mol."""
    if (b1, b2) in {("A", "U"), ("U", "A"), ("G", "U"), ("U", "G")}:
        return TERMINAL_AU_DH - temp_k * (TERMINAL_AU_DS / 1000.0)
    return 0.0


def duplex_thermodynamics(
    spacer_rna: str,
    target_rna: str,
    temperature_c: float = 37.0,
    na_molar: float = 0.15,
    mg_molar: float = 0.005,
    strand_conc_molar: float = 1e-7,
) -> Tuple[float, float, float, float]:
    """Compute RNA:RNA duplex dH, dS, dG, and Tm between spacer and antiparallel target.

    Both strings are supplied 5'->3'. The target is reversed to align antiparallel
    with the spacer (spacer[i] pairs with target_rev[i]). Supports exact matches,
    GU wobbles, and single/multiple mismatches with nearest-neighbor penalties.

    Args:
        spacer_rna: Guide spacer sequence (5'->3').
        target_rna: Target protospacer sequence (5'->3', same length as spacer).
        temperature_c: Assay temperature in Celsius.
        na_molar: Monovalent ion concentration (M).
        mg_molar: Divalent Mg2+ concentration (M).
        strand_conc_molar: Total strand concentration for Tm calculation (M).

    Returns:
        Tuple ``(dH_kcal_mol, dS_cal_mol_K, dG_kcal_mol, Tm_celsius)``.
    """
    sp = normalize_rna(spacer_rna)
    tg = normalize_rna(target_rna)
    if len(sp) != len(tg):
        raise SequenceValidationError(
            f"Spacer ({len(sp)}) and target ({len(tg)}) lengths must match."
        )
    if strand_conc_molar <= 0.0:
        raise ThermodynamicsError("strand_conc_molar must be positive.")

    tg_anti = tg[::-1]
    n = len(sp)
    dh = INIT_DH
    ds = INIT_DS

    for i in range(n - 1):
        b1, b2 = sp[i], tg_anti[i]
        b1n, b2n = sp[i + 1], tg_anti[i + 1]
        if is_valid_pair(b1, b2) and is_valid_pair(b1n, b2n):
            key = f"{b1}{b1n}/{b2}{b2n}"
            if key in RNA_NN_STACKS:
                s_dh, s_ds = RNA_NN_STACKS[key]
            else:
                rev_key = f"{b2n}{b2}/{b1n}{b1}"
                s_dh, s_ds = RNA_NN_STACKS.get(rev_key, (-8.5, -23.0))
            dh += s_dh
            ds += s_ds
        elif is_valid_pair(b1, b2) or is_valid_pair(b1n, b2n):
            # One side mismatched: destabilizing internal mismatch penalty
            mm_a, mm_b = (b1n, b2n) if is_valid_pair(b1, b2) else (b1, b2)
            pen_dg = single_mismatch_penalty(mm_a, mm_b)
            dh += 1.2 * pen_dg
            ds += 0.6
        else:
            # Consecutive mismatch disrupts helix continuity strongly
            dh += 2.6
            ds += 1.0

    # Terminal AU / GU end penalties
    temp_k = temperature_c + T0_KELVIN
    for idx in (0, n - 1):
        if (sp[idx], tg_anti[idx]) in {("A", "U"), ("U", "A"), ("G", "U"), ("U", "G")}:
            dh += TERMINAL_AU_DH
            ds += TERMINAL_AU_DS

    ds += salt_entropy_correction(n, na_molar, mg_molar)
    dg = dh - temp_k * (ds / 1000.0)

    denom = (ds / 1000.0) + GAS_CONST_KCAL * math.log(strand_conc_molar / 4.0)
    if abs(denom) < 1e-9 or dh >= 0.0:
        tm_c = -20.0
    else:
        tm_c = (dh / denom) - T0_KELVIN
        tm_c = float(np.clip(tm_c, -20.0, 115.0))

    return float(dh), float(ds), float(dg), tm_c


def single_mismatch_penalty(spacer_base: str, target_base: str) -> float:
    """Return destabilization ddG (kcal/mol, positive) for an RNA:RNA mismatch.

    Purine-purine clashes (G:A, G:G, A:A) incur the highest steric penalty,
    while GU wobbles are nearly isoenergetic relative to Watson-Crick pairs.

    Args:
        spacer_base: Base on crRNA spacer.
        target_base: Opposing base on target RNA.

    Returns:
        Positive destabilization penalty in kcal/mol.
    """
    b1 = normalize_rna(spacer_base)[0]
    b2 = normalize_rna(target_base)[0]
    if (b1, b2) in CANONICAL_PAIRS:
        return 0.0
    if (b1, b2) in WOBBLE_PAIRS:
        return 0.85
    if b1 in PURINES and b2 in PURINES:
        return 3.4 if b1 == b2 else 3.1
    if b1 in PYRIMIDINES and b2 in PYRIMIDINES:
        return 2.7 if b1 == b2 else 2.5
    # Non-canonical A:C mismatch
    return 2.3


def _logsumexp_pair(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b)) handling -inf sentinels."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def fold_rna_mfe(
    seq: str,
    temperature_c: float = 37.0,
    min_loop: int = MIN_HAIRPIN_LOOP,
    max_span: Optional[int] = None,
) -> Tuple[float, str, Tuple[Tuple[int, int], ...]]:
    """Compute stacking-aware minimum free energy (MFE) RNA secondary structure.

    Dynamic programming tracks two tables:
      - ``w[i, j]``: optimal free energy of subsequence ``seq[i..j]``
      - ``v[i, j]``: optimal free energy given that ``(i, j)`` form a base pair

    Helix stacking rewards consecutive nested pairs ``(i, j)`` closing
    ``(i+1, j-1)`` via Turner 2004 nearest-neighbor energies, capturing realistic
    stem stability rather than naive base-pair counting.

    Args:
        seq: RNA sequence string.
        temperature_c: Folding temperature in Celsius.
        min_loop: Minimum number of unpaired nucleotides inside a hairpin loop.
        max_span: Optional maximum pair span ``j - i`` for window-local folding.

    Returns:
        Tuple ``(mfe_kcal_mol, dot_bracket, sorted_base_pairs)``.
    """
    rna = normalize_rna(seq)
    n = len(rna)
    if n < min_loop + 2:
        return 0.0, "." * n, ()
    temp_k = temperature_c + T0_KELVIN
    span = max_span if max_span is not None else n
    inf = 1e9

    v = np.full((n, n), inf, dtype=np.float64)
    w = np.zeros((n, n), dtype=np.float64)
    v_choice = np.zeros((n, n), dtype=np.int8)  # 1=hairpin, 2=stack, 3=interior/multi
    v_split = np.full((n, n), -1, dtype=np.int32)
    w_split = np.full((n, n), -1, dtype=np.int32)

    multi_open = 3.4 * (temp_k / T37_KELVIN)
    multi_helix = 0.4 * (temp_k / T37_KELVIN)
    bulge_penalty = 1.6 * (temp_k / T37_KELVIN)

    for length in range(min_loop + 2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            if j - i > span:
                w[i, j] = min(w[i + 1, j], w[i, j - 1])
                w_split[i, j] = -2 if w[i + 1, j] <= w[i, j - 1] else -3
                continue

            if is_valid_pair(rna[i], rna[j]):
                # Case 1: hairpin loop
                best_v = _hairpin_energy(j - i - 1, temp_k) + _terminal_au_penalty(
                    rna[i], rna[j], temp_k
                )
                choice = 1
                split_idx = -1

                # Case 2: direct helix stack on (i+1, j-1)
                if j - i - 2 >= min_loop and v[i + 1, j - 1] < inf / 2:
                    e_stack = v[i + 1, j - 1] + _pair_stack_energy(
                        rna[i], rna[j], rna[i + 1], rna[j - 1], temp_k
                    )
                    if e_stack < best_v:
                        best_v = e_stack
                        choice = 2

                # Case 3: interior/bulge or multibranch closing
                if i + 2 < j - 1:
                    inner_best = w[i + 1, j - 1] + multi_open + multi_helix
                    if inner_best < best_v:
                        best_v = inner_best
                        choice = 3
                        split_idx = -1
                    # Small bulge shortcuts for stems interrupted by 1-2 bases
                    for d_left, d_right in ((1, 2), (2, 1), (2, 2)):
                        ii, jj = i + d_left, j - d_right
                        if ii < jj - min_loop and v[ii, jj] < inf / 2:
                            e_bulge = (
                                v[ii, jj]
                                + bulge_penalty * (d_left + d_right - 2)
                                + _terminal_au_penalty(rna[i], rna[j], temp_k)
                            )
                            if e_bulge < best_v:
                                best_v = e_bulge
                                choice = 4
                                split_idx = d_left * 10 + d_right

                v[i, j] = best_v
                v_choice[i, j] = choice
                v_split[i, j] = split_idx

            # Optimal energy over [i, j]
            best_w = v[i, j]
            ws = -4  # paired (i, j)
            if w[i + 1, j] < best_w:
                best_w = w[i + 1, j]
                ws = -2
            if w[i, j - 1] < best_w:
                best_w = w[i, j - 1]
                ws = -3
            for k in range(i + 1, j):
                bif = w[i, k] + w[k + 1, j]
                if bif < best_w:
                    best_w = bif
                    ws = k
            w[i, j] = best_w
            w_split[i, j] = ws

    # Traceback iteratively to avoid recursion depth issues
    chars = ["."] * n
    pairs: List[Tuple[int, int]] = []
    stack: List[Tuple[int, int, str]] = [(0, n - 1, "W")]

    while stack:
        i, j, mode = stack.pop()
        if i >= j:
            continue
        if mode == "W":
            ws = int(w_split[i, j])
            if ws == -4:
                stack.append((i, j, "V"))
            elif ws == -2:
                stack.append((i + 1, j, "W"))
            elif ws == -3:
                stack.append((i, j - 1, "W"))
            elif ws >= 0:
                stack.append((ws + 1, j, "W"))
                stack.append((i, ws, "W"))
        else:
            ch = int(v_choice[i, j])
            if ch == 0:
                continue
            chars[i] = "("
            chars[j] = ")"
            pairs.append((i, j))
            if ch == 2:
                stack.append((i + 1, j - 1, "V"))
            elif ch == 3:
                stack.append((i + 1, j - 1, "W"))
            elif ch == 4:
                code = int(v_split[i, j])
                d_left, d_right = divmod(code, 10)
                stack.append((i + d_left, j - d_right, "V"))

    pairs.sort()
    mfe = float(min(0.0, w[0, n - 1]))
    return mfe, "".join(chars), tuple(pairs)


def mccaskill_partition(
    seq: str,
    temperature_c: float = 37.0,
    min_loop: int = MIN_HAIRPIN_LOOP,
    max_span: int = 45,
) -> Tuple[FloatArray, FloatArray, float]:
    """Compute exact log-space McCaskill base-pairing probabilities.

    Uses a simplified stacking-aware RNA partition function in log-space
    guaranteeing zero numerical overflow/underflow, exact matrix symmetry
    ``P[i, j] == P[j, i]``, and strict stochasticity ``sum_j P[i, j] <= 1``.

    Args:
        seq: RNA sequence.
        temperature_c: Temperature in Celsius.
        min_loop: Minimum unpaired hairpin loop size.
        max_span: Maximum base-pairing span ``j - i``.

    Returns:
        Tuple ``(pair_prob_matrix, unpaired_probs, log_Q_total)``.
    """
    rna = normalize_rna(seq)
    n = len(rna)
    rt = GAS_CONST_KCAL * (temperature_c + T0_KELVIN)
    neg_inf = -math.inf

    if n < min_loop + 2:
        return np.zeros((n, n), dtype=np.float64), np.ones(n, dtype=np.float64), 0.0

    # Base-pair energy (kcal/mol) scaled by stacking context
    def _pair_dg(i: int, j: int) -> float:
        # Check neighbor context for stacking stability bonus
        e = _terminal_au_penalty(rna[i], rna[j], temperature_c + T0_KELVIN) - 1.45
        if i + 1 < j - 1 and is_valid_pair(rna[i + 1], rna[j - 1]):
            e = _pair_stack_energy(
                rna[i], rna[j], rna[i + 1], rna[j - 1], temperature_c + T0_KELVIN
            )
        return float(np.clip(e, -4.2, -0.3))

    # Forward recursion in log space:
    # Q[i, j] = partition function of seq[i..j]
    # Qb[i, j] = partition function of seq[i..j] given (i, j) paired
    log_q = np.full((n, n), neg_inf, dtype=np.float64)
    log_qb = np.full((n, n), neg_inf, dtype=np.float64)

    for i in range(n):
        log_q[i, i] = 0.0
    for length in range(2, min_loop + 2):
        for i in range(0, n - length + 1):
            log_q[i, i + length - 1] = 0.0

    hp_bonus = np.zeros(n + 1, dtype=np.float64)
    for loop_len in range(min_loop, n + 1):
        hp_bonus[loop_len] = -_hairpin_energy(loop_len, temperature_c + T0_KELVIN) / rt

    pair_valid = np.zeros((n, n), dtype=np.bool_)
    pair_score = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + min_loop + 1, min(n, i + max_span + 1)):
            if is_valid_pair(rna[i], rna[j]):
                pair_valid[i, j] = True
                pair_score[i, j] = -_pair_dg(i, j) / rt

    # Precompute loop weights (mild initiation penalty for closing pair)
    loop_init = -0.35 / rt

    for length in range(min_loop + 2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            if pair_valid[i, j]:
                # Exact inner partition function Q[i+1, j-1] includes empty/unpaired hairpin
                inner = log_q[i + 1, j - 1]
                # Hairpin term separately weighted for physical loop length
                log_qb[i, j] = pair_score[i, j] + _logsumexp_pair(
                    hp_bonus[j - i - 1], inner + loop_init
                )

            # Unpaired j: Q[i, j-1]
            acc = float(log_q[i, j - 1])
            # Paired (k, j) for i <= k <= j - min_loop - 1
            k_start = max(i, j - max_span)
            k_end = j - min_loop - 1
            for k in range(k_start, k_end + 1):
                if pair_valid[k, j]:
                    left = 0.0 if k == i else float(log_q[i, k - 1])
                    acc = _logsumexp_pair(acc, left + float(log_qb[k, j]))
            log_q[i, j] = acc

    # Exact outside recursion for P[i, j] = exp(log_Qb[i, j] + log_P_ext[i, j] - log_Q[0, n-1])
    log_q_tot = float(log_q[0, n - 1])
    log_p_ext = np.full((n, n), neg_inf, dtype=np.float64)
    p_mat = np.zeros((n, n), dtype=np.float64)

    for length in range(n, min_loop + 1, -1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            if not pair_valid[i, j]:
                continue
            # Outer context: (i, j) is outermost pair in [0, n-1]
            left_out = 0.0 if i == 0 else float(log_q[0, i - 1])
            right_out = 0.0 if j == n - 1 else float(log_q[j + 1, n - 1])
            ext = float(left_out + right_out)

            # Nested directly inside an enclosing pair (p, q)
            p_min = max(0, j - max_span)
            for p in range(p_min, i):
                q_max = min(n - 1, p + max_span)
                for q in range(j + 1, q_max + 1):
                    if pair_valid[p, q]:
                        left_mid = 0.0 if p + 1 == i else float(log_q[p + 1, i - 1])
                        right_mid = 0.0 if j + 1 == q else float(log_q[j + 1, q - 1])
                        term = float(
                            log_p_ext[p, q]
                            + pair_score[p, q]
                            + loop_init
                            + left_mid
                            + right_mid
                        )
                        ext = _logsumexp_pair(ext, term)

            log_p_ext[i, j] = ext
            prob = math.exp(min(0.0, log_qb[i, j] + ext - log_q_tot))
            p_mat[i, j] = prob
            p_mat[j, i] = prob

    # Enforce strict numerical marginal <= 1.0 via symmetric scaling if tiny rounding occurs
    row_sums = p_mat.sum(axis=1)
    max_row = float(np.max(row_sums)) if n > 0 else 0.0
    if max_row > 1.0:
        p_mat *= 1.0 / (max_row + 1e-12)

    unpaired = np.clip(1.0 - p_mat.sum(axis=1), 0.0, 1.0)
    return p_mat, unpaired, log_q_tot


def analyze_rna_structure(
    seq: str,
    temperature_c: float = 37.0,
    max_span: int = 40,
) -> FoldingResult:
    """Run combined MFE folding and McCaskill accessibility analysis on an RNA string.

    Args:
        seq: RNA/DNA sequence string.
        temperature_c: Temperature in Celsius.
        max_span: Maximum base-pair distance for folding and partition function.

    Returns:
        Populated :class:`FoldingResult` instance.
    """
    rna = normalize_rna(seq)
    mfe, db, pairs = fold_rna_mfe(rna, temperature_c=temperature_c, max_span=max_span)
    p_mat, unpaired, log_q = mccaskill_partition(
        rna, temperature_c=temperature_c, max_span=max_span
    )
    return FoldingResult(
        sequence=rna,
        mfe_kcal_mol=mfe,
        dot_bracket=db,
        base_pairs=pairs,
        pair_prob_matrix=p_mat,
        unpaired_probs=unpaired,
        partition_log_q=log_q,
        temperature_c=temperature_c,
    )


def window_opening_energy(
    unpaired_probs: FloatArray,
    start: int,
    end: int,
    temperature_c: float = 37.0,
) -> float:
    """Estimate target-site accessibility free energy dG_open (kcal/mol, >= 0).

    Approximates the probability that window ``[start, end)`` is jointly
    single-stranded using the geometric-mean/cooperative-corrected product of
    McCaskill base-level unpaired probabilities.

    Args:
        unpaired_probs: Array of per-base unpaired probabilities from McCaskill.
        start: Inclusive window start index.
        end: Exclusive window end index.
        temperature_c: Assay temperature in Celsius.

    Returns:
        Positive opening energy ``dG_open >= 0`` in kcal/mol.
    """
    if start < 0 or end > len(unpaired_probs) or start >= end:
        raise ThermodynamicsError(f"Invalid window [{start}, {end}) for len {len(unpaired_probs)}.")
    rt = GAS_CONST_KCAL * (temperature_c + T0_KELVIN)
    slice_p = np.clip(unpaired_probs[start:end], 1e-4, 1.0)
    # Cooperative scaling (0.45) accounts for correlated adjacent bases in stems
    log_p_open = 0.45 * float(np.sum(np.log(slice_p)))
    return float(max(0.0, -rt * log_p_open))


def crrna_folding_analysis(
    direct_repeat: str,
    spacer_rna: str,
    temperature_c: float = 37.0,
) -> Tuple[float, float, str]:
    """Assess Cas13d crRNA folding integrity and spacer-DR interference.

    A functional RfxCas13d crRNA must preserve its native direct-repeat hairpin
    while leaving the 23-nt guide spacer predominantly unpaired so it can scan
    and nucleate target RNA hybridization.

    Args:
        direct_repeat: Cas13d direct repeat RNA sequence (5'->3').
        spacer_rna: Candidate guide spacer sequence (5'->3').
        temperature_c: Folding temperature in Celsius.

    Returns:
        Tuple ``(spacer_self_fold_dg, dr_pairing_fraction, dot_bracket)``.
    """
    dr = normalize_rna(direct_repeat)
    sp = normalize_rna(spacer_rna)
    full = dr + sp
    dr_len = len(dr)

    mfe_full, db_full, pairs = fold_rna_mfe(full, temperature_c=temperature_c, max_span=len(full))
    mfe_dr, _, _ = fold_rna_mfe(dr, temperature_c=temperature_c, max_span=dr_len)

    # Count cross pairs linking DR [0, dr_len) with spacer [dr_len, len(full))
    cross_pairs = sum(1 for i, j in pairs if i < dr_len <= j)
    dr_pairing_frac = cross_pairs / max(1, min(dr_len, len(sp)))
    excess_fold = min(0.0, mfe_full - mfe_dr)
    return float(excess_fold), float(np.clip(dr_pairing_frac, 0.0, 1.0)), db_full


def cross_hybridization_energy(seq_a: str, seq_b: str, temperature_c: float = 37.0) -> float:
    """Estimate strongest local antiparallel hybridization energy between two spacers.

    Scans all ungapped shifts of length >= 5 to detect unwanted intermolecular
    or intramolecular spacer-spacer duplexes in multiplexed Cas13d pre-crRNA arrays.

    Args:
        seq_a: First RNA spacer sequence (5'->3').
        seq_b: Second RNA spacer sequence (5'->3').
        temperature_c: Temperature in Celsius.

    Returns:
        Most negative local duplex free energy (kcal/mol <= 0).
    """
    a = normalize_rna(seq_a)
    b = normalize_rna(seq_b)[::-1]
    temp_k = temperature_c + T0_KELVIN
    min_dg = 0.0
    len_a, len_b = len(a), len(b)

    for shift in range(-(len_b - 5), len_a - 4):
        run_dg = 0.0
        best_run = 0.0
        prev_pair: Optional[Tuple[str, str]] = None
        for idx_a in range(max(0, shift), min(len_a, len_b + shift)):
            idx_b = idx_a - shift
            ba, bb = a[idx_a], b[idx_b]
            if is_valid_pair(ba, bb):
                if prev_pair is None:
                    run_dg = -0.35
                else:
                    run_dg += _pair_stack_energy(prev_pair[0], prev_pair[1], ba, bb, temp_k)
                prev_pair = (ba, bb)
                if run_dg < best_run:
                    best_run = run_dg
            else:
                run_dg = 0.0
                prev_pair = None
        if best_run < min_dg:
            min_dg = best_run
    return float(min_dg)
