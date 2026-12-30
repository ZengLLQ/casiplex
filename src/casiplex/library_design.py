"""Multiplex Cas13d guide library optimization: submodular selection, NSGA-II, and array layout.

Provides three complementary combinatorial design algorithms:
  1. Greedy submodular facility-location diversity selection with ``(1 - 1/e)``
     approximation guarantee across efficacy, specificity, and non-overlapping
     transcript coverage.
  2. Pure-NumPy NSGA-II multi-objective evolutionary optimizer (fast non-dominated
     sorting + crowding distance) tracing the Pareto frontier over
     ``(mean_efficacy, mean_specificity, positional_spread, -cross_hybridization)``.
  3. Simulated annealing (2-opt swaps) optimizing multiplexed Cas13d pre-crRNA
     array ordering to minimize inter-spacer cross-hybridization energy.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from casiplex.exceptions import LibraryDesignError
from casiplex.models import (
    ArrayLayoutResult,
    FloatArray,
    GuideCandidate,
    LibraryOptimizationResult,
)
from casiplex.thermodynamics import cross_hybridization_energy


def _build_pair_hyb_matrix(guides: Sequence[GuideCandidate], temperature_c: float = 37.0) -> FloatArray:
    """Compute symmetric matrix of cross-hybridization penalty magnitudes (kcal/mol >= 0)."""
    m = len(guides)
    mat = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            dg = cross_hybridization_energy(
                guides[i].spacer_seq, guides[j].spacer_seq, temperature_c=temperature_c
            )
            pen = max(0.0, -dg)
            mat[i, j] = pen
            mat[j, i] = pen
    return mat


def _build_coverage_similarity(guides: Sequence[GuideCandidate], sigma_nt: float = 40.0) -> FloatArray:
    """Compute spatial distance diversity matrix (0 = same locus, 1 = well-separated)."""
    centers = np.array([0.5 * (g.start + g.end) for g in guides], dtype=np.float64)
    dist = np.abs(centers[:, np.newaxis] - centers[np.newaxis, :])
    return 1.0 - np.exp(-((dist / max(sigma_nt, 1.0)) ** 2))


def greedy_submodular_select(
    guides: Sequence[GuideCandidate],
    k: int,
    alpha_quality: float = 0.65,
    sigma_nt: float = 45.0,
) -> Tuple[List[int], float]:
    """Select ``k`` guides maximizing a monotone submodular quality + spatial coverage objective.

    Objective: ``F(S) = alpha * sum_{i in S} q_i / k + (1 - alpha) * mean_j max_{i in S} sim(i, j)``
    where ``sim(i, j) = exp(-((pos_i - pos_j) / sigma)^2)`` rewards covering the
    entire transcript span without redundant overlapping guides.
    """
    m = len(guides)
    if k <= 0 or k > m:
        raise LibraryDesignError(f"Requested k={k} must satisfy 1 <= k <= {m}.")
    qual = np.array([g.composite_score for g in guides], dtype=np.float64)
    centers = np.array([0.5 * (g.start + g.end) for g in guides], dtype=np.float64)
    sim = np.exp(-(((centers[:, np.newaxis] - centers[np.newaxis, :]) / max(sigma_nt, 1.0)) ** 2))

    selected: List[int] = []
    chosen_mask = np.zeros(m, dtype=np.bool_)
    cur_cov = np.zeros(m, dtype=np.float64)
    best_obj = 0.0

    for _ in range(k):
        best_idx = -1
        best_gain = -1e12
        for cand in range(m):
            if chosen_mask[cand]:
                continue
            new_cov = np.maximum(cur_cov, sim[cand])
            gain = (alpha_quality / k) * float(qual[cand]) + (1.0 - alpha_quality) * float(
                np.mean(new_cov - cur_cov)
            )
            if gain > best_gain:
                best_gain = gain
                best_idx = cand
        selected.append(best_idx)
        chosen_mask[best_idx] = True
        cur_cov = np.maximum(cur_cov, sim[best_idx])
        best_obj += best_gain

    return selected, float(best_obj)


def fast_non_dominated_sort(objectives: FloatArray) -> List[List[int]]:
    """Deb et al. (2002) fast non-dominated sorting for maximization objectives.

    Returns list of Pareto fronts ``[F_0, F_1, ...]`` containing row indices.
    """
    n = objectives.shape[0]
    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_counts = np.zeros(n, dtype=np.int64)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        obj_p = objectives[p]
        for q in range(n):
            if p == q:
                continue
            obj_q = objectives[q]
            if np.all(obj_p >= obj_q) and np.any(obj_p > obj_q):
                dom_sets[p].append(q)
            elif np.all(obj_q >= obj_p) and np.any(obj_q > obj_p):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1
    return fronts


def crowding_distance(objectives: FloatArray, front: List[int]) -> FloatArray:
    """Compute NSGA-II crowding distance for solutions in one Pareto front."""
    l_front = len(front)
    if l_front <= 2:
        return np.full(l_front, math.inf, dtype=np.float64)
    m_obj = objectives.shape[1]
    dist = np.zeros(l_front, dtype=np.float64)
    vals = objectives[front]
    for obj_i in range(m_obj):
        order = np.argsort(vals[:, obj_i])
        dist[order[0]] = math.inf
        dist[order[-1]] = math.inf
        span = float(vals[order[-1], obj_i] - vals[order[0], obj_i])
        if span <= 1e-12:
            continue
        for pos in range(1, l_front - 1):
            dist[order[pos]] += (vals[order[pos + 1], obj_i] - vals[order[pos - 1], obj_i]) / span
    return dist


def nsga2_optimize_library(
    guides: Sequence[GuideCandidate],
    k: int = 4,
    pop_size: int = 36,
    generations: int = 24,
    temperature_c: float = 37.0,
    seed: int = 42,
) -> Tuple[Tuple[int, ...], FloatArray, List[int]]:
    """Run pure-NumPy NSGA-II over fixed-size ``k``-guide subsets.

    Maximizes 4 biophysical objectives simultaneously:
      1. Mean predicted Cas13d on-target biophysics score
      2. Mean transcriptome off-target specificity index
      3. Minimum normalized pairwise genomic spacing (anti-overlap)
      4. Negative mean pairwise cross-hybridization penalty (array safety)
    """
    m = len(guides)
    if k <= 0 or k > m:
        raise LibraryDesignError(f"Subset size k={k} invalid for {m} candidates.")
    rng = np.random.default_rng(seed)
    hyb_mat = _build_pair_hyb_matrix(guides, temperature_c=temperature_c)
    div_mat = _build_coverage_similarity(guides, sigma_nt=50.0)
    eff_arr = np.array([g.biophysics_score for g in guides], dtype=np.float64)
    spec_arr = np.array([g.specificity_score for g in guides], dtype=np.float64)

    def _eval_subset(idx: List[int]) -> FloatArray:
        eff = float(np.mean(eff_arr[idx]))
        spec = float(np.mean(spec_arr[idx]))
        if k > 1:
            sub_div = [div_mat[idx[a], idx[b]] for a in range(k) for b in range(a + 1, k)]
            sub_hyb = [hyb_mat[idx[a], idx[b]] for a in range(k) for b in range(a + 1, k)]
            spread = float(np.mean(sub_div))
            neg_hyb = -float(np.mean(sub_hyb))
        else:
            spread = 1.0
            neg_hyb = 0.0
        return np.asarray([eff, spec, spread, neg_hyb], dtype=np.float64)

    def _mutate(parent: List[int]) -> List[int]:
        child = parent.copy()
        pool = [i for i in range(m) if i not in child]
        if pool:
            replace_pos = int(rng.integers(0, k))
            child[replace_pos] = int(pool[int(rng.integers(0, len(pool)))])
            child.sort()
        return child

    def _crossover(p1: List[int], p2: List[int]) -> List[int]:
        union = sorted(set(p1) | set(p2))
        if len(union) <= k:
            return union[:k]
        chosen = rng.choice(union, size=k, replace=False)
        return sorted(int(x) for x in chosen)

    # Seed population with random subsets
    pop: List[List[int]] = [
        sorted(int(x) for x in rng.choice(m, size=k, replace=False)) for _ in range(pop_size)
    ]

    for _gen in range(generations):
        offspring: List[List[int]] = []
        while len(offspring) < pop_size:
            i1, i2 = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
            if rng.random() < 0.7:
                child = _crossover(pop[i1], pop[i2])
            else:
                child = pop[i1].copy()
            if rng.random() < 0.8:
                child = _mutate(child)
            offspring.append(child)

        combined = pop + offspring
        # Deduplicate while keeping diversity
        seen: set[Tuple[int, ...]] = set()
        unique_comb: List[List[int]] = []
        for s in combined:
            key = tuple(s)
            if key not in seen:
                seen.add(key)
                unique_comb.append(s)
        objs = np.vstack([_eval_subset(s) for s in unique_comb])
        fronts = fast_non_dominated_sort(objs)

        next_pop: List[List[int]] = []
        for front in fronts:
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend(unique_comb[idx] for idx in front)
            else:
                cd = crowding_distance(objs, front)
                order = np.argsort(-cd)
                need = pop_size - len(next_pop)
                next_pop.extend(unique_comb[front[int(pos)]] for pos in order[:need])
                break
        pop = next_pop

    final_objs = np.vstack([_eval_subset(s) for s in pop])
    fronts = fast_non_dominated_sort(final_objs)
    pareto_idx = tuple(fronts[0])
    pareto_objs = final_objs[list(pareto_idx)]
    # Select balanced compromise solution (highest mean normalized objective)
    mins = pareto_objs.min(axis=0)
    spans = np.maximum(pareto_objs.max(axis=0) - mins, 1e-6)
    normed = (pareto_objs - mins) / spans
    best_pos = int(np.argmax(normed.mean(axis=1)))
    best_subset = pop[pareto_idx[best_pos]]
    return pareto_idx, pareto_objs, best_subset


def optimize_crrna_array_layout(
    guides: Sequence[GuideCandidate],
    temperature_c: float = 37.0,
    n_iterations: int = 300,
    seed: int = 42,
) -> ArrayLayoutResult:
    """Order multiplexed pre-crRNA spacers to minimize adjacent cross-hybridization.

    Uses simulated annealing with 2-opt swap proposals over the linear spacer
    permutation, penalizing nearest-neighbor (weight 1.0) and next-nearest
    neighbor (weight 0.35) inter-spacer duplex energies.
    """
    m = len(guides)
    if m <= 2:
        return ArrayLayoutResult(
            ordered_guide_ids=tuple(g.guide_id for g in guides),
            initial_cross_energy=0.0,
            optimized_cross_energy=0.0,
            energy_reduction_pct=0.0,
            iterations=0,
        )

    hyb = _build_pair_hyb_matrix(guides, temperature_c=temperature_c)

    def _cost(order: List[int]) -> float:
        total = 0.0
        for i in range(m - 1):
            total += float(hyb[order[i], order[i + 1]])
        for i in range(m - 2):
            total += 0.35 * float(hyb[order[i], order[i + 2]])
        return total

    rng = np.random.default_rng(seed)
    order = list(range(m))
    rng.shuffle(order)
    init_e = _cost(order)
    cur_e = init_e
    best_order = order.copy()
    best_e = cur_e

    for step in range(n_iterations):
        temp = 2.0 * (0.015 / 2.0) ** (step / max(n_iterations - 1, 1))
        a, b = int(rng.integers(0, m)), int(rng.integers(0, m))
        if a == b:
            continue
        order[a], order[b] = order[b], order[a]
        new_e = _cost(order)
        delta = new_e - cur_e
        if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
            cur_e = new_e
            if cur_e < best_e:
                best_e = cur_e
                best_order = order.copy()
        else:
            order[a], order[b] = order[b], order[a]

    reduction = 100.0 * (init_e - best_e) / max(init_e, 1e-6)
    return ArrayLayoutResult(
        ordered_guide_ids=tuple(guides[i].guide_id for i in best_order),
        initial_cross_energy=float(init_e),
        optimized_cross_energy=float(best_e),
        energy_reduction_pct=float(max(0.0, reduction)),
        iterations=n_iterations,
    )


def optimize_multiplex_library(
    guides: Sequence[GuideCandidate],
    k: int = 4,
    temperature_c: float = 37.0,
    seed: int = 42,
) -> LibraryOptimizationResult:
    """Run greedy submodular, NSGA-II Pareto, and crRNA array annealing optimization."""
    pool = list(guides[: min(len(guides), 24)])
    k_eff = min(k, len(pool))
    sub_idx, sub_obj = greedy_submodular_select(pool, k=k_eff)
    pareto_idx, pareto_objs, best_subset = nsga2_optimize_library(
        pool, k=k_eff, pop_size=32, generations=22, temperature_c=temperature_c, seed=seed
    )
    array_pool = [pool[i] for i in best_subset]
    if len(array_pool) < min(6, len(pool)):
        extras = [g for idx, g in enumerate(pool) if idx not in best_subset]
        array_pool.extend(extras[: min(6, len(pool)) - len(array_pool)])
    layout = optimize_crrna_array_layout(array_pool, temperature_c=temperature_c, seed=seed)
    return LibraryOptimizationResult(
        submodular_guide_ids=tuple(pool[i].guide_id for i in sub_idx),
        submodular_objective=sub_obj,
        pareto_indices=pareto_idx,
        pareto_objectives=pareto_objs,
        pareto_guide_ids=tuple(pool[i].guide_id for i in best_subset),
        array_layout=layout,
    )
