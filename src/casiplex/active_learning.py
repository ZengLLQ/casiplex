"""Bayesian active learning for next-round combinatorial dual-guide CRISPR screens.

Fits an exact Gaussian Process (Matern-5/2 covariance kernel with Cholesky
marginal log-likelihood hyperparameter tuning) over gene-pair embeddings to
prioritize untested synthetic-lethal candidates using:
  - Expected Improvement (EI) over current best negative GI score
  - Upper Confidence Bound (UCB) balancing mean synergy & epistemic variance
  - Kriging Believer local hallucination for diverse batch selection
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

from casiplex.models import ActiveLearningResult, DualGuideScreenData, FloatArray


def matern52_kernel(x1: FloatArray, x2: FloatArray, lengthscale: float, variance: float) -> FloatArray:
    """Compute Matern-5/2 covariance matrix between feature matrices ``x1`` and ``x2``."""
    d2 = np.maximum(
        np.sum((x1[:, np.newaxis, :] - x2[np.newaxis, :, :]) ** 2, axis=2),
        0.0,
    )
    r = np.sqrt(5.0 * d2) / max(lengthscale, 1e-4)
    return variance * (1.0 + r + (r * r) / 3.0) * np.exp(-r)


class MaternGaussianProcess:
    """Exact Gaussian Process regressor with Matern-5/2 kernel and MLL tuning."""

    def __init__(self, lengthscale: float = 1.2, variance: float = 0.08, noise: float = 0.015) -> None:
        self.lengthscale = lengthscale
        self.variance = variance
        self.noise = noise
        self._x_train: FloatArray | None = None
        self._y_mean: float = 0.0
        self._alpha: FloatArray | None = None
        self._chol: Tuple[FloatArray, bool] | None = None

    def fit(self, x_train: FloatArray, y_train: FloatArray, tune: bool = True) -> None:
        """Fit the GP and optionally maximize exact marginal log-likelihood."""
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64).ravel()
        self._x_train = x
        self._y_mean = float(np.mean(y))
        yc = y - self._y_mean

        if tune and x.shape[0] >= 8:
            def _neg_mll(log_hp: FloatArray) -> float:
                ls, var, noi = np.exp(log_hp)
                k_mat = matern52_kernel(x, x, float(ls), float(var)) + (
                    float(noi) + 1e-6
                ) * np.eye(x.shape[0])
                try:
                    c, lower = cho_factor(k_mat, lower=True)
                except np.linalg.LinAlgError:
                    return 1e8
                alpha = cho_solve((c, lower), yc)
                log_det = 2.0 * float(np.sum(np.log(np.diag(c))))
                return 0.5 * (float(yc @ alpha) + log_det + x.shape[0] * math.log(2.0 * math.pi))

            hp0 = np.log([self.lengthscale, self.variance, self.noise])
            bounds = [
                (math.log(0.15), math.log(8.0)),
                (math.log(1e-3), math.log(2.0)),
                (math.log(1e-4), math.log(0.3)),
            ]
            res = minimize(_neg_mll, x0=hp0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 40})
            if res.success or np.all(np.isfinite(res.x)):
                self.lengthscale, self.variance, self.noise = [float(v) for v in np.exp(res.x)]

        k_mat = matern52_kernel(x, x, self.lengthscale, self.variance) + (
            self.noise + 1e-6
        ) * np.eye(x.shape[0])
        self._chol = cho_factor(k_mat, lower=True)
        self._alpha = cho_solve(self._chol, yc)

    def predict(self, x_test: FloatArray) -> Tuple[FloatArray, FloatArray]:
        """Return posterior predictive ``(mean, std)`` vectors at ``x_test``."""
        assert self._x_train is not None and self._alpha is not None and self._chol is not None
        x_s = np.asarray(x_test, dtype=np.float64)
        k_star = matern52_kernel(x_s, self._x_train, self.lengthscale, self.variance)
        mean = self._y_mean + k_star @ self._alpha
        v = cho_solve(self._chol, k_star.T)
        var = np.maximum(self.variance - np.sum(k_star * v.T, axis=1), 1e-8)
        return mean, np.sqrt(var)


def expected_improvement(mean: FloatArray, std: FloatArray, best_y: float, xi: float = 0.01) -> FloatArray:
    """Expected Improvement acquisition score (maximization objective)."""
    sd = np.maximum(std, 1e-8)
    imp = mean - best_y - xi
    z = imp / sd
    return np.maximum(imp * norm.cdf(z) + sd * norm.pdf(z), 0.0)


def upper_confidence_bound(mean: FloatArray, std: FloatArray, beta: float = 1.6) -> FloatArray:
    """GP-UCB acquisition score balancing mean reward and epistemic uncertainty."""
    return mean + beta * std


def build_pair_embeddings(data: DualGuideScreenData) -> FloatArray:
    """Construct symmetric gene-pair embeddings combining pathway encodings and single-gene fitness.

    Uses only prior/single-gene observables (no leaked dual-guide GI outcome!)
    so active-learning evaluations remain strictly leak-free.
    """
    n_genes = len(data.genes)
    n_pw = int(np.max(data.pathway_labels)) + 1
    # One-hot pathway membership + mild latent similarity via single-guide fitness
    node_feat = np.zeros((n_genes, n_pw + 1), dtype=np.float64)
    for g in range(n_genes):
        node_feat[g, int(data.pathway_labels[g])] = 1.0
    # Mean single-gene fitness across pairs touching g
    w_sums = np.zeros(n_genes, dtype=np.float64)
    w_cnts = np.zeros(n_genes, dtype=np.float64)
    for idx in range(len(data.pair_gene_a)):
        a, b = int(data.pair_gene_a[idx]), int(data.pair_gene_b[idx])
        w_sums[a] += float(np.mean(data.w_a[idx]))
        w_cnts[a] += 1.0
        w_sums[b] += float(np.mean(data.w_b[idx]))
        w_cnts[b] += 1.0
    node_feat[:, -1] = w_sums / np.maximum(w_cnts, 1.0)

    # Order-invariant pair representation: [sum(f_a, f_b), |f_a - f_b|]
    rows: List[FloatArray] = []
    for idx in range(len(data.pair_gene_a)):
        fa = node_feat[int(data.pair_gene_a[idx])]
        fb = node_feat[int(data.pair_gene_b[idx])]
        rows.append(np.concatenate([fa + fb, np.abs(fa - fb)]))
    x = np.vstack(rows)
    sd = np.maximum(x.std(axis=0), 1e-6)
    return (x - x.mean(axis=0)) / sd


def _select_batch_kriging_believer(
    x_all: FloatArray,
    observed_idx: List[int],
    y_all: FloatArray,
    batch_size: int,
    strategy: str,
) -> Tuple[List[int], List[float], float, float]:
    """Select a diverse batch of untested pairs via sequential Kriging Believer updates."""
    obs = list(observed_idx)
    y_obs = list(float(y_all[i]) for i in obs)
    untested = [i for i in range(x_all.shape[0]) if i not in set(obs)]
    chosen: List[int] = []
    chosen_scores: List[float] = []
    ls_out, noi_out = 1.0, 0.015

    for step in range(min(batch_size, len(untested))):
        gp = MaternGaussianProcess()
        gp.fit(x_all[obs], np.asarray(y_obs, dtype=np.float64), tune=(step == 0))
        if step == 0:
            ls_out, noi_out = gp.lengthscale, gp.noise
        mu, sd = gp.predict(x_all[untested])
        if strategy == "ei":
            acq = expected_improvement(mu, sd, best_y=max(y_obs), xi=0.01)
        else:
            acq = upper_confidence_bound(mu, sd, beta=1.5)
        pick_local = int(np.argmax(acq))
        pick_global = untested.pop(pick_local)
        chosen.append(pick_global)
        chosen_scores.append(float(acq[pick_local]))
        # Kriging believer hallucination: temporarily append posterior mean prediction
        obs.append(pick_global)
        y_obs.append(float(mu[pick_local]))

    return chosen, chosen_scores, ls_out, noi_out


def run_active_learning_campaign(
    data: DualGuideScreenData,
    init_frac: float = 0.18,
    n_rounds: int = 4,
    batch_size: int = 10,
    sl_cutoff: float = 0.18,
    seed: int = 42,
) -> ActiveLearningResult:
    """Benchmark GP active learning (EI and UCB) against random combinatorial screening.

    Reward target is ``y = -GI_true`` so synthetic lethal pairs (strongly
    negative GI) correspond to large positive maximization targets.
    """
    rng = np.random.default_rng(seed)
    x_all = build_pair_embeddings(data)
    n_pairs = len(data.pair_gene_a)
    y_reward = np.array(
        [-float(data.true_gi_matrix[int(a), int(b)]) for a, b in zip(data.pair_gene_a, data.pair_gene_b)],
        dtype=np.float64,
    )
    is_hit = y_reward >= sl_cutoff

    init_n = max(10, int(round(init_frac * n_pairs)))
    init_idx = sorted(int(i) for i in rng.choice(n_pairs, size=init_n, replace=False))

    obs_ei = list(init_idx)
    obs_ucb = list(init_idx)
    obs_rnd = list(init_idx)

    hits_ei = [int(np.sum(is_hit[obs_ei]))]
    hits_ucb = [int(np.sum(is_hit[obs_ucb]))]
    hits_rnd = [int(np.sum(is_hit[obs_rnd]))]
    last_scores: List[float] = []
    last_batch: List[int] = []
    gp_ls = 1.0
    gp_noise = 0.015

    for _r in range(n_rounds):
        batch_ei, scores_ei, gp_ls, gp_noise = _select_batch_kriging_believer(
            x_all, obs_ei, y_reward, batch_size=batch_size, strategy="ei"
        )
        batch_ucb, _scores_ucb, _, _ = _select_batch_kriging_believer(
            x_all, obs_ucb, y_reward, batch_size=batch_size, strategy="ucb"
        )
        rem_rnd = [i for i in range(n_pairs) if i not in set(obs_rnd)]
        batch_rnd = [int(i) for i in rng.choice(rem_rnd, size=min(batch_size, len(rem_rnd)), replace=False)]

        obs_ei.extend(batch_ei)
        obs_ucb.extend(batch_ucb)
        obs_rnd.extend(batch_rnd)
        hits_ei.append(int(np.sum(is_hit[obs_ei])))
        hits_ucb.append(int(np.sum(is_hit[obs_ucb])))
        hits_rnd.append(int(np.sum(is_hit[obs_rnd])))
        last_batch = batch_ei
        last_scores = scores_ei

    next_pairs = tuple(
        (data.genes[int(data.pair_gene_a[i])], data.genes[int(data.pair_gene_b[i])]) for i in last_batch
    )
    gain_ei = hits_ei[-1] - hits_ei[0]
    gain_rnd = max(hits_rnd[-1] - hits_rnd[0], 1)
    enrichment = float(gain_ei / gain_rnd)

    return ActiveLearningResult(
        rounds=tuple(range(n_rounds + 1)),
        cumulative_hits_ei=tuple(hits_ei),
        cumulative_hits_ucb=tuple(hits_ucb),
        cumulative_hits_random=tuple(hits_rnd),
        next_batch_pairs=next_pairs,
        next_batch_scores=tuple(last_scores),
        gp_lengthscale=gp_ls,
        gp_noise=gp_noise,
        enrichment_ratio=enrichment,
    )
