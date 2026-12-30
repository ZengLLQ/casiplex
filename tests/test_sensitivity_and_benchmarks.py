"""Unit tests for Jansen-Sobol sensitivity, Morris screening, and all 10 benchmarks."""

from __future__ import annotations

import numpy as np

from casiplex.benchmarks import run_all_benchmarks
from casiplex.sensitivity import analyze_cas13d_sensitivity, jansen_sobol_indices, morris_screening


def test_ishigami_sobol_analytical_properties() -> None:
    def _ishigami(x: np.ndarray) -> float:
        return float(np.sin(x[0]) + 7.0 * np.sin(x[1]) ** 2 + 0.1 * (x[2] ** 4) * np.sin(x[0]))

    rep = jansen_sobol_indices(
        _ishigami,
        [(-np.pi, np.pi)] * 3,
        ("x1", "x2", "x3"),
        n_base=256,
        n_bootstrap=40,
        seed=42,
    )
    assert float(np.sum(rep.sobol_st)) >= 0.95
    # x2 dominates pure main effect; x3 acts solely through interaction (ST_3 > S1_3)
    assert float(rep.sobol_st[1]) > 0.30
    assert float(rep.sobol_st[2]) > float(rep.sobol_s1[2]) + 0.05


def test_morris_screening_identifies_important_factor() -> None:
    def _linear(x: np.ndarray) -> float:
        return float(10.0 * x[0] + 0.1 * x[1] + 2.0 * x[2])

    mu_star, sigma = morris_screening(_linear, [(0.0, 1.0)] * 3, n_trajectories=16, seed=42)
    assert mu_star[0] > mu_star[2] > mu_star[1]
    assert np.all(sigma < 1e-6)  # linear function has constant elementary effects


def test_cas13d_sensitivity_and_all_benchmarks_pass() -> None:
    sens = analyze_cas13d_sensitivity(n_base=48, t_end_s=240.0, seed=42)
    assert len(sens.param_names) == 5
    assert np.all(np.isfinite(sens.sobol_st))
    assert float(np.sum(sens.sobol_st)) > 0.70

    checks = run_all_benchmarks(seed=42)
    assert len(checks) == 10
    failed = [c for c in checks if not c.passed]
    assert not failed, f"Failed benchmarks: {[(c.check_id, c.name, c.measured, c.threshold) for c in failed]}"
