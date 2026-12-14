"""Unit tests for statistical metrics (Pass@k, Pass^k, Bootstrap CI, Permutation, McNemar, Kappa)."""

from __future__ import annotations

import pytest

from os_llm_agent.analysis.metrics import (
    cohens_kappa,
    exact_paired_permutation_test,
    latent_capability_gap,
    mcnemar_test,
    pass_at_k,
    pass_at_k_task,
    pass_hat_k,
    pass_hat_k_task,
    task_clustered_bootstrap_ci,
)


def test_pass_at_k_task_exact_edge_and_intermediate_cases() -> None:
    # Edge cases: c=0 -> 0.0; c=n -> 1.0; n - c < k -> 1.0
    assert pass_at_k_task(n=3, c=0, k=1) == pytest.approx(0.0, abs=1e-12)
    assert pass_at_k_task(n=3, c=0, k=3) == pytest.approx(0.0, abs=1e-12)
    assert pass_at_k_task(n=3, c=3, k=1) == pytest.approx(1.0, abs=1e-12)
    assert pass_at_k_task(n=3, c=3, k=3) == pytest.approx(1.0, abs=1e-12)
    assert pass_at_k_task(n=5, c=3, k=3) == pytest.approx(1.0, abs=1e-12)

    # Hand-computed: n=5, c=2, k=3 -> 1 - C(3,3)/C(5,3) = 1 - 1/10 = 0.9
    assert pass_at_k_task(n=5, c=2, k=3) == pytest.approx(0.9, abs=1e-12)
    # Hand-computed: n=5, c=1, k=3 -> 1 - C(4,3)/C(5,3) = 1 - 4/10 = 0.6
    assert pass_at_k_task(n=5, c=1, k=3) == pytest.approx(0.6, abs=1e-12)
    # Hand-computed: n=3, c=1, k=1 -> 1/3
    assert pass_at_k_task(n=3, c=1, k=1) == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_pass_hat_k_task_exact_cases() -> None:
    # Edge cases: c=0 -> 0; c < k -> 0; c=n -> 1
    assert pass_hat_k_task(n=3, c=0, k=1) == pytest.approx(0.0, abs=1e-12)
    assert pass_hat_k_task(n=3, c=2, k=3) == pytest.approx(0.0, abs=1e-12)
    assert pass_hat_k_task(n=3, c=3, k=3) == pytest.approx(1.0, abs=1e-12)
    # Hand-computed: n=5, c=3, k=3 -> C(3,3)/C(5,3) = 1/10 = 0.1
    assert pass_hat_k_task(n=5, c=3, k=3) == pytest.approx(0.1, abs=1e-12)
    # Hand-computed: n=5, c=4, k=3 -> C(4,3)/C(5,3) = 4/10 = 0.4
    assert pass_hat_k_task(n=5, c=4, k=3) == pytest.approx(0.4, abs=1e-12)


def test_pass_metrics_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        pass_at_k_task(n=2, c=1, k=3)
    with pytest.raises(ValueError):
        pass_hat_k_task(n=3, c=4, k=1)
    with pytest.raises(ValueError):
        pass_at_k_task(n=3, c=1, k=0)
    with pytest.raises(ValueError):
        pass_at_k([], k=1)


def test_aggregate_pass_at_k_pass_hat_k_and_latent_gap() -> None:
    # 4 tasks with n=3: c = [0, 1, 2, 3]
    # Pass@1 = (0 + 1/3 + 2/3 + 1) / 4 = 0.5
    # Pass@3 = (0 + 1 + 1 + 1) / 4 = 0.75
    # Pass^3 = (0 + 0 + 0 + 1) / 4 = 0.25
    # Latent gap(3) = 0.75 - 0.5 = 0.25
    counts = [(3, 0), (3, 1), (3, 2), (3, 3)]
    assert pass_at_k(counts, k=1) == pytest.approx(0.5, abs=1e-12)
    assert pass_at_k(counts, k=3) == pytest.approx(0.75, abs=1e-12)
    assert pass_hat_k(counts, k=3) == pytest.approx(0.25, abs=1e-12)
    assert latent_capability_gap(counts, k=3) == pytest.approx(0.25, abs=1e-12)


def test_task_clustered_bootstrap_ci_bounds_and_reproducibility() -> None:
    counts = [(3, 3)] * 5 + [(3, 0)] * 5
    est1, lo1, hi1 = task_clustered_bootstrap_ci(
        counts, lambda c: pass_at_k(c, k=1), n_resamples=1000, alpha=0.05, seed=7
    )
    est2, lo2, hi2 = task_clustered_bootstrap_ci(
        counts, lambda c: pass_at_k(c, k=1), n_resamples=1000, alpha=0.05, seed=7
    )
    assert (est1, lo1, hi1) == (est2, lo2, hi2)
    assert est1 == pytest.approx(0.5, abs=1e-12)
    assert 0.0 <= lo1 <= est1 <= hi1 <= 1.0


def test_exact_paired_permutation_test() -> None:
    # Identical scores -> p = 1.0
    a = [0.0, 0.5, 1.0, 0.5, 0.0, 1.0]
    assert exact_paired_permutation_test(a, a) == pytest.approx(1.0, abs=1e-12)

    # All 10 paired tasks strictly improve -> exact p = 2 / 2^10 = 1/512
    base = [0.0] * 10
    better = [1.0] * 10
    p_exact = exact_paired_permutation_test(base, better, n_permutations=10_000)
    assert p_exact == pytest.approx(2.0 / 1024.0, abs=1e-12)

    # Monte Carlo branch (m=20 -> 2^20 > n_permutations=2000)
    p_mc1 = exact_paired_permutation_test([0.0] * 20, [1.0] * 20, n_permutations=2000, seed=99)
    p_mc2 = exact_paired_permutation_test([0.0] * 20, [1.0] * 20, n_permutations=2000, seed=99)
    assert p_mc1 == p_mc2
    assert p_mc1 == pytest.approx(1.0 / 2001.0, abs=1e-12)

    with pytest.raises(ValueError):
        exact_paired_permutation_test([0.0], [1.0], n_permutations=0)


def test_mcnemar_test_exact_binomial() -> None:
    # 10 discordant pairs: b=9, c=1 -> two-sided exact binomial p = 2*(C(10,0)+C(10,1))/2^10 = 22/1024
    outcomes_a = [True] * 9 + [False] * 1 + [True] * 5 + [False] * 5
    outcomes_b = [False] * 9 + [True] * 1 + [True] * 5 + [False] * 5
    p = mcnemar_test(outcomes_a, outcomes_b)
    assert p == pytest.approx(22.0 / 1024.0, abs=1e-12)

    # Zero discordant pairs -> p = 1.0
    assert mcnemar_test([True, False], [True, False]) == pytest.approx(1.0, abs=1e-12)

    # Empty inputs must raise ValueError
    with pytest.raises(ValueError):
        mcnemar_test([], [])

    # Large discordant count (>=1024) must not raise OverflowError
    big_a = [True] * 600 + [False] * 600
    big_b = [False] * 600 + [True] * 600
    assert mcnemar_test(big_a, big_b) == pytest.approx(1.0, abs=1e-12)


def test_cohens_kappa() -> None:
    labels = ["FM1", "FM2", "FM3", "FM4", "FM5", "FM6"]
    assert cohens_kappa(labels, labels) == pytest.approx(1.0, abs=1e-12)
    # Systematic complete disagreement on balanced binary labels -> kappa = -1.0
    assert cohens_kappa(["A", "A", "B", "B"], ["B", "B", "A", "A"]) == pytest.approx(
        -1.0, abs=1e-12
    )
    # Constant perfect agreement (pe == 1.0) -> 1.0 without ZeroDivisionError
    assert cohens_kappa(["FM1", "FM1"], ["FM1", "FM1"]) == pytest.approx(1.0, abs=1e-12)
