"""Statistical evaluation metrics (pure stdlib): Pass@k, Pass^k, Bootstrap CI, Permutation, McNemar, Kappa."""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Callable, Sequence


def _validate_task_counts(n: int, c: int, k: int) -> None:
    if n < 1 or k < 1 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid (n={n}, c={c}, k={k}): require 1 <= k <= n and 0 <= c <= n")


def pass_at_k_task(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator (Chen et al.) for a single task with n trials and c passes."""
    _validate_task_counts(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k_task(n: int, c: int, k: int) -> float:
    """Consistency metric Pass^k (tau-bench / CAR-bench) for a single task."""
    _validate_task_counts(n, c, k)
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def pass_at_k(task_counts: Sequence[tuple[int, int]], k: int) -> float:
    """Mean unbiased Pass@k across tasks given a sequence of (n, c) tuples."""
    if not task_counts:
        raise ValueError("task_counts must be non-empty")
    return sum(pass_at_k_task(n, c, k) for n, c in task_counts) / len(task_counts)


def pass_hat_k(task_counts: Sequence[tuple[int, int]], k: int) -> float:
    """Mean consistency Pass^k across tasks given a sequence of (n, c) tuples."""
    if not task_counts:
        raise ValueError("task_counts must be non-empty")
    return sum(pass_hat_k_task(n, c, k) for n, c in task_counts) / len(task_counts)


def latent_capability_gap(task_counts: Sequence[tuple[int, int]], k: int) -> float:
    """Latent capability gap: Pass@k - Pass@1."""
    return pass_at_k(task_counts, k) - pass_at_k(task_counts, 1)


def task_clustered_bootstrap_ci(
    task_counts: Sequence[tuple[int, int]],
    metric_fn: Callable[[Sequence[tuple[int, int]]], float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Task-clustered percentile bootstrap CI returning (estimate, ci_low, ci_high)."""
    if not task_counts:
        raise ValueError("task_counts must be non-empty")
    if n_resamples < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("Require n_resamples >= 1 and 0 < alpha < 1")

    items = list(task_counts)
    m = len(items)
    estimate = float(metric_fn(items))
    rng = random.Random(seed)
    samples = [float(metric_fn(rng.choices(items, k=m))) for _ in range(n_resamples)]
    samples.sort()

    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return estimate, samples[lo_idx], samples[hi_idx]


def exact_paired_permutation_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_permutations: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided paired permutation test returning p-value (exact when 2^m <= n_permutations)."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    if not scores_a:
        raise ValueError("Score sequences must be non-empty")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")

    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    obs = abs(sum(diffs))
    if obs <= 1e-15:
        return 1.0

    nz = [d for d in diffs if abs(d) > 1e-15]
    m = len(nz)
    if m == 0:
        return 1.0

    # Exact enumeration when 2^m fits inside the permutation budget.
    if m <= 14 and (1 << m) <= n_permutations:
        total = 1 << m
        extreme = 0
        for mask in range(total):
            s = sum(d if (mask >> i) & 1 else -d for i, d in enumerate(nz))
            if abs(s) >= obs - 1e-12:
                extreme += 1
        return extreme / total

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        s = sum(d if rng.getrandbits(1) else -d for d in nz)
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_permutations + 1)


def mcnemar_test(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> float:
    """Exact two-sided binomial McNemar test on paired binary outcomes."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("outcomes_a and outcomes_b must have equal length")
    if not outcomes_a:
        raise ValueError("Outcome sequences must be non-empty")
    b = sum(1 for a, bb in zip(outcomes_a, outcomes_b) if a and not bb)
    c = sum(1 for a, bb in zip(outcomes_a, outcomes_b) if (not a) and bb)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Use log-space for large n to avoid float overflow in 2**n.
    if n >= 1000:
        log2 = math.log(2.0)
        log_denom = n * log2
        log_terms = [
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
            for i in range(k + 1)
        ]
        m_log = max(log_terms)
        tail = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
        return min(1.0, 2.0 * tail)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def cohens_kappa(y_auto: Sequence[str], y_human: Sequence[str]) -> float:
    """Cohen's kappa inter-rater agreement between two label sequences."""
    if len(y_auto) != len(y_human):
        raise ValueError("y_auto and y_human must have equal length")
    if not y_auto:
        raise ValueError("Label sequences must be non-empty")

    n = len(y_auto)
    po = sum(1 for a, h in zip(y_auto, y_human) if a == h) / n
    ca = Counter(y_auto)
    ch = Counter(y_human)
    labels = set(ca.keys()) | set(ch.keys())
    pe = sum((ca[lbl] / n) * (ch[lbl] / n) for lbl in labels)
    if abs(1.0 - pe) <= 1e-12:
        return 1.0 if abs(1.0 - po) <= 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)
