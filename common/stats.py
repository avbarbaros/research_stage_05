"""Statistical utilities — Wilson CI, McNemar test, bootstrap.

Adapted from Stage 4 common/stats.py.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def wilson_ci(
    n_correct: int, n_total: int, z: float = 1.96
) -> tuple[float, float, float]:
    """Wilson score confidence interval for a proportion.

    Returns (point_estimate, lower, upper).
    """
    if n_total == 0:
        return 0.0, 0.0, 0.0
    p = n_correct / n_total
    denom = 1 + z**2 / n_total
    centre = (p + z**2 / (2 * n_total)) / denom
    spread = z * math.sqrt((p * (1 - p) + z**2 / (4 * n_total)) / n_total) / denom
    return p, max(0.0, centre - spread), min(1.0, centre + spread)


def mcnemar_test(
    both_correct: int,
    a_only: int,
    b_only: int,
    both_wrong: int,
) -> tuple[float, float]:
    """McNemar's test for paired binary outcomes.

    Returns (chi2_statistic, p_value).
    """
    from scipy.stats import chi2

    if a_only + b_only == 0:
        return 0.0, 1.0
    stat = (abs(a_only - b_only) - 1) ** 2 / (a_only + b_only)
    p = 1 - chi2.cdf(stat, df=1)
    return stat, p


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for the difference in means (A − B).

    Returns (mean_diff, lower, upper).
    """
    rng = np.random.RandomState(seed)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    boot_diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot_diffs[i] = diff[idx].mean()
    lo = np.percentile(boot_diffs, 100 * alpha / 2)
    hi = np.percentile(boot_diffs, 100 * (1 - alpha / 2))
    return float(diff.mean()), float(lo), float(hi)
