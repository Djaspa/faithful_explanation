"""Bootstrap confidence intervals for evaluation metrics."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class BootstrapCI:
    """Bootstrap confidence interval for a metric."""

    mean: float
    ci_lower: float
    ci_upper: float
    std: float

    def __repr__(self) -> str:
        return f"{self.mean:.4f} [{self.ci_lower:.4f}, {self.ci_upper:.4f}]"


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute bootstrap confidence interval.

    Args:
        values: Per-example metric values.
        n_resamples: Number of bootstrap resamples.
        confidence: Confidence level (default 95%).
        seed: Random seed.

    Returns:
        BootstrapCI with mean, lower, upper bounds, and std.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    rng = np.random.RandomState(seed)

    means = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = values[rng.randint(0, n, size=n)]
        means[i] = sample.mean()

    alpha = (1 - confidence) / 2
    lower = float(np.percentile(means, 100 * alpha))
    upper = float(np.percentile(means, 100 * (1 - alpha)))

    return BootstrapCI(
        mean=float(values.mean()),
        ci_lower=lower,
        ci_upper=upper,
        std=float(means.std()),
    )


def paired_bootstrap_test(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> float:
    """Paired bootstrap test: P(A > B).

    Returns p-value (fraction of resamples where A's mean > B's mean).
    Lower p-value = more confident that B > A.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    assert len(a) == len(b)
    n = len(a)
    rng = np.random.RandomState(seed)

    count_a_wins = 0
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        if a[idx].mean() > b[idx].mean():
            count_a_wins += 1

    return count_a_wins / n_resamples
