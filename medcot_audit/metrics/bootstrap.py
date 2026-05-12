"""Percentile bootstrap confidence intervals for any cell-level metric."""
from __future__ import annotations

import random
from typing import Callable, Mapping, Sequence, Tuple


def bootstrap_ci(rows: Sequence[Mapping],
                  metric_fn: Callable[[Sequence[Mapping]], float],
                  n_boot: int = 1000,
                  alpha: float = 0.05,
                  seed: int = 0) -> Tuple[float, float]:
    """Return the ``(lower, upper)`` percentile bootstrap CI of
    ``metric_fn`` applied to row-resampled draws of ``rows``."""
    n = len(rows)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        values.append(metric_fn(sample))
    values.sort()
    lo = values[int(n_boot * alpha / 2)]
    hi = values[int(n_boot * (1 - alpha / 2))]
    return lo, hi
