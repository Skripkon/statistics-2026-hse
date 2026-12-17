"""Доверительные интервалы для квантили непрерывного распределения."""
from bisect import bisect_right
from math import ceil, floor, sqrt

import numpy as np
from scipy.stats import beta, norm


def quantile_ci(x, q, method="exact", confidence=0.95):
    """Интервал для x_q. method: normal (приближённый) или exact."""
    sample = np.sort(np.asarray(x, dtype=float).ravel())
    n = sample.size
    if not n or not np.isfinite(sample).all():
        raise ValueError("Нужна непустая выборка конечных чисел")
    if not 0 < q < 1 or not 0 < confidence < 1:
        raise ValueError("q и confidence должны лежать строго между 0 и 1")

    tail = (1 - confidence) / 2
    if method == "normal":
        # Для K ~ Bin(n, q) приближаем P(K < lower) и P(K >= upper).
        center = n * q
        radius = norm.isf(tail) * sqrt(n * q * (1 - q))
        lower = floor(center - radius + 0.5)
        upper = ceil(center + radius + 0.5)
    elif method == "exact":
        # F(X_(k)) ~ Beta(k, n+1-k). Ищем крайние допустимые ранги.
        lower = bisect_right(
            range(1, n + 1), tail, key=lambda k: beta.sf(q, k, n + 1 - k)
        )
        upper = n + 1 - bisect_right(
            range(n, 0, -1), tail, key=lambda k: beta.cdf(q, k, n + 1 - k)
        )
    else:
        raise ValueError("Выберите normal или exact")

    # Если выборка слишком мала для конечной границы, оставляем бесконечность.
    return (
        float(sample[lower - 1]) if lower >= 1 else -np.inf,
        float(sample[upper - 1]) if upper <= n else np.inf,
    )
