"""Доверительные интервалы для дисперсии и стандартного отклонения."""
from math import sqrt

import numpy as np
from scipy.stats import chi2


def dispersion_ci(x, method="chi2", confidence=0.95, n_resamples=10_000, seed=None):
    """Возвращает пару интервалов (дисперсия, стандартное отклонение)."""
    sample = np.asarray(x, dtype=float).ravel()
    n = sample.size
    if n < 2 or not np.isfinite(sample).all() or not 0 < confidence < 1:
        raise ValueError("Нужны хотя бы два конечных наблюдения и 0 < confidence < 1")

    tail = (1 - confidence) / 2
    if method == "chi2":
        # Для нормальной выборки (n-1) S² / σ² имеет закон χ²(n-1).
        scaled_variance = (n - 1) * sample.var(ddof=1)
        lower = scaled_variance / chi2.isf(tail, df=n - 1)
        upper = scaled_variance / chi2.ppf(tail, df=n - 1)
    elif method == "bootstrap":
        if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 2:
            raise ValueError("n_resamples должно быть целым числом не меньше 2")
        rng = np.random.default_rng(seed)
        estimates = np.empty(n_resamples)
        # Генерируем выборки партиями, чтобы ограничить размер временного массива.
        batch_size = max(1, 200_000 // n)
        for start in range(0, n_resamples, batch_size):
            stop = min(start + batch_size, n_resamples)
            batch = rng.choice(sample, size=(stop - start, n), replace=True)
            estimates[start:stop] = batch.var(axis=1, ddof=1)
        lower, upper = np.quantile(estimates, [tail, 1 - tail])
    else:
        raise ValueError("Выберите chi2 или bootstrap")

    # Корень монотонен, поэтому преобразуем обе границы интервала для σ².
    return (float(lower), float(upper)), (sqrt(lower), sqrt(upper))
