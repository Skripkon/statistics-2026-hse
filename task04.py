"""Точечные оценки среднего, медианы, разброса и формы распределения."""
import numpy as np
from scipy.special import gammaln
from scipy.stats import kurtosis, skew


def point_estimates(x):
    sample = np.asarray(x, dtype=float).ravel()
    n = sample.size
    if n < 4 or not np.isfinite(sample).all():
        raise ValueError("Нужно не менее четырёх конечных наблюдений")

    var_mle = np.var(sample, ddof=0)
    var_unbiased = np.var(sample, ddof=1)
    # Для нормального распределения E[s] = c4 * sigma, где s = sqrt(var_unbiased).
    c4 = np.sqrt(2 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    return {
        "mean": np.mean(sample),
        "median": np.median(sample),
        "variance_ddof0": var_mle,
        "variance_unbiased": var_unbiased,
        "std_ddof0": np.sqrt(var_mle),
        "std_ddof1": np.sqrt(var_unbiased),
        "std_unbiased_normal": np.sqrt(var_unbiased) / c4,
        # Поправки на конечный объём выборки, эксцесс нормального закона равен 0.
        "skewness_corrected": skew(sample, bias=False) if var_mle else np.nan,
        "excess_kurtosis_corrected": kurtosis(sample, fisher=True, bias=False) if var_mle else np.nan,
    }


if __name__ == "__main__":
    print(point_estimates([1, 2, 2, 4, 7]))
