"""Численная оценка максимального правдоподобия для заданной плотности."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def mle(pdf, x, p0, bounds=None):
    """Возвращает оценку параметров. pdf(t, p) вычисляет плотность в точке t."""
    sample = np.asarray(x, dtype=float).ravel()
    p0 = np.atleast_1d(np.asarray(p0, dtype=float))
    if not sample.size or not np.isfinite(sample).all():
        raise ValueError("Выборка должна быть непустой и конечной")

    def negative_log_likelihood(parameters):
        densities = np.array([pdf(value, parameters) for value in sample])
        if not np.isfinite(densities).all() or np.any(densities <= 0):
            return np.inf
        return -np.log(densities).sum()

    if not np.isfinite(negative_log_likelihood(p0)):
        raise ValueError("Начальные параметры должны давать положительную плотность для всей выборки")
    result = minimize(negative_log_likelihood, p0, method="Nelder-Mead", bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


if __name__ == "__main__":
    sample = np.random.default_rng(42).normal(3, 2, size=200)
    print(mle(lambda t, p: norm.pdf(t, loc=p[0], scale=p[1]), sample, [0, 1],
              bounds=[(None, None), (1e-8, None)]))
