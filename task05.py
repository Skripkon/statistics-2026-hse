"""Процентильный бутстреп-интервал для произвольной скалярной оценки."""
import numpy as np


def bootci(est, x, confidence=0.95, n_resamples=10_000, seed=None):
    sample = np.asarray(x).ravel()
    if not sample.size or not 0 < confidence < 1 or n_resamples < 1:
        raise ValueError("Нужны выборка, уровень доверия от 0 до 1 и положительное число повторов")
    rng = np.random.default_rng(seed)
    estimates = np.array([est(rng.choice(sample, size=sample.size, replace=True))
                          for _ in range(n_resamples)], dtype=float)
    if estimates.shape != (n_resamples,) or not np.isfinite(estimates).all():
        raise ValueError("Оценка должна возвращать одно конечное число")
    alpha = 1 - confidence
    return np.quantile(estimates, [alpha / 2, 1 - alpha / 2])


if __name__ == "__main__":
    print(bootci(np.median, [1, 2, 2, 4, 7], seed=42))
