"""Двусторонний доверительный интервал для математического ожидания."""
import numpy as np
from scipy.stats import kstwo, norm, t


def mean_ci(x, method="student", confidence=0.95, bounds=None):
    """Методы normal, student и hora. Для hora нужны известные границы непрерывного закона."""
    sample = np.asarray(x, dtype=float).ravel()
    n = sample.size
    if not n or not np.isfinite(sample).all() or not 0 < confidence < 1:
        raise ValueError("Нужна непустая конечная выборка и уровень доверия от 0 до 1")
    mean = sample.mean()
    alpha = 1 - confidence
    if method == "hora":
        if bounds is None:
            raise ValueError("Укажите известные нижнюю и верхнюю границы распределения")
        lower, upper = bounds
        if not np.isfinite([lower, upper]).all() or not lower <= sample.min() <= sample.max() <= upper:
            raise ValueError("Все наблюдения должны лежать в указанных конечных границах")
        # Хора–Хора: интегрируем двустороннюю полосу Колмогорова–Смирнова.
        radius = (upper - lower) * kstwo.isf(alpha, n)
        return max(lower, mean - radius), min(upper, mean + radius)

    if method not in ("normal", "student") or n < 2:
        raise ValueError("Выберите normal или student и укажите хотя бы два наблюдения")
    critical = norm.isf(alpha / 2) if method == "normal" else t.isf(alpha / 2, df=n - 1)
    radius = critical * sample.std(ddof=1) / np.sqrt(n)
    return mean - radius, mean + radius


if __name__ == "__main__":
    for method in ("normal", "student", "hora"):
        print(method, mean_ci([1, 2, 2, 4, 7], method, bounds=(0, 10)))
