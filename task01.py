"""Выборочная функция распределения и квантиль."""
import matplotlib.pyplot as plt
import numpy as np


def ecdf_quantile(x, p, ax=None):
    """Строит правостороннюю ступенчатую ЭФР и возвращает её квантиль уровня p."""
    sample = np.sort(np.asarray(x, dtype=float).ravel())
    if not sample.size or not np.isfinite(sample).all() or not 0 <= p <= 1:
        raise ValueError("Нужны конечная непустая выборка и вероятность от 0 до 1")

    values, counts = np.unique(sample, return_counts=True)
    probability = np.cumsum(counts) / sample.size
    index = min(np.searchsorted(probability, p, side="left"), len(values) - 1)
    margin = 0.05 * (values[-1] - values[0]) or 1
    ax = plt.gca() if ax is None else ax
    ax.step(np.r_[values[0] - margin, values, values[-1] + margin],
            np.r_[0, probability, 1], where="post")
    ax.set(xlabel="x", ylabel="Выборочная F(x)")
    return float(values[index])


if __name__ == "__main__":
    print(ecdf_quantile([1, 2, 2, 4, 7], 0.75))
    plt.show()
