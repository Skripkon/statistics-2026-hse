"""Гауссовская ядерная оценка плотности с шириной окна по правилу Скотта."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde


def plot_kde(x, ax=None):
    """Строит график плотности и возвращает оценку, которую можно вызвать в любой точке."""
    sample = np.asarray(x, dtype=float).ravel()
    if sample.size < 2 or not np.isfinite(sample).all() or np.ptp(sample) == 0:
        raise ValueError("Для правила Скотта нужны хотя бы два различных конечных наблюдения")
    density = gaussian_kde(sample)
    bandwidth = float(np.sqrt(density.covariance[0, 0]))
    grid = np.linspace(sample.min() - 4 * bandwidth, sample.max() + 4 * bandwidth, 400)
    ax = plt.gca() if ax is None else ax
    ax.plot(grid, density(grid))
    ax.set(xlabel="x", ylabel="Оценка плотности")
    return density


if __name__ == "__main__":
    plot_kde(np.random.default_rng(42).normal(size=200))
    plt.show()
