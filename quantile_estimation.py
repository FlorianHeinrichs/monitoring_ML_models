#
# monitoring_benchmark/quantile_estimation.py
#
# Project: Monitoring ML Models: Online Detection of Relevant Deviations
# Date: 2026-08-31
# Author: Florian Heinrichs
#
# This code was developed for a private research project based on the papers:
# - "Bücher, A., Dette, H., & Heinrichs, F. (2021). Are deviations in a
# gradually varying mean relevant? A testing approach based on sup-norm
# estimators. The Annals of Statistics, 49(6), 3583-3617."
# - "Kirch, C., & Stoehr, C. (2019). Sequential change point tests based on
# U‐statistics. Scandinavian Journal of Statistics."
#
# Script to estimate quantiles (more details in the papers)

from typing import Union, Tuple

import numpy as np
from scipy.stats import norm

from mean_estimation import get_kernel


def estimate_gumbel_quantile(n_samples: int, bw: int, n: int,
                             alpha: float = None) -> Union[Tuple, np.ndarray]:
    """
    Calculates approximation of (asymptotic) Gumbel quantiles
    (see Bücher et al.).

    :param n_samples: Number of (independent) trajectories.
    :param bw: Bandwidth of the kernels.
    :param n: Number of supporting points (observations).
    :param alpha: Level of the quantile. If alpha is None, the whole simulated
        error processes are returned. Defaults to None.
    :return: Estimated alpha quantiles. If alpha is None: errors at points
        np.arange(n) / n with shape (n_samples, n).
    """
    # Define errors
    rng = np.random.default_rng()
    V = rng.standard_normal(size=(n_samples, n))

    # Define kernel
    _, kernel1 = get_kernel(bw)
    _, kernel2 = get_kernel(int(bw // np.sqrt(2)))
    pad_width = (len(kernel1) - len(kernel2)) // 2
    kernel2 = np.sqrt(8) * np.pad(kernel2, pad_width=2 * (pad_width,))
    kernel_star = kernel2 - kernel1
    kernel_star_norm = np.sqrt(np.sum(kernel_star ** 2))

    # Convolve errors and kernel
    quantiles = (np.array([np.convolve(w, kernel_star, mode='same') for w in V])
                 / kernel_star_norm)

    if alpha is None:
        return quantiles
    else:
        abs_quantiles = np.abs(quantiles)
        max_simple = np.max(quantiles, axis=-1)
        max_abs = np.max(abs_quantiles, axis=-1)
        quantile_simple = np.sort(max_simple)[int((1 - alpha) * n_samples)]
        quantile_abs = np.sort(max_abs)[int((1 - alpha) * n_samples)]

        return quantile_simple, quantile_abs


def estimate_cusum_quantile(alpha: float, n_points: int, n_samples: int,
                            page: bool = False) -> float:
    """
    Calculates approximation of (asymptotic) quantiles
    (see Kirch & Stoehr).

    :param alpha: Level of significance.
    :param n_points: Number of supporting points (in the unit interval).
    :param n_samples: Number of (independent) trajectories.
    :param page: Boolean to specify whether to use CUSUM or Page-CUSUM.
    :return: Quantile given as float.
    """
    maxima = []
    std = np.sqrt(1 / n_points)

    for _ in range(n_samples):
        W_increment = norm.rvs(scale=std, size=n_points)
        W = np.cumsum(W_increment)
        k_max = W.shape[0]

        if page:
            maximum = np.max([
                np.max(
                    np.abs(W[k] - (k_max - k) / (k_max - np.arange(k)) * W[:k])
                ) for k in np.arange(1, k_max)
            ])
        else:
            maximum = np.max(np.abs(W))

        maxima.append(maximum)

    quantile = np.sort(maxima)[- int(alpha * n_samples)]

    return quantile


if __name__ == '__main__':
    # quantile = estimate_cusum_quantile(0.05, 100, 100, page=True)
    # print(quantile)

    quantiles = estimate_gumbel_quantile(1000, 5, 200, alpha=0.05)
    print(quantiles)
