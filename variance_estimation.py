#
# monitoring_benchmark/variance_estimation.py
#
# Project: Monitoring ML Models: Online Detection of Relevant Deviations
# Date: 2026-08-31
# Author: Florian Heinrichs
#
# This code was developed for a private research project based on the paper:
# "Bücher, A., Dette, H., & Heinrichs, F. (2021). Are deviations in a
# gradually varying mean relevant? A testing approach based on sup-norm
# estimators. The Annals of Statistics, 49(6), 3583-3617."
#
# Script to estimate long-run variance (more details in the paper).

import numpy as np


def estimate_long_run_variance(X: np.ndarray, mu: np.ndarray,
                               h: int) -> np.ndarray:
    """
    Function to estimate the (stationary) long-run variance of a given time
    series. If multiple time series are provided, the calculations are done in
    parallel.

    :param X: Time series given as numpy array (possibly several).
    :param mu: Sequence of means (possibly non-stationary).
    :param h: Number of auto-covariances to use for tuning bandwidth of
        estimator.
    :return: Long-run variance(s) given as numpy array.
    """
    n = X.shape[-1]
    X_c = X - mu

    # Calculate first h (co-)variances to tune bandwidth m
    variance = np.var(X_c, axis=-1)
    covariances = [variance]

    for k in range(1, h + 1):
        X_start = X_c[..., :-k] - np.mean(X_c[..., :-k], axis=-1, keepdims=True)
        X_end = X_c[..., k:] - np.mean(X_c[..., k:], axis=-1, keepdims=True)
        cov = np.sum(X_start * X_end, axis=-1) / (n - h)
        covariances.append(cov)

    covariances = np.array(covariances)

    # Calculate m (kernel size for partial sums)
    m_n = np.maximum(
        np.floor(np.sqrt(1 - variance / np.sum(np.abs(covariances), axis=0))
                 * n ** (1 / 3)).astype(int), 1
    )

    # Calculate long-run variance estimator
    lrv_estimator = np.array([
        np.mean(
            np.convolve(X[idx], m * [1] + m * [-1], mode='valid') ** 2, axis=-1
        ) / (2 * m) for idx, m in enumerate(m_n)
    ])

    return lrv_estimator


if __name__ == '__main__':
    # Generating data
    rng = np.random.default_rng()
    mean = 0.5
    n_samples = 10
    n = int(1e6)
    sample = rng.normal(loc=mean, scale=1, size=(n_samples, n))
    sample_mean = mean * np.ones((n_samples, n))

    # Estimating long-run variances
    long_run_variances = estimate_long_run_variance(sample, sample_mean, 10)
    print(long_run_variances)
