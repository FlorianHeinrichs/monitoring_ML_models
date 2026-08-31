#
# monitoring_benchmark/mean_estimation.py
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
# Script to estimate the mean through local linear estimation (more details in
# the papers).

from typing import Union

import numpy as np


def nadaraya_watson_estimation(X: np.ndarray, bw: Union[int, np.ndarray],
                               filter_array: np.ndarray = None) -> np.ndarray:
    """
    Function to calculate the Nadaraya-Watson estimator. If multiple time series
    are provided, the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param bw: Bandwidth of the estimator (possibly several).
    :param filter_array: Filter array to leave out certain observations (used
        for cross validation).
    :return: Returns the NW-estimator(s) given as numpy array.
    """
    if filter_array is None:
        filter_array = np.ones(X.shape[-1], dtype=bool)
    X_filtered = X.copy()
    X_filtered[..., ~filter_array] = 0

    if len(X_filtered.shape) == 1:
        X_filtered = X_filtered[np.newaxis, :]

    _, kernel = get_kernel(bw)

    support = np.ones_like(X_filtered)
    support[..., ~filter_array] = 0

    if isinstance(bw, (int, np.int32)):
        estimator = np.array([
            np.convolve(np.pad(X_filt, mode='reflect', pad_width=bw),
                        kernel, mode='valid') for X_filt in X_filtered
        ]) / (np.array([
            np.convolve(np.pad(supp, mode='reflect', pad_width=bw),
                        kernel, mode='valid') for supp in support
        ]) + 1e-10)
    else:
        estimator = np.array([
            np.convolve(np.pad(X_filtered[i], mode='reflect', pad_width=bw[i]),
                        kern, mode='valid') for i, kern in enumerate(kernel)
        ]) / (np.array([
            np.convolve(np.pad(support[i], mode='reflect', pad_width=bw[i]),
                        kern, mode='valid') for i, kern in enumerate(kernel)
        ]) + 1e-10)

    return estimator


def bandwidth_cv(X: np.ndarray, num_folds: int, min_bw: int, max_bw: int,
                 step_size: int = 1) -> np.ndarray:
    """
    Function to tune the bandwidth of the local linear estimator. If multiple
    time series are provided, the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param num_folds: Number of folds used for cross validation.
    :param min_bw: Minimal bandwidth of the estimator.
    :param max_bw: Maximal bandwidth of the estimator.
    :param step_size: Step size of bandwidth. Defaults to 1.
    :return: Returns the optimal bandwidth(s) given as numpy array.
    """
    indices = np.arange(X.shape[-1])
    indices_copy = indices.copy()
    np.random.shuffle(indices_copy)
    folds = np.split(indices_copy, num_folds)
    # n = X.shape[-1]

    best_bw = - np.ones(X.shape[:-1], dtype=int), - np.ones(X.shape[:-1])
    for bw in range(min_bw, max_bw + 1, step_size):
        mse = np.zeros(X.shape[:-1])
        for fold in folds:
            filter_array = ~np.isin(indices, fold)

            nw_estimator = nadaraya_watson_estimation(X, bw, filter_array)

            mse += np.nanmean(
                (X[..., ~filter_array] - nw_estimator[..., ~filter_array]) ** 2,
                axis=-1
            )

        # mse /= (1 + bw / n)
        better_bw = np.where((mse < best_bw[1]) | (best_bw[1] == -1))
        best_bw[0][better_bw], best_bw[1][better_bw] = bw, mse[better_bw]

    return best_bw[0]


def local_linear_estimation(X: np.ndarray, bw: Union[int, np.ndarray]
                            ) -> np.ndarray:
    """
    Function to calculate the local linear estimator. If multiple time series
    are provided, the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param bw: Bandwidth of the estimator (possibly several).
    :return: Returns the local linear estimator(s) given as numpy array.
    """
    if len(X.shape) == 1:
        X = X[np.newaxis, :]

    if isinstance(bw, (int, np.int32)):
        bw = np.array(X.shape[0] * [bw])

    support, kernel = get_kernel(bw)
    support_kernel = [supp * kern for supp, kern in zip(support, kernel)]
    S0 = np.array([np.sum(kern) for kern in kernel])[..., np.newaxis]
    S1 = np.array([np.sum(support_kern)
                   for support_kern in support_kernel])[..., np.newaxis]
    S2 = np.array([np.sum(supp ** 2 * kern)
                   for supp, kern in zip(support, kernel)])[..., np.newaxis]
    R0 = np.array([
        np.convolve(np.pad(y, mode='reflect', pad_width=bw[i]),
                    kernel[i], mode='valid') for i, y in enumerate(X)
    ])
    R1 = np.array([
        np.convolve(np.pad(y, mode='reflect', pad_width=bw[i]),
                    support_kernel[i], mode='valid') for i, y in enumerate(X)
    ])

    local_linear_estimator = (S2 * R0 - S1 * R1) / (S0 * S2 - S1 ** 2)

    return local_linear_estimator


def jackknife_estimation(X: np.ndarray,
                         bw: Union[int, np.ndarray]) -> np.ndarray:
    """
    Function to calculate the Jackknife version of the local linear estimator.
    If multiple time series are provided, the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param bw: Bandwidth of the estimator (possibly several).
    :return: Returns the local linear estimator(s) given as numpy array.
    """
    if isinstance(bw, (int, np.int32)):
        bw = np.array(X.shape[0] * [bw], dtype=int)

    jackknife_estimate = (
            2 * local_linear_estimation(X, (bw // np.sqrt(2)).astype(int))
            - local_linear_estimation(X, bw))

    if len(X.shape) == 1:
        jackknife_estimate = jackknife_estimate[0]

    return jackknife_estimate


def get_kernel(bw: Union[int, np.ndarray],
               mode: str = 'quartic') -> (np.ndarray, np.ndarray):
    """
    Auxiliary function to define the kernel.

    :param bw: Bandwidth of the estimator (possibly several).
    :param mode: Mode of the kernel given as string. Currently, only the quartic
        kernel is supported.
    :return: Returns the kernel and its support as numpy arrays.
    :raises: ValueError if unsupported mode is chosen.
    """
    bw_is_int = isinstance(bw, (int, np.int32))
    bw = np.array([bw]) if bw_is_int else bw

    support = [np.arange(-h, h + 1) / h for h in bw]

    if mode == 'quartic':
        kernel = [15 / 16 * (1 - supp ** 2) ** 2 for supp in support]
    elif mode == 'tricube':
        kernel = [70 / 81 * (1 - np.abs(supp) ** 3) ** 3 for supp in support]
    else:
        raise ValueError(f"{mode=} unknown.")

    if bw_is_int:
        support, kernel = support[0], kernel[0]

    return support, kernel


def get_kernel_derivative(bw: Union[int, np.ndarray], mode: str = 'quartic'
                          ) -> np.ndarray:
    """
    Auxiliary function to calculate the derivative of the kernel.

    :param bw: Bandwidth of the estimator (possibly several).
    :param mode: Mode of the kernel given as string. Currently, only the quartic
        kernel is supported.
    :return: Returns the kernel's derivative as numpy arrays.
    :raises: ValueError if unsupported mode is chosen.
    """
    bw_is_int = isinstance(bw, (int, np.int32))
    bw = np.array([bw]) if bw_is_int else bw

    support = [np.arange(-h, h + 1) / h for h in bw]

    if mode == 'quartic':
        kernel = [15 / 4 * (3 * supp ** 2 - 1) for supp in support]
    elif mode == 'tricube':
        kernel = [-70 / 9 * supp * np.abs(supp) * (1 - np.abs(supp) ** 3) ** 2
                  for supp in support]
    else:
        raise ValueError(f"{mode=} unknown.")

    return kernel[0] if bw_is_int else kernel


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from simulate_data import mu_1, generate_iid

    n = 500
    n_samples = 100
    mu = mu_1(n)
    error = generate_iid(n, n_samples, 0.1)
    X = mu + error
    plt.plot(X[0])
    plt.show()
    bw = bandwidth_cv(X, 5, 2, 200)
    print(f"{bw=}")

    mu_nwe = nadaraya_watson_estimation(X, bw)
    mu_lle = local_linear_estimation(X, bw)
    mu_jack = jackknife_estimation(X, bw)

    all_estimators = [(X, 'raw'), (mu_nwe, 'nwe'),  (mu_lle, 'lle'),
                      (mu_jack, 'jackknife')]

    plt.plot(np.arange(mu.shape[1]), mu[0], label='mu')
    for data, title in all_estimators:
        plt.plot(data[-1], label=title)

    plt.legend()
    plt.show()

