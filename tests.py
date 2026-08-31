#
# monitoring_benchmark/tests.py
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
# Script to calculate test statistics (more details in the papers).

from typing import Dict, List, Union

import numpy as np
from scipy.stats import norm

from quantile_estimation import (estimate_cusum_quantile,
                                 estimate_gumbel_quantile)
from mean_estimation import (get_kernel, get_kernel_derivative,
                             jackknife_estimation)
from simulate_data import generate_iid, mu_2, mu_abrupt
from variance_estimation import estimate_long_run_variance


def t_test_online(X: np.ndarray, m: int, alpha: float,
                  delta: Union[float, List], indep: bool = False,
                  g_hat: Union[str, float] = 'mean'
                  ) -> Dict:
    """
    Function to calculate online t-tests. If multiple time series are provided,
    the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param m: Length of stable period.
    :param alpha: Level of significance.
    :param delta: Threshold for hypotheses to be considered relevant.
    :param indep: Boolean that specifies whether the t-tests are to be assumed
        independent or not.
    :param g_hat: Benchmark to compare the mean of the time series against.
        Either specified as float or as string (currently "constant" or "mean")
    :return: Returns a dict with test decisions and points of first deviation
        (if any, else -1). The dictionary has the format:
            {delta: (test_decisions, first_deviations)}
    """
    # Calculate g_hat
    if g_hat == 'constant':
        g_hat = 0
    elif g_hat == 'mean':
        g_hat = np.mean(X[..., :m], axis=-1, keepdims=True)

    # Convert delta to list
    if not isinstance(delta, List):
        delta = [delta]

    X -= g_hat
    n = X.shape[-1]
    alpha_c = 1 - (1 - alpha) ** (1 / (n - m)) if indep else alpha / (n - m)

    # Do tests for all values of delta
    results = {}
    for delta_val in delta:
        test_decisions = [t_test(X[..., k:k + m], alpha_c, delta_val)
                          for k in range(n - m)]

        test_decisions = np.transpose(np.array(test_decisions))
        combined_test = np.any(test_decisions, axis=-1)
        first_dev = np.array([np.where(test)[0][0] + m if any(test) else -1
                              for test in test_decisions])
        results[delta_val] = (combined_test, first_dev)

    return results


def t_test(X: np.ndarray, alpha: float,
           delta: float) -> Union[bool, np.ndarray]:
    """
    Function to calculate t-tests. If multiple time series are provided,
    the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param alpha: Level of significance.
    :param delta: Threshold for hypotheses to be considered relevant.

    :return: Returns the test decision(s) as boolean or numpy array.
    """
    quantile = norm.ppf(1 - alpha) if delta > 0 else norm.ppf(1 - alpha / 2)
    abs_mean = np.abs(np.mean(X, axis=-1))
    std = np.std(X, ddof=1, axis=-1)
    n = X.shape[-1]

    test_decision = abs_mean > quantile * std / np.sqrt(n) + delta

    return test_decision


def constant_threshold(X: np.ndarray, m: int, delta: Union[float, List],
                       g_hat: Union[str, float] = 'mean') -> Dict:
    """
    Function to calculate a naive test, where the null is rejected whenever the
    difference exceeds delta.

    :param X: Time series given as numpy array (possibly several).
    :param m: Length of stable period.
    :param delta: Threshold for hypotheses to be considered relevant.
    :param g_hat: Benchmark to compare the mean of the time series against.
        Either specified as float or as string (currently "constant" or "mean").
    :return: Returns a dict with test decisions and points of first deviation
        (if any, else -1). The dictionary has the format:
            {delta: (test_decisions, first_deviations)}
    """
    # Calculate g_hat
    if g_hat == 'constant':
        g_hat = 0
    elif g_hat == 'mean':
        g_hat = np.mean(X[..., :m], axis=-1, keepdims=True)
    X -= g_hat

    # Convert delta to list
    delta = delta if isinstance(delta, List) else [delta]

    # Do tests for all values of delta
    results = {}
    for delta_val in delta:
        test_decisions = (np.maximum.accumulate(np.abs(X[..., m:]), axis=-1)
                          > delta_val)
        combined_test = np.any(test_decisions, axis=-1)
        first_dev = np.array([np.where(test)[0][0] + m if any(test) else -1
                              for test in test_decisions])
        results[delta_val] = (combined_test, first_dev)

    return results


def online_cusum(X: np.ndarray, quantile: float, m: int, page: bool = False
                 ) -> (np.ndarray, np.ndarray):
    """
    Function to calculate online CUSUM-tests. If multiple time series are
    provided, the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param quantile: Quantile of the asymptotic distribution given as float.
    :param m: Length of stable period.
    :param page: Boolean that specifies whether the CUSUM or page-CUSUM should
        be used.
    :return: Returns a tuple with test decisions and points of first deviation
        (if any, else -1). The tuple has the format:
            (test_decisions, first_deviations)
    """
    mean_initial = np.mean(X[..., :m], axis=-1, keepdims=True)
    std = np.std(X[..., :m], ddof=1, axis=-1)
    cumsum = np.cumsum(X[..., m:], axis=-1)
    k_max = cumsum.shape[-1]
    k_range = np.expand_dims(np.arange(1, k_max + 1), list(range(X.ndim - 1)))
    gamma = k_range * mean_initial - cumsum

    if page:
        psi = np.concatenate([np.max(np.abs(gamma[..., [k-1]] - gamma[..., :k]),
                                     axis=-1, keepdims=True)
                              for k in k_range.reshape(-1)], axis=-1)
    else:
        psi = np.abs(gamma)

    w = np.sqrt(m) / (m + k_range)

    deviations = w * psi / (std[:, None] + 1e-10) > quantile
    test_decision = np.any(deviations, axis=-1)
    first_dev = np.array([np.where(dev)[0][0] + m if any(dev) else -1
                          for dev in deviations])

    return test_decision, first_dev


def sup_norm_test_online(X: np.ndarray, quantiles: tuple,
                         bw: Union[int, np.ndarray], m: int,
                         delta: Union[float, List],
                         g_hat: Union[str, float] = 'constant',
                         h: int = 4, alpha: float = 0.05) -> Dict:
    """
    Function to calculate tests based on the sup-norm. If multiple time series
    are provided, the calculations are done in parallel.

    :param X: Time series given as numpy array (possibly several).
    :param quantile: Approximating quantile based on Gaussian approximation.
    :param bw: Bandwidth of the estimator (possibly several).
    :param m: Length of stable period.
    :param delta: Threshold for hypotheses to be considered relevant.
    :param g_hat: Benchmark to compare the mean of the time series against.
        Either specified as float or as string (currently "constant" or "mean").
    :param h: Number of auto-covariances to use for tuning bandwidth of
        estimator.
    :param alpha: Level of significance.
    :return: Returns a dict with test decisions and points of first deviation
        (if any, else -1). The dictionary has the format:
            {delta: (test_decisions, first_deviations)}
    """
    # Get relevant estimators
    mu_tilde = jackknife_estimation(X, bw)
    long_run_std = np.sqrt(
        estimate_long_run_variance(X[..., :m], mu_tilde[..., :m], h)
    )[..., np.newaxis]

    # Calculate g_hat
    if g_hat == 'constant':
        g_hat = 0
    elif g_hat == 'mean':
        g_hat = np.mean(X[..., :m], axis=-1, keepdims=True)

    d_hat = mu_tilde - g_hat
    d_cumax = np.maximum.accumulate(np.abs(d_hat), axis=-1)

    # Get relevant constants
    T = X.shape[-1] / m
    kernel_star_norm, gamma = get_constants(bw, long_run_std)
    scaling_consts = long_run_std * kernel_star_norm
    l_m = np.sqrt(2 * np.log(1 + gamma * (T - 2 * bw / m) / (2*np.pi * bw / m)))

    # Convert delta to list
    if not isinstance(delta, List):
        delta = [delta]

    # Do tests for all values of delta
    results = {}
    for delta_val in delta:
        # Calculate quantiles
        gumbel_param = 2 if delta_val == 0 else 1
        gumbel_quantile = -np.log(-np.log(1 - alpha) / gumbel_param)
        quantile = quantiles[0] if delta_val == 0 else quantiles[1]

        # Calculate test statistics
        gumbel_test = d_cumax[..., (m-bw): -bw] > delta_val + (
                scaling_consts / (np.sqrt(bw) * l_m)
                * (gumbel_quantile + l_m ** 2)
        )
        gumbel_first_dev = np.array([np.where(test)[0][0] + m if any(test)
                                     else -1 for test in gumbel_test])

        full_test = d_cumax[..., (m-bw): -bw] > delta_val + (
                quantile * scaling_consts / np.sqrt(bw)
        )
        full_first_dev = np.array([np.where(test)[0][0] + m if any(test)
                                   else -1 for test in full_test])

        result = {
            'gumbel': (np.any(gumbel_test, axis=-1), gumbel_first_dev),
            'full': (np.any(full_test, axis=-1), full_first_dev)
        }

        results[delta_val] = result

    return results


def get_constants(bw: Union[int, np.ndarray], long_run_std: np.ndarray
                  ) -> (Union[int, np.ndarray], np.ndarray):
    """
    Auxiliary function to calculate constants for tests based on the sup-norm.

    :param bw: Bandwidth of the estimator (possibly several).
    :param long_run_std: Estimated long-run variance(s).
    :return: Returns tuple of kernel norm and gamma.
    """
    # Calculate ||K*||_2
    _, kernel1 = get_kernel(bw)
    _, kernel2 = get_kernel(int(bw // np.sqrt(2)))
    pad_width = (len(kernel1) - len(kernel2)) // 2
    kernel2 = np.sqrt(8) * np.pad(kernel2, pad_width=2*(pad_width,))
    kernel_star = kernel2 - kernel1
    kernel_star_norm = np.sqrt(np.sum(kernel_star ** 2) / bw)

    # Calculate Gamma
    kernel1 = get_kernel_derivative(bw)
    kernel2 = get_kernel_derivative(int(bw // np.sqrt(2)))
    pad_width = (len(kernel1) - len(kernel2)) // 2
    kernel2 = np.sqrt(32) * np.pad(kernel2, pad_width=2 * (pad_width,))
    kernel_star_sec_derivative = kernel2 - kernel1
    gamma = (np.sqrt(- np.sum(kernel_star * kernel_star_sec_derivative) / bw)
             / (kernel_star_norm * long_run_std))

    return kernel_star_norm, gamma


def print_results(result: Dict, test_str: str, data_str: str, delta_val: float):
    """
    Auxiliary function to print results in a readable way.

    :param result: Dictionary containing results.
    :param test_str: Name of test as string.
    :param data_str: Name of dataset as string.
    :param delta_val: Value of delta as float.
    :return: None
    """
    devs = result[1] >= 0
    first_dev = np.mean(result[1][devs]) if any(devs) else -1
    first_dev_std = np.std(result[1][devs]) if any(devs) else -1
    rejection_rate = np.mean(result[0])
    print(f"{test_str}: {data_str}, {delta_val=}, "
          f"rejection rate: {rejection_rate}"
          f", first dev: {first_dev} (+/- {first_dev_std})")


if __name__ == '__main__':
    # Parameter settings
    n = 500
    m = 100
    n_samples = 10
    delta = [0, 0.01]
    bw = 50
    L = 1000

    # Generating data
    rng = np.random.default_rng()
    mean = 0.
    sample = 0.9 + generate_iid(n, n_samples, 0.05, mean=mean)
    sample_abrupt = mu_abrupt(n, 0.2) + generate_iid(n, n_samples, 0.05,
                                                     mean=mean)
    sample2 = mu_2(n) + generate_iid(n, n_samples, 0.05)
    samples = [('No change', sample), ('Abrupt change', sample_abrupt),
               ('Smooth change', sample2)]

    # Estimating quantiles
    quantiles = estimate_gumbel_quantile(L, bw, n, alpha=0.05)
    cusum_quantile = 2.226  # estimate_cusum_quantile(0.05, 1000, 100000)
    page_quant = 2.25  # estimate_cusum_quantile(0.05, 1000, 10000, page=True)

    # Calculating test statistics
    results = {}
    for data_str, data in samples:
        results[data_str] = {}

        results_ttest = t_test_online(data, m, 0.05, delta, indep=False)
        for delta_val in delta:
            results[data_str][delta_val] = {'t-test': results_ttest[delta_val]}

        results[data_str][0]['cusum'] = online_cusum(data, cusum_quantile, m)
        results[data_str][0]['cusum_page'] = online_cusum(data, page_quant, m,
                                                          page=True)

        results_sup = sup_norm_test_online(100 * data, quantiles, bw, m, delta,
                                           g_hat='mean')
        for delta_val in delta:
            results[data_str][delta_val].update(results_sup[delta_val])

        for delta_val in delta:
            for test, res in results[data_str][delta_val].items():
                print_results(res, test, data_str, delta_val)

