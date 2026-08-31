#
# monitoring_benchmark/comparison_simulated_histories.py
#
# Project: Online Monitoring Benchmarks
# Date: 2026-08-31
# Author: Florian Heinrichs
#
# Script to compare tests (monitoring schemes) based on simulated histories.


from typing import Dict, Optional

import numpy as np

from simulate_data import (mu_1, mu_2, mu_abrupt,
                           generate_iid, generate_ar, generate_ma)
from tests import (constant_threshold, t_test_online, online_cusum,
                   sup_norm_test_online)
from mean_estimation import bandwidth_cv
from quantile_estimation import estimate_gumbel_quantile


def get_error(error_type: str, settings: Dict) -> np.ndarray:
    """
    Function to generate error processes.

    :param error_type: Type of error ('iid', 'ar' or 'ma')
    :param settings: Settings as dict. Depending on error_type.
    :return: Error process as numpy array.
    :raises ValueError: If unknown error type is used.
    """
    if error_type == 'iid':
        error = generate_iid(**settings)
    elif error_type == 'ma':
        error = generate_ma(**settings)
    elif error_type == 'ar':
        error = generate_ar(**settings)
    else:
        raise ValueError(f"{error_type=} unknown.")

    return error


def get_mean(mean_type: str, settings: Dict) -> np.ndarray:
    """
    Function to mean function.

    :param mean_type: Type of mean function ('const', 'mu_1', 'mu_2' or
        'mu_abrupt')
    :param settings: Settings as dict. Depending on error_type.
    :return: Mean function as numpy array.
    :raises ValueError: If unknown mean type is used.
    """
    if mean_type == 'const':
        mean = settings.get('val', 1) * np.ones((1, settings['n']))
    elif mean_type == 'mu_1':
        mean = mu_1(**settings)
    elif mean_type == 'mu_2':
        mean = mu_2(**settings)
    elif mean_type == 'mu_abrupt':
        mean = mu_abrupt(**settings)
    else:
        raise ValueError(f"{mean_type=} unknown.")

    return mean


def do_test(data: np.ndarray, test_name: str, settings: Dict) -> Dict:
    """
    Wrapper function to evaluate tests and put results in the same format.

    :param data: Simulated model histories to use for tests.
    :param test_name: Name of the test to be done (e.g. 't_test' or 'sup_norm')
    :param settings: Settings of the test.
    :return: Dictionary with test results (and first deviations)
    :raises ValueError: If test type is unknown.
    """
    # Doing t-test
    if 't_test' in test_name:
        results = t_test_online(data, **settings)
        delta = settings.get('delta', None)
        results_dict = {
            delta_val: {test_name: results[delta_val]} for delta_val in delta
        }
    # Doing sup_norm based tests (simultaneously)
    elif test_name == 'sup_norm':
        n = data.shape[-1]
        m = settings.get('m', n)
        min_bw = settings.get('min_bw', 1)
        max_bw = settings.get('max_bw', m / 2)
        if min_bw == max_bw:
            bandwidths = min_bw * np.ones(data.shape[:-1], dtype=np.int32)
        else:
            bandwidths = bandwidth_cv(
                data[..., :m], min_bw=min_bw, max_bw=max_bw,
                num_folds=settings.get('num_folds', 2)
            )

        results_dict = {}
        for bw in np.unique(bandwidths):
            data_bw = data[(bandwidths == bw).astype(bool)]
            quantiles = estimate_gumbel_quantile(settings['L'], bw, n,
                                                 alpha=settings['alpha'])
            partial_result = sup_norm_test_online(
                data_bw, quantiles, bw, settings['m'], settings['delta'],
                g_hat=settings['g_hat'], alpha=settings['alpha']
            )
            if results_dict == {}:
                results_dict = partial_result
            else:
                for delta, results_delta in results_dict.items():
                    for k, v in results_delta.items():
                        results_dict[delta][k] = (
                            np.concatenate((v[0], partial_result[delta][k][0])),
                            np.concatenate((v[1], partial_result[delta][k][1]))
                        )
    # Doing CUSUM based tests
    elif 'cusum' in test_name:
        results = online_cusum(data, **settings)
        results_dict = {0: {test_name: results}}
    # Doing simple threshold based test
    elif 'threshold' in test_name:
        results = constant_threshold(data, **settings)
        delta = settings.get('delta', None)
        results_dict = {
            delta_val: {test_name: results[delta_val]} for delta_val in delta
        }
    else:
        raise ValueError(f"{test_name=} unknown.")

    return results_dict


def print_results(results: Dict, n: int, first_devs: Optional[Dict] = None):
    """
    Auxiliary function to print results in a readable way.

    :param results: Test results given as dictionary of the format:
        {error_type: {
            mean_type: {
                delta: {
                    test_name: result
                }
            }
        }
    :param n: Number of supporting points (observations).
    :param first_devs: (Optional) If given, specifies real times of first
        deviation from the benchmark by a threshold.
    :return: None
    """
    for error_type, results_per_error in results.items():
        for mean_type, results_per_mean in results_per_error.items():
            for delta, results_per_delta in results_per_mean.items():
                for test, result in results_per_delta.items():
                    real_dev = ""
                    if first_devs is not None:
                        real_dev = first_devs[mean_type][delta]
                        real_dev = f", real first dev: {real_dev}"

                    devs = result[1] >= 0
                    if any(devs):
                        first_dev = np.mean(result[1][devs] / n)
                        first_dev_std = np.std(result[1][devs] / n)
                    else:
                        first_dev, first_dev_std = -1, -1

                    rejection_rate = np.mean(result[0])
                    print(f"{error_type}_{mean_type}_{delta}_{test}: "
                          f"rejection rate: {rejection_rate}, first dev: "
                          f"{first_dev} (+/- {first_dev_std}) {real_dev}")


def get_first_dev(mean: np.ndarray, m: int, delta: float) -> float:
    """
    For a given mean function, calculates the time point where it first deviates
    more than a given threshold from a start value (average of first m points).

    :param mean: Mean function given as numpy array.
    :param m: Length of stable period. The initial mean is calculated over the
        first m observations.
    :param delta: Maximal allowed deviation given as float.
    :return: Point of first deviation (in unit interval).
    """
    init_mean = np.mean(mean[0, :m])
    devs = np.abs(mean[0, m:] - init_mean) > delta + 1e-10
    first_dev = m + np.where(devs)[0][0] if np.any(devs) else -1

    return first_dev


if __name__ == '__main__':
    # Data specification
    n_samples = 1000
    num_folds = 10
    L = 1000
    delta = list(np.arange(0, 31))
    n = 2000
    # m = n // 5
    m = 200
    min_bw = m // 4
    max_bw = m // 2
    
    errors = {
        'iid': {'n': n, 'n_samples': n_samples, 'sigma': 0.05, 'mean': 0.},
        'ma': {'n': n, 'n_samples': n_samples, 'sigma': 0.05, 'a': 0.5},
        'ar': {'n': n, 'n_samples': n_samples, 'sigma': 0.05, 'a': 0.25}
    }
    
    means = {
        'const': {'n': n, 'val': 0.9},
        'mu_1': {'n': n},
        'mu_2': {'n': n},
        'mu_abrupt': {'n': n, 'cp': 0.2}
    }
    
    # Test specification
    tests = {
        'threshold_test': {'g_hat': 'mean'},
        't_test': {'alpha': 0.05, 'g_hat': 'mean'},
        't_test_not_corrected': {'alpha': 0.05 * (n - m), 'g_hat': 'mean'},
        'cusum': {'quantile': 2.226, 'page': False},
        'cusum_page': {'quantile': 2.25, 'page': True},
        'sup_norm': {'num_folds': num_folds, 'min_bw': min_bw,
                     'max_bw': max_bw, 'L': L, 'g_hat': 'mean', 'alpha': 0.05}
    }
    
    for test, settings in tests.items():
        settings_update = {'m': m}
        if 'cusum' not in test:
            settings_update.update({'delta': delta})
    
        settings.update(settings_update)
    
    # Doing tests per error and mean type
    results = {}
    first_devs = {}
    for error_type, error_settings in errors.items():
        results_error = {}
    
        for mean_type, mean_settings in means.items():
            print(f"Current iteration: {n=}, {error_type=}, {mean_type=}")
            results_mean = {}
    
            first_devs[mean_type] = {}
            error = get_error(error_type, error_settings)
            mean = get_mean(mean_type, mean_settings)
            data = np.clip(100 * (mean + error), 0, 100)
    
            for delta_val in delta:
                first_dev = get_first_dev(mean, m, delta_val / 100)
                first_devs[mean_type][delta_val] = first_dev
    
            # Do tests
            for test, test_settings in tests.items():
                data_tmp = np.copy(data)
                test_results = do_test(data_tmp, test, test_settings)
    
                for delta_val in test_results:
                    if delta_val in results_mean:
                        results_mean[delta_val].update(test_results[delta_val])
                    else:
                        results_mean[delta_val] = test_results[delta_val]
    
            results_error[mean_type] = results_mean
        results[error_type] = results_error
    
    print_results(results, n, first_devs=first_devs)
