#
# monitoring_benchmark/comparison_real_histories.py
#
# Project: Online Monitoring Benchmarks
# Date: 2026-08-31
# Author: Florian Heinrichs
#
# Training models with data and concept drift to test methods

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tueplots import bundles, figsizes

from comparison_simulated_histories import do_test, print_results
from mean_estimation import jackknife_estimation

plt.rcParams.update(bundles.icml2022(family="Times New Roman", usetex=False))

config = figsizes.icml2022_full()
figsize = config['figure.figsize']
figsize = figsize[0] * 0.8, figsize[1] * 1.6
config['figure.figsize'] = figsize
plt.rcParams.update(config)


def load_data(mode: str = 'accuracy') -> np.ndarray:
    filepath = "real_data\monitoring_hotel_booking.parquet"
    # filepath = "real_data\reference_hotel_booking.parquet"
    df = pd.read_parquet(filepath)

    # n = len(df)  # = 34938
    # Relevant columns: ['y_pred', 'y_pred_proba', 'is_canceled', 'timestamp']

    if mode == 'accuracy':
        y_true = df['is_canceled'].to_numpy()
        y_pred = df['y_pred'].to_numpy()
        y_corr = np.asarray(y_true == y_pred, dtype=float)
        return y_corr

    elif mode == 'confidence':
        y_pred_proba = df['y_pred_proba'].to_numpy()
        return y_pred_proba
    else:
        raise ValueError(f'mode {mode} not supported')


def display_data():
    fig, axes = plt.subplots(1, 2)

    for ax, label in zip(axes, ['accuracy', 'confidence']):
        y = load_data(label)
        n = len(y)
        m = n // 5

        g_hat = np.mean(y[:m])
        mu = jackknife_estimation(y, bw=1000)
        ax.plot(np.arange(1, n + 1), mu, label=label, c='black')
        ax.plot(np.arange(1, n + 1), [g_hat] * n, c='darkgray', ls='dashed')

    plt.show()


if __name__ == '__main__':
    display_data()
    # Test settings
    L = 1000
    min_bw = 1000
    max_bw = 1000
    delta = list(np.linspace(0, 0.1, 21))

    tests = {
        'threshold_test': {'g_hat': 'mean'},
        't_test': {'alpha': 0.05, 'g_hat': 'mean'},
        't_test_not_corrected': {'alpha': None, 'g_hat': 'mean'},
        'cusum': {'quantile': 2.226, 'page': False},
        'cusum_page': {'quantile': 2.25, 'page': True},
        'sup_norm': {'min_bw': min_bw, 'max_bw': max_bw, 'L': L,
                     'g_hat': 'mean', 'alpha': 0.05}
    }

    for mode in ['accuracy', 'confidence']:
        results_mode = {}
        x = load_data(mode)
        n = len(x)
        m = n // 5
        tests['t_test_not_corrected']['alpha'] = 0.05 * (n - m)

        for test, settings in tests.items():
            settings_update = {'m': m}
            if 'cusum' not in test:
                settings_update.update({'delta': delta})

            settings.update(settings_update)

            x_tmp = np.expand_dims(np.copy(x), axis=0)
            test_results = do_test(x_tmp, test, settings)

            for delta_val in test_results:
                if delta_val in results_mode:
                    results_mode[delta_val].update(test_results[delta_val])
                else:
                    results_mode[delta_val] = test_results[delta_val]

        print_results(results_mode, m)
