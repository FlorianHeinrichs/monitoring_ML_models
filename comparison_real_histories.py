#
# monitoring_benchmark/comparison_real_histories.py
#
# Project: Online Monitoring Benchmarks
# Date: 2026-08-31
# Author: Florian Heinrichs
#
# Training models with data and concept drift to test methods


import numpy as np

from comparison_simulated_histories import do_test, print_results


if __name__ == '__main__':
    # Test settings
    epochs = 2000
    L = 1000
    m = 200  # epochs // 5
    num_folds = 10
    min_bw = m // 2
    max_bw = m // 2
    delta = list(np.linspace(0, 10, 21))

    tests = {
        'threshold_test': {'g_hat': 'mean'},
        't_test': {'alpha': 0.05, 'g_hat': 'mean'},
        't_test_not_corrected': {'alpha': 0.05 * (epochs - m), 'g_hat': 'mean'},
        'cusum': {'quantile': 2.226, 'page': False},
        'cusum_page': {'quantile': 2.25, 'page': True},
        'sup_norm': {'num_folds': num_folds, 'min_bw': min_bw, 'max_bw': max_bw,
                     'L': L, 'g_hat': 'mean', 'alpha': 0.05}
    }

    for test, settings in tests.items():
        settings_update = {'m': m}
        if 'cusum' not in test:
            settings_update.update({'delta': delta})

        settings.update(settings_update)

    # Doing tests per error and mean type
    for mode in ['accuracies', 'confidences']:
        results = {}
        for data_type in ['stable', 'data_drift', 'concept_drift']:
            results[data_type] = {}
            for model_type in ['log_reg', 'nn_init', 'nn_continuous']:
                # Train models to generate training histories
                results_model = {}
                mode_idx = 0 if mode == 'accuracies' else 1
                data = 100 * np.array(np.load(
                    f'data/simulated_histories_{model_type}_{data_type}_{epochs}.npy',
                    allow_pickle=True
                ).flat[0]['histories'])[..., mode_idx]

                # Do tests
                for test, test_settings in tests.items():
                    data_tmp = np.copy(data)
                    test_results = do_test(data_tmp, test, test_settings)

                    for delta_val in test_results:
                        if delta_val in results_model:
                            results_model[delta_val].update(test_results[delta_val])
                        else:
                            results_model[delta_val] = test_results[delta_val]

                results[data_type][model_type] = results_model

        print_results(results, epochs)
