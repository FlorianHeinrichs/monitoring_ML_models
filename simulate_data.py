#
# monitoring_benchmark/simulate_data.py
#
# Project: Monitoring ML Models: Online Detection of Relevant Deviations
# Date: 2026-08-31
# Author: Florian Heinrichs
#
# This code was developed for a private research project based on the paper:
# "Bücher, A., Dette, H., & Heinrichs, F. (2021). Are deviations in a gradually
# varying mean relevant? A testing approach based on sup-norm estimators. The
# Annals of Statistics, 49(6), 3583-3617."
#
# Script to generate data (more details in the paper)

import matplotlib.pyplot as plt
import numpy as np


def mu_1(n: int, a: float = 0.145) -> np.ndarray:
    """
    Generates a non-monotonically decreasing function (defined on the unit
    interval).

    :param n: Number of supporting points (observations).
    :param a: Scaling parameter.
    :return: Function values at points np.arange(n) / n
    """
    mu = 0.85 + 1 / 20 * np.sin(8 * np.pi * np.linspace(0, 1, n))
    mu[n//4:] -= a * np.linspace(0, 3/4, n - n // 4)

    return mu.reshape((1, n))


def mu_2(n: int) -> np.ndarray:
    """
    Generates a monotonically decreasing function (defined on the unit
    interval).

    :param n: Number of supporting points (observations).
    :return: Function values at points np.arange(n) / n
    """
    mu = - np.sin(2 * np.pi * np.linspace(0, 1, n))
    mu[:n//4] = -1
    mu[(3*n)//4:] = 1
    mu = - 1/10 * mu + 0.8

    return mu.reshape((1, n))


def mu_abrupt(n: int, cp: float) -> np.ndarray:
    """
    Generates a step function with change point at "cp" (defined on the unit
    interval).

    :param n: Number of supporting points (observations).
    :param cp: Position of change point in the unit interval (as float).
    :return: Function values at points np.arange(n) / n
    """
    mu = np.zeros(n)
    mu[int(cp * n):] = -1/5
    mu += 9/10

    return mu.reshape((1, n))


def generate_iid(n: int, n_samples: int, sigma: float,
                 mean: float = 0.) -> np.ndarray:
    """
    Generates normally distributed iid errors.

    :param n: Number of supporting points (observations).
    :param n_samples: Number of (independent) trajectories.
    :param sigma: Standard deviation of errors.
    :param mean: Mean of errors.
    :return: Errors at points np.arange(n) / n. Output has shape (n_samples, n).
    """
    rng = np.random.default_rng()
    errors = rng.normal(loc=mean, scale=sigma, size=(n_samples, n))

    return errors


def generate_ar(n: int, n_samples: int, sigma: float, burn_in: int = 100,
                a: float = 1/2) -> np.ndarray:
    """
    Generates AR(1) errors.

    :param n: Number of supporting points (observations).
    :param n_samples: Number of (independent) trajectories.
    :param sigma: Standard deviation of errors.
    :param burn_in: Time steps used for burn in of AR process.
    :param a: Autoregressive coefficient.
    :return: Errors at points np.arange(n) / n. Output has shape (n_samples, n).
    """
    rng = np.random.default_rng()
    epsilon = rng.normal(loc=0, scale=1, size=(n_samples, n + burn_in))

    errors = np.zeros((n_samples, n + burn_in))

    errors[:, 0] = epsilon[:, 0]
    for i in range(1, n + burn_in):
        errors[:, i] = a * errors[:, i - 1] + epsilon[:, i]

    var_errors = 1 / (1 - a ** 2)
    errors = sigma / np.sqrt(var_errors) * errors[:, burn_in:]

    return errors


def generate_ma(n: int, n_samples: int, sigma: float,
                a: float = 1/2) -> np.ndarray:
    """
    Generates MA(1) errors.

    :param n: Number of supporting points (observations).
    :param n_samples: Number of (independent) trajectories.
    :param sigma: Standard deviation of errors.
    :param a: MA coefficient.
    :return: Errors at points np.arange(n) / n. Output has shape (n_samples, n).
    """
    rng = np.random.default_rng()
    epsilon = rng.normal(loc=0, scale=1, size=(n_samples, n + 1))

    errors = epsilon[:, 1:] + a * epsilon[:, :-1]

    var_errors = 1 + a ** 2
    errors = sigma / np.sqrt(var_errors) * errors

    return errors
