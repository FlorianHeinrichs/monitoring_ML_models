#
# monitoring_benchmark/simulate_training_histories.py
#
# Project: Online Monitoring Benchmarks
# Date: 2026-08-31
# Author: Florian Heinrichs
#
# Training models with data and concept drift to test methods

from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score
import tensorflow as tf


def generate_sample(n: int, prob_overlap: float = 0.05, one_hot: bool = False,
                    ratio: float = 0.5) -> (np.ndarray, np.ndarray):
    """
    Function to generate sample data from two normal distributions.

    :param n: Number of observations (sample size).
    :param prob_overlap: Probability mass that overlaps.
    :param one_hot: Specifies whether the labels are one hot encoded.
    :param ratio: Ratio of samples sizes from both populations.
    :return: Tuple of data and labels (indicating to which population a data
        point belongs).
    """
    rng = np.random.default_rng()
    mean_shift = 2 * norm.ppf(1 - prob_overlap)
    n1 = int(ratio * n)
    n2 = n - n1

    X1 = rng.normal(loc=0, scale=1, size=(n1, 1))
    X2 = rng.normal(loc=mean_shift, scale=1, size=(n2, 1))

    if one_hot:
        y1 = np.stack([np.ones(n1), np.zeros(n1)], axis=-1)
        y2 = np.stack([np.zeros(n2), np.ones(n2)], axis=-1)
    else:
        y1, y2 = np.zeros(n1), np.ones(n2)

    X, y = np.concatenate([X1, X2]), np.concatenate([y1, y2])
    X, y = shuffle(X, y)

    return X, y


def get_epochs(data_type: str, epochs: int, steps_per_epoch: int,
               batch_size: int, one_hot: bool = False) -> List:
    """
    Generates epochs of data with (possibly) varying degree of overlap.

    :param data_type: Specifies if the degree of overlap changes, i.e., if there
        is data or concept drift.
    :param epochs: Number of epochs.
    :param steps_per_epoch: Number of batches per epoch.
    :param batch_size: Size of batches.
    :param one_hot: Boolean - indicates whether labels are one-hot encoded.
    :return: Returns list of epochs.
    """
    x = np.linspace(0, 1, epochs)

    if data_type == 'data_drift':
        probs_overlap = np.clip(0.05 + 0.125 * (x - 0.2), 0.05, 0.1)
    else:
        probs_overlap = 0.05 * np.ones(epochs)

    if data_type == 'concept_drift':
        ratios = np.clip(0.5 - (x - 0.2), 0.1, 0.5)
    else:
        ratios = 0.5 * np.ones(epochs)

    samples_per_epoch = steps_per_epoch * batch_size
    data = [
        generate_sample(samples_per_epoch, prob, one_hot=one_hot, ratio=ratio)
        for prob, ratio in zip(probs_overlap, ratios)
    ]

    return data


def setup_nn(neurons=(10, 10, 10)) -> tf.keras.models.Model:
    """
    Function to set up a sample neural net.

    :param neurons: Number of neurons in the hidden layers. Given as tuple,
        where each entry corresponds to the neurons in a hidden layer.
    :return: Neural net as TensorFlow model.
    """
    model = tf.keras.Sequential(
        [tf.keras.layers.Dense(n, activation='relu') for n in neurons]
        + [tf.keras.layers.Dense(2, activation='softmax')]
    )
    model.compile(loss='categorical_crossentropy', optimizer='Adam',
                  metrics=['accuracy'])

    return model


def train_model(model_type: str, data_type: str, initial_samples: int,
                epochs: int, steps_per_epoch: int, batch_size: int,
                mode: str = 'accuracies', verbose: bool = True) -> Tuple:
    """
    Function to generate a learning curve (and future performance) of a model.

    :param model_type: Specifies whether a logistic regression or neural network
        is used. Currently available:
            - 'log_reg': Logistic regression
            - 'nn_init': A neural net that is only trained initially.
            - 'nn_continuous': A continuously trained neural net.
    :param data_type: Specifies if the degree of overlap changes, i.e., if there
        is data or concept drift.
    :param initial_samples: Number of observations used for initial training
        (Note: The distribution of the initial sample is stable).
    :param epochs: Number of epochs.
    :param steps_per_epoch: Number of batches per epoch.
    :param batch_size: Size of batches.
    :param mode: Given as string:
        - 'accuracies' (default): Logs the model's accuracies (mean per epoch)
            during training and afterwards.
        - 'confidences': Logs the mean confidences per epoch.
    :param verbose: Boolean, specifies if the model's training history is logged
    :return: Tuple of initial accuracy and learning curve.
    :raise ValueError: If unsupported model_type is chosen.
    """
    if model_type not in ['log_reg', 'nn_init', 'nn_continuous']:
        raise ValueError(f"{model_type=} not supported.")

    if 'accuracies' not in mode and 'confidences' not in mode:
        raise ValueError(f"{mode=} not supported.")

    # Initialize model and data
    is_nn = 'nn' in model_type
    model = setup_nn() if is_nn else LogisticRegression()
    epochs = epochs + 1 if 'continuous' in model_type else epochs

    X_train_init, y_train_init = generate_sample(initial_samples, one_hot=is_nn)
    data_epochs = get_epochs(data_type, epochs, steps_per_epoch, batch_size,
                             one_hot=is_nn)

    # Train model (depending if it's a neural net or logistic regression)
    if is_nn:
        history = model.fit(X_train_init, y_train_init, epochs=10,
                            batch_size=batch_size, verbose=verbose)
        if mode == 'accuracies':
            init_value = history.history['accuracy'][-1]
        elif mode == 'confidences':
            pred = model.predict(X_train_init, verbose=verbose)
            init_value = np.mean(np.max(pred, axis=-1))
        else:
            pred = model.predict(X_train_init, verbose=verbose)
            init_value = (
                history.history['accuracy'][-1], np.mean(np.max(pred, axis=-1))
            )

    else:
        model.fit(X_train_init, y_train_init)
        if mode == 'accuracies':
            pred = model.predict(X_train_init)
            init_value = accuracy_score(y_train_init, pred)
        elif mode == 'confidences':
            pred = model.predict_proba(X_train_init)
            init_value = np.mean(np.max(pred, axis=-1))
        else:
            pred = model.predict(X_train_init)
            pred_prob = model.predict_proba(X_train_init)
            init_value = (accuracy_score(y_train_init, pred),
                          np.mean(np.max(pred_prob, axis=-1)))
    values = []

    # Check if the model should be trained continuously
    if 'continuous' in model_type:
        for i, (X, y) in enumerate(data_epochs[:-1]):
            history = model.fit(
                X, y, batch_size=batch_size, validation_data=data_epochs[i+1],
                verbose=verbose
            )

            if mode == 'accuracies':
                new_value = history.history['val_accuracy'][0]
            elif mode == 'confidences':
                pred = model.predict(X, verbose=verbose)
                new_value = np.mean(np.max(pred, axis=-1))
            else:
                pred = model.predict(X, verbose=verbose)
                new_value = (history.history['val_accuracy'][0],
                             np.mean(np.max(pred, axis=-1)))

            values.append(new_value)
    else:
        for X, y in data_epochs:
            pred = model.predict(X, verbose=verbose) if is_nn else model.predict_proba(X)

            if mode == 'accuracies':
                pred = np.argmax(pred, axis=-1)
                y = y[:, 1] if is_nn else y
                new_value = accuracy_score(y, pred)
            elif mode == 'confidences':
                new_value = np.mean(np.max(pred, axis=-1))
            else:
                y = y[:, 1] if is_nn else y
                new_value = (accuracy_score(y, np.argmax(pred, axis=-1)),
                             np.mean(np.max(pred, axis=-1)))

            values.append(new_value)

    return init_value, np.array(values)
