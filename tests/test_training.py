"""Behavioural tests: training reduces loss and separates a toy dataset."""

import numpy as np
import pytest

from src.mlp import MLP, sigmoid, binary_cross_entropy


def make_xor(n_per_quadrant=40, seed=0):
    """A small XOR style dataset that a linear model cannot solve."""
    rng = np.random.default_rng(seed)
    centers = {
        (0.0, 0.0): 0,
        (1.0, 1.0): 0,
        (0.0, 1.0): 1,
        (1.0, 0.0): 1,
    }
    xs, ys = [], []
    for (cx, cy), label in centers.items():
        pts = rng.normal(loc=[cx, cy], scale=0.12, size=(n_per_quadrant, 2))
        xs.append(pts)
        ys.append(np.full(n_per_quadrant, label, dtype=np.float64))
    X = np.vstack(xs)
    y = np.concatenate(ys)
    return X, y


def test_loss_decreases_over_training():
    X, y = make_xor(seed=1)
    model = MLP(n_input=2, n_hidden=8, seed=123)
    history = model.fit(X, y, lr=0.5, epochs=300)

    assert len(history) == 300
    assert np.isfinite(history).all()
    # The loss at the end of training must be clearly below where it started.
    assert history[-1] < history[0]
    assert history[-1] < 0.5 * history[0]


def test_loss_is_monotone_on_average():
    X, y = make_xor(seed=2)
    model = MLP(n_input=2, n_hidden=8, seed=99)
    history = model.fit(X, y, lr=0.4, epochs=400)

    # Compare averaged windows to allow tiny step to step wobble.
    early = np.mean(history[:50])
    late = np.mean(history[-50:])
    assert late < early


def test_model_learns_xor_classification():
    X, y = make_xor(seed=5)
    model = MLP(n_input=2, n_hidden=8, seed=2024)
    model.fit(X, y, lr=0.5, epochs=800)

    preds = model.predict(X)
    accuracy = float(np.mean(preds == y))
    # A single hidden layer net should comfortably solve this XOR cloud.
    assert accuracy > 0.95


def test_single_sgd_step_reduces_loss_locally():
    X, y = make_xor(seed=8)
    model = MLP(n_input=2, n_hidden=6, seed=321)
    before = model.loss(X, y)
    model.train_step(X, y, lr=0.3)
    after = model.loss(X, y)
    assert after < before


def test_sigmoid_is_stable_for_large_inputs():
    z = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    out = sigmoid(z)
    assert np.all(np.isfinite(out))
    assert np.all((out >= 0.0) & (out <= 1.0))
    assert out[2] == pytest.approx(0.5)


def test_bce_matches_manual_computation():
    y_true = np.array([1.0, 0.0])
    y_prob = np.array([0.9, 0.2])
    expected = -np.mean([np.log(0.9), np.log(0.8)])
    assert binary_cross_entropy(y_true, y_prob) == pytest.approx(expected)
