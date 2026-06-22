"""Numerical gradient checks for the analytic backpropagation gradients."""

import numpy as np
import pytest

from src.mlp import MLP, binary_cross_entropy


def make_toy_data(n=12, n_features=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    # A linearly separable-ish rule plus noise gives a real two class target.
    logits = X @ np.array([1.5, -2.0, 0.8]) + 0.3
    y = (logits > 0).astype(np.float64)
    return X, y


def numerical_gradient(model, X, y, param_name, eps=1e-6):
    """Central difference gradient of the loss for one parameter array."""
    param = model.params[param_name]
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        original = param[idx]

        param[idx] = original + eps
        loss_plus = binary_cross_entropy(y, model.predict_proba(X))

        param[idx] = original - eps
        loss_minus = binary_cross_entropy(y, model.predict_proba(X))

        param[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        it.iternext()
    return grad


@pytest.mark.parametrize("param_name", ["W1", "b1", "W2", "b2"])
def test_analytic_matches_numerical_gradient(param_name):
    X, y = make_toy_data()
    model = MLP(n_input=X.shape[1], n_hidden=5, seed=42)

    _, cache = model.forward(X)
    analytic = model.backward(y, cache)[param_name]
    numeric = numerical_gradient(model, X, y, param_name)

    assert analytic.shape == numeric.shape
    # Tight absolute and relative tolerance: a wrong derivation would fail this.
    assert np.allclose(analytic, numeric, atol=1e-6, rtol=1e-4)


def test_gradient_is_nonzero_when_model_is_wrong():
    """A model that is not yet fitted should produce a real, nonzero gradient."""
    X, y = make_toy_data()
    model = MLP(n_input=X.shape[1], n_hidden=5, seed=7)
    _, cache = model.forward(X)
    grads = model.backward(y, cache)
    total = sum(float(np.sum(np.abs(g))) for g in grads.values())
    assert total > 1e-3


def test_relative_error_is_small():
    """Report the relative error between analytic and numeric gradients."""
    X, y = make_toy_data(seed=3)
    model = MLP(n_input=X.shape[1], n_hidden=4, seed=11)
    _, cache = model.forward(X)
    analytic = model.backward(y, cache)
    for name in ["W1", "b1", "W2", "b2"]:
        a = analytic[name].reshape(-1)
        num = numerical_gradient(model, X, y, name).reshape(-1)
        denom = np.maximum(1e-8, np.abs(a) + np.abs(num))
        rel_err = np.max(np.abs(a - num) / denom)
        assert rel_err < 1e-4
