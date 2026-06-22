"""A two layer perceptron and backpropagation implemented in pure NumPy.

The network solves a binary classification problem. The architecture is

    input -> Linear -> tanh -> Linear -> sigmoid -> probability

Training minimises the binary cross entropy loss with plain stochastic
gradient descent. Every gradient used in the backward pass is derived
analytically so that a numerical gradient check can confirm correctness.
"""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid applied elementwise."""
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    negative = ~positive
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[negative])
    out[negative] = exp_z / (1.0 + exp_z)
    return out


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    """Mean binary cross entropy between targets and predicted probabilities."""
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    losses = -(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))
    return float(np.mean(losses))


class MLP:
    """A one hidden layer perceptron for two class problems.

    Parameters
    ----------
    n_input:
        Number of input features.
    n_hidden:
        Number of units in the hidden layer.
    seed:
        Seed for the random number generator used to initialise weights.
    """

    def __init__(self, n_input: int, n_hidden: int, seed: int | None = None):
        rng = np.random.default_rng(seed)
        # Small random weights keep the initial activations away from the
        # saturated regions of tanh and sigmoid.
        self.W1 = rng.normal(0.0, 0.5, size=(n_input, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, 0.5, size=(n_hidden, 1))
        self.b2 = np.zeros(1)

    # ------------------------------------------------------------------
    # Parameter helpers
    # ------------------------------------------------------------------
    @property
    def params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute predicted probabilities and cache intermediate values.

        Returns the probability of the positive class for each row of ``X``
        together with a cache that the backward pass consumes.
        """
        X = np.asarray(X, dtype=np.float64)
        z1 = X @ self.W1 + self.b1          # pre activation of hidden layer
        a1 = np.tanh(z1)                    # hidden activation
        z2 = a1 @ self.W2 + self.b2         # pre activation of output
        prob = sigmoid(z2)                  # output probability, shape (n, 1)
        cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "prob": prob}
        return prob.reshape(-1), cache

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        prob, _ = self.forward(X)
        return prob

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        prob, _ = self.forward(X)
        return binary_cross_entropy(np.asarray(y, dtype=np.float64).reshape(-1), prob)

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------
    def backward(self, y: np.ndarray, cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Analytic gradients of the mean BCE loss with respect to params.

        The combination of sigmoid output and binary cross entropy gives the
        clean upstream gradient ``(prob - y) / n`` at the output pre activation.
        """
        X = cache["X"]
        a1 = cache["a1"]
        z1 = cache["z1"]
        prob = cache["prob"].reshape(-1, 1)

        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n = X.shape[0]

        # Gradient at output pre activation z2, shape (n, 1).
        dz2 = (prob - y) / n
        dW2 = a1.T @ dz2                     # (n_hidden, 1)
        db2 = np.sum(dz2, axis=0)            # (1,)

        # Backpropagate through the output weights and the tanh nonlinearity.
        da1 = dz2 @ self.W2.T               # (n, n_hidden)
        dz1 = da1 * (1.0 - np.tanh(z1) ** 2)  # derivative of tanh
        dW1 = X.T @ dz1                      # (n_input, n_hidden)
        db1 = np.sum(dz1, axis=0)            # (n_hidden,)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------
    def sgd_step(self, grads: dict[str, np.ndarray], lr: float) -> None:
        """Apply one stochastic gradient descent update in place."""
        self.W1 -= lr * grads["W1"]
        self.b1 -= lr * grads["b1"]
        self.W2 -= lr * grads["W2"]
        self.b2 -= lr * grads["b2"]

    def train_step(self, X: np.ndarray, y: np.ndarray, lr: float) -> float:
        """Run forward, backward and one SGD update; return the loss before update."""
        prob, cache = self.forward(X)
        loss_value = binary_cross_entropy(np.asarray(y, dtype=np.float64).reshape(-1), prob)
        grads = self.backward(y, cache)
        self.sgd_step(grads, lr)
        return loss_value

    def fit(self, X: np.ndarray, y: np.ndarray, lr: float = 0.5, epochs: int = 200) -> list[float]:
        """Full batch gradient descent for a fixed number of epochs.

        Returns the loss recorded at the start of every epoch.
        """
        history: list[float] = []
        for _ in range(epochs):
            history.append(self.train_step(X, y, lr))
        return history
