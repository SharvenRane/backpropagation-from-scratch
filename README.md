# backpropagation from scratch

A compact multi layer perceptron and the backpropagation algorithm written in
pure NumPy. There is no deep learning framework here. The forward pass, the
backward pass, and the optimiser step are all spelled out so you can read every
line of the math and check it against a numerical gradient.

The network targets a two class problem. Its shape is

```
input -> Linear -> tanh -> Linear -> sigmoid -> probability
```

Training minimises binary cross entropy with plain stochastic gradient descent.

## Why this exists

Most people learn backpropagation by reading about it and then trusting a
library to do it for them. This repo takes the other path. Every derivative in
the backward pass is worked out by hand, and a test confirms those analytic
gradients agree with a finite difference estimate to within a tight tolerance.
If the derivation were wrong, the test would catch it.

## Layout

```
src/mlp.py          the MLP class, sigmoid, and the loss function
tests/              pytest suite (gradient check and training behaviour)
requirements.txt    runtime and test dependencies
```

## Install

```
pip install -r requirements.txt
```

## Quick start

```python
import numpy as np
from src.mlp import MLP

# Toy XOR style cloud that a linear model cannot separate.
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 2))
y = (X[:, 0] * X[:, 1] > 0).astype(float)

model = MLP(n_input=2, n_hidden=8, seed=42)
history = model.fit(X, y, lr=0.5, epochs=300)

print("first loss:", history[0])
print("last loss:", history[-1])
print("accuracy:", float(np.mean(model.predict(X) == y)))
```

## How the gradients work

The output layer pairs a sigmoid with binary cross entropy. That pairing gives
a clean gradient at the output pre activation, namely `(prob - y) / n`. From
there the chain rule walks the gradient back through the second weight matrix,
through the tanh nonlinearity using its derivative `1 - tanh(z)^2`, and finally
into the first weight matrix. All of this lives in `MLP.backward`.

## Tests

Run the suite with pytest:

```
pytest tests/ -q
```

The tests cover two ideas. The first is correctness: a central difference
gradient check compares the analytic gradients of every parameter against a
numerical estimate and requires them to match within `1e-6` absolute tolerance.
The second is behaviour: training on a small XOR cloud has to drive the loss
down well below its starting value, a single SGD step has to reduce the loss
locally, and the fitted model has to classify the cloud accurately. The numbers
you see come from whatever run you execute, so nothing here is hard coded as a
claimed result.
