"""Two-hidden-layer neural network with an injectable matrix-multiply backend.

This file is derived from ``D:\\Documents\\nn-from-scratch\\network.py``. The
original project is not imported or modified. The mathematical architecture and
all non-matmul operations are intentionally unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np


Matmul = Callable[[np.ndarray, np.ndarray], np.ndarray]


class NeuralNetwork:
    """Fully connected 784 -> 128 -> 64 -> 10 MNIST classifier."""

    def __init__(
        self,
        input_size: int = 784,
        hidden1_size: int = 128,
        hidden2_size: int = 64,
        output_size: int = 10,
        *,
        seed: int = 42,
        dtype: np.dtype = np.float32,
        matmul: Matmul | None = None,
    ) -> None:
        sizes = (input_size, hidden1_size, hidden2_size, output_size)
        if any(size <= 0 for size in sizes):
            raise ValueError(f"All layer sizes must be positive; received {sizes}.")

        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.output_size = output_size
        self.dtype = np.dtype(dtype)
        if self.dtype != np.dtype(np.float32) and matmul is not None:
            raise ValueError("the custom CUDA backend supports float32 only")
        self._matmul: Matmul = np.matmul if matmul is None else matmul

        rng = np.random.default_rng(seed)
        self.parameters = {
            "W1": (
                rng.standard_normal((input_size, hidden1_size))
                * np.sqrt(2.0 / input_size)
            ).astype(self.dtype),
            "b1": np.zeros((1, hidden1_size), dtype=self.dtype),
            "W2": (
                rng.standard_normal((hidden1_size, hidden2_size))
                * np.sqrt(2.0 / hidden1_size)
            ).astype(self.dtype),
            "b2": np.zeros((1, hidden2_size), dtype=self.dtype),
            "W3": (
                rng.standard_normal((hidden2_size, output_size))
                * np.sqrt(1.0 / hidden2_size)
            ).astype(self.dtype),
            "b3": np.zeros((1, output_size), dtype=self.dtype),
        }

    @staticmethod
    def _relu(values: np.ndarray) -> np.ndarray:
        return np.maximum(values, 0)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(shifted_logits)
        return exponentials / np.sum(exponentials, axis=1, keepdims=True)

    def forward(
        self, inputs: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run three custom-or-NumPy matmuls and cache the activations."""
        inputs = np.asarray(inputs, dtype=self.dtype)
        if inputs.ndim != 2 or inputs.shape[1] != self.input_size:
            raise ValueError(
                "inputs must have shape "
                f"(batch_size, {self.input_size}); received {inputs.shape}."
            )

        W1, b1 = self.parameters["W1"], self.parameters["b1"]
        W2, b2 = self.parameters["W2"], self.parameters["b2"]
        W3, b3 = self.parameters["W3"], self.parameters["b3"]

        Z1 = self._matmul(inputs, W1) + b1
        A1 = self._relu(Z1)
        Z2 = self._matmul(A1, W2) + b2
        A2 = self._relu(Z2)
        Z3 = self._matmul(A2, W3) + b3
        probabilities = self._softmax(Z3)

        cache = {
            "X": inputs,
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2,
            "Z3": Z3,
            "P": probabilities,
        }
        return probabilities, cache

    def loss(self, probabilities: np.ndarray, labels: np.ndarray) -> float:
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels)
        if probabilities.ndim != 2:
            raise ValueError("probabilities must be a two-dimensional array.")
        if labels.ndim != 1 or len(labels) != len(probabilities):
            raise ValueError(
                "labels must have shape (batch_size,) matching probabilities."
            )
        if np.any((labels < 0) | (labels >= probabilities.shape[1])):
            raise ValueError("labels contain a class index outside the output range.")

        correct_class_probabilities = probabilities[
            np.arange(len(labels)), labels.astype(np.intp)
        ]
        safe_probabilities = np.clip(
            correct_class_probabilities, np.finfo(probabilities.dtype).tiny, 1.0
        )
        return float(-np.mean(np.log(safe_probabilities)))

    def backward(
        self, labels: np.ndarray, cache: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Compute all gradients, including five custom-or-NumPy matmuls."""
        labels = np.asarray(labels)
        probabilities = cache["P"]
        batch_size = len(labels)
        if labels.ndim != 1 or batch_size != len(probabilities):
            raise ValueError(
                "labels must have shape (batch_size,) matching the cached batch."
            )
        if batch_size == 0:
            raise ValueError("Cannot backpropagate through an empty batch.")
        if np.any((labels < 0) | (labels >= self.output_size)):
            raise ValueError("labels contain a class index outside the output range.")

        X, Z1, A1 = cache["X"], cache["Z1"], cache["A1"]
        Z2, A2 = cache["Z2"], cache["A2"]
        W2, W3 = self.parameters["W2"], self.parameters["W3"]

        dZ3 = probabilities.copy()
        dZ3[np.arange(batch_size), labels.astype(np.intp)] -= 1.0
        dZ3 /= batch_size

        dW3 = self._matmul(A2.T, dZ3)
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        dA2 = self._matmul(dZ3, W3.T)
        dZ2 = dA2 * (Z2 > 0)
        dW2 = self._matmul(A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = self._matmul(dZ2, W2.T)
        dZ1 = dA1 * (Z1 > 0)
        dW1 = self._matmul(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3,
        }

    def update(self, gradients: dict[str, np.ndarray], learning_rate: float) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        expected_names = set(self.parameters)
        if set(gradients) != expected_names:
            raise ValueError(
                f"Expected gradients for {sorted(expected_names)}; "
                f"received {sorted(gradients)}."
            )
        for name, parameter in self.parameters.items():
            gradient = gradients[name]
            if gradient.shape != parameter.shape:
                raise ValueError(
                    f"Gradient {name} has shape {gradient.shape}; "
                    f"expected {parameter.shape}."
                )
            parameter -= learning_rate * gradient

    def predict(self, inputs: np.ndarray, *, batch_size: int = 1024) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        inputs = np.asarray(inputs)
        predictions = []
        for start in range(0, len(inputs), batch_size):
            probabilities, _ = self.forward(inputs[start : start + batch_size])
            predictions.append(np.argmax(probabilities, axis=1))
        if not predictions:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(predictions)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            **self.parameters,
            layer_sizes=np.array(
                [
                    self.input_size,
                    self.hidden1_size,
                    self.hidden2_size,
                    self.output_size,
                ],
                dtype=np.int64,
            ),
        )
