from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nn_integration"))

from network import NeuralNetwork  # noqa: E402


class RecordingMatmul:
    def __init__(self) -> None:
        self.shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        self.shapes.append((left.shape, right.shape))
        return np.matmul(left, right)


def test_forward_and_backward_route_all_eight_matmuls_through_backend() -> None:
    recorder = RecordingMatmul()
    network = NeuralNetwork(
        input_size=6,
        hidden1_size=5,
        hidden2_size=4,
        output_size=3,
        seed=7,
        matmul=recorder,
    )
    inputs = np.arange(24, dtype=np.float32).reshape(4, 6) / 24
    labels = np.array([0, 1, 2, 1])

    probabilities, cache = network.forward(inputs)
    gradients = network.backward(labels, cache)

    assert probabilities.shape == (4, 3)
    assert len(recorder.shapes) == 8
    assert recorder.shapes[:3] == [
        ((4, 6), (6, 5)),
        ((4, 5), (5, 4)),
        ((4, 4), (4, 3)),
    ]
    assert {name: value.shape for name, value in gradients.items()} == {
        "W1": (6, 5),
        "b1": (1, 5),
        "W2": (5, 4),
        "b2": (1, 4),
        "W3": (4, 3),
        "b3": (1, 3),
    }


def test_injected_numpy_backend_is_numerically_identical_to_default() -> None:
    inputs = np.random.default_rng(9).normal(size=(8, 6)).astype(np.float32)
    labels = np.arange(8) % 3
    baseline = NeuralNetwork(6, 5, 4, 3, seed=11)
    injected = NeuralNetwork(6, 5, 4, 3, seed=11, matmul=np.matmul)

    baseline_probabilities, baseline_cache = baseline.forward(inputs)
    injected_probabilities, injected_cache = injected.forward(inputs)
    np.testing.assert_array_equal(baseline_probabilities, injected_probabilities)
    baseline_gradients = baseline.backward(labels, baseline_cache)
    injected_gradients = injected.backward(labels, injected_cache)
    for name in baseline_gradients:
        np.testing.assert_array_equal(
            baseline_gradients[name], injected_gradients[name]
        )
