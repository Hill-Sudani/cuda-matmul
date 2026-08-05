"""Train MNIST with either NumPy matmul or the custom tiled CUDA kernel."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cuda_backend import CudaMatmul
from evaluation import (
    classification_metrics,
    plot_confusion_matrix,
    plot_training_curves,
)
from mnist import load_mnist
from network import NeuralNetwork


def train(
    network: NeuralNetwork,
    inputs: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> dict[str, list[float]]:
    """Run real shuffled mini-batch training and record each epoch's wall time."""
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if len(inputs) != len(labels) or len(inputs) == 0:
        raise ValueError("inputs and labels must have the same non-zero length.")

    rng = np.random.default_rng(seed)
    history: dict[str, list[float]] = {
        "loss": [],
        "accuracy": [],
        "epoch_seconds": [],
    }
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        shuffled_indices = rng.permutation(len(inputs))
        total_loss = 0.0
        correct_predictions = 0
        for start in range(0, len(inputs), batch_size):
            batch_indices = shuffled_indices[start : start + batch_size]
            batch_inputs = inputs[batch_indices]
            batch_labels = labels[batch_indices]
            probabilities, cache = network.forward(batch_inputs)
            batch_loss = network.loss(probabilities, batch_labels)
            gradients = network.backward(batch_labels, cache)
            network.update(gradients, learning_rate)
            total_loss += batch_loss * len(batch_inputs)
            correct_predictions += int(
                np.sum(np.argmax(probabilities, axis=1) == batch_labels)
            )

        epoch_loss = total_loss / len(inputs)
        epoch_accuracy = correct_predictions / len(inputs)
        epoch_seconds = time.perf_counter() - epoch_started
        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_accuracy)
        history["epoch_seconds"].append(epoch_seconds)
        print(
            f"Epoch {epoch:>2}/{epochs}: loss={epoch_loss:.4f}, "
            f"accuracy={epoch_accuracy:.2%}, time={epoch_seconds:.3f} s"
        )
    return history


def parse_arguments() -> argparse.Namespace:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train the copied MNIST network with NumPy or custom CUDA matmul."
    )
    parser.add_argument("--data-dir", type=Path, default=script_directory / "data")
    parser.add_argument(
        "--output-dir", type=Path, default=script_directory / "artifacts"
    )
    parser.add_argument("--backend", choices=("numpy", "cuda"), default="numpy")
    parser.add_argument("--cuda-library", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def _validate_limit(name: str, value: int | None) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be positive when supplied.")


def main() -> None:
    args = parse_arguments()
    _validate_limit("--limit-train", args.limit_train)
    _validate_limit("--limit-test", args.limit_test)

    backend: CudaMatmul | None = None
    if args.backend == "cuda":
        backend = CudaMatmul(args.cuda_library)
        backend.warm_up()
        print(
            f"Using custom {backend.tile_size}x{backend.tile_size} tiled kernel "
            f"from {backend.library_path}"
        )
    else:
        print("Using NumPy matmul baseline")

    train_inputs, train_labels, test_inputs, test_labels = load_mnist(
        args.data_dir, download=not args.no_download
    )
    if args.limit_train is not None:
        train_inputs = train_inputs[: args.limit_train]
        train_labels = train_labels[: args.limit_train]
    if args.limit_test is not None:
        test_inputs = test_inputs[: args.limit_test]
        test_labels = test_labels[: args.limit_test]
    print(
        f"Loaded {len(train_inputs):,} training and {len(test_inputs):,} "
        "test examples."
    )

    network = NeuralNetwork(
        seed=args.seed,
        matmul=backend,
    )
    history = train(
        network,
        train_inputs,
        train_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    predictions = network.predict(test_inputs)
    overall_accuracy, confusion_matrix, per_class_accuracy = (
        classification_metrics(test_labels, predictions)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    network.save(args.output_dir / "model.npz")
    plot_training_curves(history, args.output_dir / "training_curves.png")
    plot_confusion_matrix(confusion_matrix, args.output_dir / "confusion_matrix.png")

    metrics: dict[str, Any] = {
        "backend": args.backend,
        "architecture": [784, 128, 64, 10],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "training_examples": len(train_inputs),
        "test_examples": len(test_inputs),
        "training_history": history,
        "mean_epoch_seconds": float(np.mean(history["epoch_seconds"])),
        "test_accuracy": overall_accuracy,
        "per_class_accuracy": {
            str(digit): float(accuracy)
            for digit, accuracy in enumerate(per_class_accuracy)
        },
        "confusion_matrix": confusion_matrix.tolist(),
    }
    if backend is not None:
        metrics["cuda_matmul_stats"] = backend.stats.to_dict()
        metrics["cuda_library"] = str(backend.library_path)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"\nTest accuracy: {overall_accuracy:.2%}")
    print(f"Mean epoch time: {metrics['mean_epoch_seconds']:.3f} s")
    print(f"Saved model, metrics, and plots to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

