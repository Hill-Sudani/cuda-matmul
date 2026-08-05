"""Fair, same-process real-training comparison of NumPy and custom CUDA matmul."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from cuda_backend import CudaMatmul
from mnist import load_mnist
from network import NeuralNetwork
from train import train


def parse_arguments() -> argparse.Namespace:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Benchmark identical MNIST training with NumPy and custom CUDA."
    )
    parser.add_argument("--data-dir", type=Path, default=script_directory / "data")
    parser.add_argument(
        "--output",
        type=Path,
        default=script_directory.parent / "results" / "nn_training_results.json",
    )
    parser.add_argument("--cuda-library", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="Omit for the full 60,000-example real-training benchmark.",
    )
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def run_backend(
    name: str,
    inputs: np.ndarray,
    labels: np.ndarray,
    args: argparse.Namespace,
    cuda_backend: CudaMatmul | None,
) -> dict[str, Any]:
    print(f"\n=== {name.upper()} TRAINING ===")
    network = NeuralNetwork(seed=args.seed, matmul=cuda_backend)
    started = time.perf_counter()
    history = train(
        network,
        inputs,
        labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    total_seconds = time.perf_counter() - started
    result: dict[str, Any] = {
        "total_seconds": total_seconds,
        "mean_epoch_seconds": float(np.mean(history["epoch_seconds"])),
        "epoch_seconds": history["epoch_seconds"],
        "final_loss": history["loss"][-1],
        "final_training_accuracy": history["accuracy"][-1],
    }
    if cuda_backend is not None:
        result["matmul_stats"] = cuda_backend.stats.to_dict()
        result["library"] = str(cuda_backend.library_path)
    return result


def main() -> None:
    args = parse_arguments()
    for name in ("epochs", "batch_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.limit_train is not None and args.limit_train <= 0:
        raise ValueError("--limit-train must be positive")

    train_inputs, train_labels, _, _ = load_mnist(
        args.data_dir, download=not args.no_download
    )
    if args.limit_train is not None:
        train_inputs = train_inputs[: args.limit_train]
        train_labels = train_labels[: args.limit_train]
    print(f"Benchmarking real training on {len(train_inputs):,} MNIST examples.")

    cuda_backend = CudaMatmul(args.cuda_library)
    cuda_backend.warm_up()
    numpy_result = run_backend(
        "numpy", train_inputs, train_labels, args, cuda_backend=None
    )
    cuda_backend.reset_stats()
    cuda_result = run_backend(
        "custom_cuda", train_inputs, train_labels, args, cuda_backend=cuda_backend
    )
    speedup = numpy_result["mean_epoch_seconds"] / cuda_result["mean_epoch_seconds"]

    # Both runs begin with byte-identical parameters and see the exact same
    # shuffles. A large metric discrepancy would signal a correctness bug.
    loss_difference = abs(numpy_result["final_loss"] - cuda_result["final_loss"])
    accuracy_difference = abs(
        numpy_result["final_training_accuracy"]
        - cuda_result["final_training_accuracy"]
    )
    if loss_difference > 1.0e-3 or accuracy_difference > 1.0e-3:
        raise RuntimeError(
            "NumPy and CUDA training diverged unexpectedly: "
            f"loss difference={loss_difference}, "
            f"accuracy difference={accuracy_difference}"
        )

    report = {
        "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy_version": np.__version__,
        "dataset": "MNIST real training split",
        "training_examples": len(train_inputs),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "numpy": numpy_result,
        "custom_cuda": cuda_result,
        "numpy_seconds_divided_by_cuda_seconds": speedup,
        "interpretation": (
            "custom CUDA speedup" if speedup > 1.0 else "custom CUDA slowdown"
        ),
        "loss_difference": loss_difference,
        "accuracy_difference": accuracy_difference,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\nNumPy mean epoch: {numpy_result['mean_epoch_seconds']:.3f} s\n"
        f"Custom CUDA mean epoch: {cuda_result['mean_epoch_seconds']:.3f} s\n"
        f"NumPy/CUDA ratio: {speedup:.3f}x "
        f"({'speedup' if speedup > 1.0 else 'slowdown'})\n"
        f"Wrote {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
