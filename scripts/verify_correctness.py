"""Human-readable element-by-element checks for the custom CUDA binding."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "nn_integration"))

from cuda_backend import CudaMatmul  # noqa: E402


def main() -> None:
    matmul = CudaMatmul()
    left = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    right = np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float32)
    expected = np.matmul(left, right)
    actual = matmul(left, right)

    print("A =")
    print(left)
    print("\nB =")
    print(right)
    print("\nNumPy A @ B =")
    print(expected)
    print("\nCustom CUDA A @ B =")
    print(actual)
    print("\nElement-by-element comparison:")
    for row in range(actual.shape[0]):
        for column in range(actual.shape[1]):
            print(
                f"  C[{row},{column}]: NumPy={expected[row, column]:.1f}, "
                f"CUDA={actual[row, column]:.1f}"
            )
    np.testing.assert_array_equal(actual, expected)

    # This shape crosses tile boundaries in all dimensions and exercises the
    # zero-padding path for partial 32 x 32 tiles.
    rng = np.random.default_rng(2027)
    random_left = rng.normal(size=(37, 65)).astype(np.float32)
    random_right = rng.normal(size=(65, 19)).astype(np.float32)
    random_actual = matmul(random_left, random_right)
    random_expected = np.matmul(random_left, random_right)
    np.testing.assert_allclose(
        random_actual, random_expected, rtol=2.0e-4, atol=2.0e-4
    )
    maximum_error = float(np.max(np.abs(random_actual - random_expected)))
    print(
        "\nPASS: exact hand-worked matrix and non-tile-aligned random matrix "
        f"match NumPy (random max absolute error {maximum_error:.3e})."
    )


if __name__ == "__main__":
    main()

