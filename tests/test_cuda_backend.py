from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nn_integration"))

from cuda_backend import CudaMatmul, default_library_path  # noqa: E402


pytestmark = pytest.mark.skipif(
    not default_library_path().exists(),
    reason="build/cuda_matmul.dll has not been built",
)


@pytest.mark.parametrize(
    ("m", "k", "n"),
    [(2, 3, 2), (31, 33, 17), (37, 65, 19), (64, 64, 64)],
)
def test_custom_cuda_matches_numpy_for_rectangular_shapes(
    m: int, k: int, n: int
) -> None:
    rng = np.random.default_rng(m * 10000 + k * 100 + n)
    left = rng.normal(size=(m, k)).astype(np.float32)
    right = rng.normal(size=(k, n)).astype(np.float32)
    actual = CudaMatmul()(left, right)
    expected = np.matmul(left, right)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-4, atol=2.0e-4)


def test_transposed_views_are_supported() -> None:
    rng = np.random.default_rng(42)
    left_base = rng.normal(size=(19, 37)).astype(np.float32)
    right_base = rng.normal(size=(23, 19)).astype(np.float32)
    left = left_base.T
    right = right_base.T
    assert not left.flags.c_contiguous
    assert not right.flags.c_contiguous
    np.testing.assert_allclose(
        CudaMatmul()(left, right),
        np.matmul(left, right),
        rtol=2.0e-4,
        atol=2.0e-4,
    )


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="inner dimensions"):
        CudaMatmul()(np.zeros((2, 3), np.float32), np.zeros((4, 5), np.float32))

