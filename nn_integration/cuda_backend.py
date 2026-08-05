"""ctypes bridge from NumPy arrays to this project's custom tiled CUDA kernel."""

from __future__ import annotations

import ctypes
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class MatmulStats:
    calls: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def default_library_path() -> Path:
    """Return the first plausible cuda_matmul DLL location."""
    override = os.environ.get("CUDA_MATMUL_LIBRARY")
    if override:
        return Path(override).expanduser().resolve()

    project_root = Path(__file__).resolve().parents[1]
    candidates = (
        project_root / "build" / "cuda_matmul.dll",
        project_root / "build" / "Release" / "cuda_matmul.dll",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


class CudaMatmul:
    """Callable matrix-multiply backend using ``cuda_matmul_tiled_f32``.

    Arrays cross the PCIe boundary on every call because the surrounding neural
    network remains NumPy-based. This intentionally makes the integration small
    and auditable, but it also exposes transfer/allocation overhead in the real
    training benchmark. A production next step would retain parameters and
    activations on the device across the entire training step.
    """

    def __init__(self, library_path: str | Path | None = None) -> None:
        path = (
            Path(library_path).expanduser().resolve()
            if library_path is not None
            else default_library_path()
        )
        if not path.exists():
            raise FileNotFoundError(
                f"CUDA matmul library was not found at {path}. "
                r"Build it with .\scripts\build.ps1 first."
            )

        self.library_path = path
        self._library = ctypes.CDLL(str(path))
        float_pointer = ctypes.POINTER(ctypes.c_float)
        self._library.cuda_matmul_tiled_f32.argtypes = (
            float_pointer,
            float_pointer,
            float_pointer,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        )
        self._library.cuda_matmul_tiled_f32.restype = ctypes.c_int
        self._library.cuda_matmul_last_error.argtypes = ()
        self._library.cuda_matmul_last_error.restype = ctypes.c_char_p
        self._library.cuda_matmul_tile_size.argtypes = ()
        self._library.cuda_matmul_tile_size.restype = ctypes.c_int
        self.tile_size = int(self._library.cuda_matmul_tile_size())
        self.stats = MatmulStats()

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left_array = np.asarray(left)
        right_array = np.asarray(right)
        if left_array.ndim != 2 or right_array.ndim != 2:
            raise ValueError("CUDA matmul inputs must both be two-dimensional")
        if left_array.shape[1] != right_array.shape[0]:
            raise ValueError(
                "CUDA matmul inner dimensions do not match: "
                f"{left_array.shape} and {right_array.shape}"
            )
        if any(dimension <= 0 for dimension in left_array.shape + right_array.shape):
            raise ValueError("CUDA matmul does not accept empty matrices")

        # Transposed views in backpropagation are not contiguous. Materializing
        # row-major float32 inputs here defines the binding's exact ABI.
        contiguous_left = np.ascontiguousarray(left_array, dtype=np.float32)
        contiguous_right = np.ascontiguousarray(right_array, dtype=np.float32)
        output = np.empty(
            (contiguous_left.shape[0], contiguous_right.shape[1]),
            dtype=np.float32,
            order="C",
        )

        float_pointer = ctypes.POINTER(ctypes.c_float)
        started = time.perf_counter()
        status = self._library.cuda_matmul_tiled_f32(
            contiguous_left.ctypes.data_as(float_pointer),
            contiguous_right.ctypes.data_as(float_pointer),
            output.ctypes.data_as(float_pointer),
            contiguous_left.shape[0],
            contiguous_left.shape[1],
            contiguous_right.shape[1],
        )
        elapsed = time.perf_counter() - started
        self.stats.calls += 1
        self.stats.input_bytes += contiguous_left.nbytes + contiguous_right.nbytes
        self.stats.output_bytes += output.nbytes
        self.stats.wall_seconds += elapsed

        if status != 0:
            raw_error = self._library.cuda_matmul_last_error()
            message = (
                raw_error.decode("utf-8", errors="replace")
                if raw_error
                else f"native status {status}"
            )
            raise RuntimeError(f"custom CUDA matrix multiplication failed: {message}")
        return output

    def warm_up(self) -> None:
        """Pay one-time CUDA context initialization before timed training."""
        identity = np.eye(self.tile_size, dtype=np.float32)
        result = self(identity, identity)
        np.testing.assert_array_equal(result, identity)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = MatmulStats()

