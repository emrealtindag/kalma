"""array type aliases and runtime shape/finiteness validators."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from kalma.core.exceptions import DimensionError, NumericalError

ArrayF64 = NDArray[np.float64]


def as_float64(
    x: Any,
    shape: tuple[int, ...] | None = None,
    name: str = "array",
) -> ArrayF64:
    """convert input to contiguous finite float64 ndarray and optionally validate shape."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if not np.all(np.isfinite(arr)):
        raise NumericalError(f"{name} contains non-finite values (nan or inf)")
    if shape is not None and arr.shape != shape:
        raise DimensionError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


def as_vector(x: Any, dim: int | None = None, name: str = "vector") -> ArrayF64:
    """convert input to a 1d finite float64 array and optionally validate length."""
    arr = as_float64(x, name=name)
    if arr.ndim != 1:
        raise DimensionError(f"{name} must be 1d, got {arr.ndim}d with shape {arr.shape}")
    if dim is not None and arr.shape[0] != dim:
        raise DimensionError(f"{name} must have length {dim}, got {arr.shape[0]}")
    return arr


def as_matrix(
    x: Any,
    rows: int | None = None,
    cols: int | None = None,
    square: bool = False,
    name: str = "matrix",
) -> ArrayF64:
    """convert input to a 2d finite float64 array and optionally validate dimensions."""
    arr = as_float64(x, name=name)
    if arr.ndim != 2:
        raise DimensionError(f"{name} must be 2d, got {arr.ndim}d with shape {arr.shape}")
    if rows is not None and arr.shape[0] != rows:
        raise DimensionError(f"{name} must have {rows} rows, got {arr.shape[0]}")
    if cols is not None and arr.shape[1] != cols:
        raise DimensionError(f"{name} must have {cols} cols, got {arr.shape[1]}")
    if square and arr.shape[0] != arr.shape[1]:
        raise DimensionError(f"{name} must be square, got shape {arr.shape}")
    return arr
