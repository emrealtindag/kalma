"""2d special orthogonal group so(2)."""

from __future__ import annotations

from typing import Any, overload

import numpy as np

from kalma.core.exceptions import DimensionError
from kalma.core.numerics import DEFAULT_ATOL, is_rotation_matrix, wrap_to_pi
from kalma.core.types import ArrayF64, as_float64, as_matrix, as_vector


class SO2:
    """element of the 2d rotation group so(2)."""

    __slots__ = ("_mat",)

    def __init__(self, matrix: ArrayF64, *, check: bool = True, atol: float = DEFAULT_ATOL) -> None:
        arr = as_matrix(matrix, rows=2, cols=2, name="SO2.matrix")
        if check and not is_rotation_matrix(arr, atol=atol):
            raise ValueError("matrix is not a valid 2d rotation matrix in so(2)")
        self._mat: ArrayF64 = arr.copy()

    @classmethod
    def identity(cls) -> SO2:
        return cls(np.eye(2, dtype=np.float64), check=False)

    @classmethod
    def from_angle(cls, theta: float) -> SO2:
        c = float(np.cos(theta))
        s = float(np.sin(theta))
        return cls(np.array([[c, -s], [s, c]], dtype=np.float64), check=False)

    @classmethod
    def from_matrix(cls, matrix: Any, *, check: bool = True, atol: float = DEFAULT_ATOL) -> SO2:
        return cls(as_float64(matrix, shape=(2, 2), name="matrix"), check=check, atol=atol)

    @staticmethod
    def hat(theta: float) -> ArrayF64:
        t = float(theta)
        return np.array([[0.0, -t], [t, 0.0]], dtype=np.float64)

    @staticmethod
    def vee(mat: Any, atol: float = DEFAULT_ATOL) -> float:
        m = as_matrix(mat, rows=2, cols=2, name="mat")
        err = float(np.max(np.abs(m + m.T)))
        if err > atol:
            raise ValueError(f"matrix is not skew-symmetric within atol={atol} (err={err})")
        return float(0.5 * (m[1, 0] - m[0, 1]))

    @classmethod
    def exp(cls, theta: float) -> SO2:
        return cls.from_angle(theta)

    def log(self) -> float:
        return float(wrap_to_pi(float(np.arctan2(self._mat[1, 0], self._mat[0, 0]))))

    def angle(self) -> float:
        return self.log()

    def as_matrix(self) -> ArrayF64:
        return self._mat.copy()

    def inverse(self) -> SO2:
        return SO2(self._mat.T, check=False)

    def act(self, v: Any) -> ArrayF64:
        vec = as_vector(v, dim=2, name="v")
        return self._mat @ vec

    @overload
    def __matmul__(self, other: SO2) -> SO2: ...

    @overload
    def __matmul__(self, other: Any) -> ArrayF64: ...

    def __matmul__(self, other: SO2 | Any) -> SO2 | ArrayF64:
        if isinstance(other, SO2):
            return SO2(self._mat @ other._mat, check=False)
        arr = as_float64(other, name="other")
        if arr.ndim == 1 and arr.shape == (2,):
            return self._mat @ arr
        if arr.ndim == 2 and arr.shape[0] == 2:
            return self._mat @ arr
        raise DimensionError(f"cannot apply SO2 to shape {arr.shape}")

    def adjoint(self) -> ArrayF64:
        return np.array([[1.0]], dtype=np.float64)

    @staticmethod
    def left_jacobian(theta: float) -> ArrayF64:
        _ = float(theta)
        return np.array([[1.0]], dtype=np.float64)

    @staticmethod
    def right_jacobian(theta: float) -> ArrayF64:
        _ = float(theta)
        return np.array([[1.0]], dtype=np.float64)

    def boxplus(self, delta: float) -> SO2:
        return self @ SO2.exp(delta)

    def boxminus(self, other: SO2) -> float:
        return (other.inverse() @ self).log()

    def slerp(self, other: SO2, alpha: float) -> SO2:
        delta = (self.inverse() @ other).log()
        return self @ SO2.exp(float(alpha) * delta)

    def __repr__(self) -> str:
        return f"SO2(angle={self.angle():.6f})"
