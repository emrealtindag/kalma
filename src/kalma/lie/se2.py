"""2d special euclidean group se(2) with translation-first twist [rho_x, rho_y, theta]."""

from __future__ import annotations

from typing import Any, overload

import numpy as np

from kalma.core.exceptions import DimensionError
from kalma.core.numerics import DEFAULT_ATOL, is_rotation_matrix, symmetrize
from kalma.core.types import ArrayF64, as_float64, as_matrix, as_vector
from kalma.lie.so2 import SO2

_J2 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)


_TAYLOR_ANGLE = 1e-3


def _v_matrix(theta: float) -> ArrayF64:
    if abs(theta) < _TAYLOR_ANGLE:
        t2 = theta * theta
        t3 = t2 * theta
        t4 = t2 * t2
        t5 = t4 * theta
        a = 1.0 - t2 / 6.0 + t4 / 120.0
        b = 0.5 * theta - t3 / 24.0 + t5 / 720.0
    else:
        a = np.sin(theta) / theta
        b = (1.0 - np.cos(theta)) / theta
    return a * np.eye(2, dtype=np.float64) + b * _J2


def _v_matrix_inv(theta: float) -> ArrayF64:
    if abs(theta) < _TAYLOR_ANGLE:
        t2 = theta * theta
        t4 = t2 * t2
        c = 1.0 - t2 / 12.0 - t4 / 720.0
    else:
        half = 0.5 * theta
        c = half * np.sin(theta) / (1.0 - np.cos(theta))
    return c * np.eye(2, dtype=np.float64) - 0.5 * theta * _J2


class SE2:
    """element of the 2d rigid transformation group se(2)."""

    __slots__ = ("_rot", "_t")

    def __init__(self, rotation: SO2, translation: Any) -> None:
        self._rot = rotation
        self._t: ArrayF64 = as_vector(translation, dim=2, name="translation").copy()

    @property
    def rotation(self) -> SO2:
        return self._rot

    @property
    def translation(self) -> ArrayF64:
        return self._t.copy()

    @classmethod
    def identity(cls) -> SE2:
        return cls(SO2.identity(), np.zeros(2, dtype=np.float64))

    @classmethod
    def from_xy_theta(cls, x: float, y: float, theta: float) -> SE2:
        return cls(SO2.from_angle(theta), np.array([x, y], dtype=np.float64))

    @classmethod
    def from_matrix(cls, matrix: Any, *, check: bool = True, atol: float = DEFAULT_ATOL) -> SE2:
        m = as_matrix(matrix, rows=3, cols=3, name="SE2.matrix")
        if check:
            if not is_rotation_matrix(m[:2, :2], atol=atol):
                raise ValueError("upper-left 2x2 block is not in so(2)")
            if not np.allclose(m[2, :], np.array([0.0, 0.0, 1.0]), atol=atol):
                raise ValueError("bottom row of se(2) matrix must be [0, 0, 1]")
        return cls(SO2(m[:2, :2], check=False), m[:2, 2])

    def as_matrix(self) -> ArrayF64:
        out = np.eye(3, dtype=np.float64)
        out[:2, :2] = self._rot.as_matrix()
        out[:2, 2] = self._t
        return out

    @staticmethod
    def hat(xi: Any) -> ArrayF64:
        vec = as_vector(xi, dim=3, name="xi")
        rx, ry, theta = vec[0], vec[1], vec[2]
        return np.array(
            [
                [0.0, -theta, rx],
                [theta, 0.0, ry],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def vee(mat: Any, atol: float = DEFAULT_ATOL) -> ArrayF64:
        m = as_matrix(mat, rows=3, cols=3, name="mat")
        if np.max(np.abs(m[2, :])) > atol:
            raise ValueError("bottom row of se(2) algebra matrix must be zero")
        theta = SO2.vee(m[:2, :2], atol=atol)
        return np.array([m[0, 2], m[1, 2], theta], dtype=np.float64)

    @classmethod
    def exp(cls, xi: Any) -> SE2:
        vec = as_vector(xi, dim=3, name="xi")
        rho = vec[:2]
        theta = float(vec[2])
        rot = SO2.exp(theta)
        t = _v_matrix(theta) @ rho
        return cls(rot, t)

    def log(self) -> ArrayF64:
        theta = self._rot.log()
        rho = _v_matrix_inv(theta) @ self._t
        return np.array([rho[0], rho[1], theta], dtype=np.float64)

    def inverse(self) -> SE2:
        r_inv = self._rot.inverse()
        return SE2(r_inv, -(r_inv @ self._t))

    def act(self, p: Any) -> ArrayF64:
        pt = as_vector(p, dim=2, name="p")
        return self._rot.act(pt) + self._t

    @overload
    def __matmul__(self, other: SE2) -> SE2: ...

    @overload
    def __matmul__(self, other: Any) -> ArrayF64: ...

    def __matmul__(self, other: SE2 | Any) -> SE2 | ArrayF64:
        if isinstance(other, SE2):
            return SE2(self._rot @ other._rot, self._rot.act(other._t) + self._t)
        arr = as_float64(other, name="other")
        if arr.ndim == 1 and arr.shape == (2,):
            return self._rot.act(arr) + self._t
        if arr.ndim == 2 and arr.shape[0] == 2:
            return (self._rot.as_matrix() @ arr) + self._t[:, None]
        raise DimensionError(f"cannot apply SE2 to shape {arr.shape}")

    def adjoint(self) -> ArrayF64:
        ad = np.eye(3, dtype=np.float64)
        ad[:2, :2] = self._rot.as_matrix()
        ad[0, 2] = self._t[1]
        ad[1, 2] = -self._t[0]
        return ad

    def boxplus(self, delta: Any) -> SE2:
        return self @ SE2.exp(delta)

    def boxminus(self, other: SE2) -> ArrayF64:
        return (other.inverse() @ self).log()

    def slerp(self, other: SE2, alpha: float) -> SE2:
        delta = (self.inverse() @ other).log()
        return self @ SE2.exp(float(alpha) * delta)

    def transform_covariance(self, cov: Any) -> ArrayF64:
        p = as_matrix(cov, rows=3, cols=3, name="cov")
        ad = self.adjoint()
        return symmetrize(ad @ p @ ad.T)

    def __repr__(self) -> str:
        return f"SE2(x={self._t[0]:.4f}, y={self._t[1]:.4f}, theta={self._rot.angle():.4f})"
