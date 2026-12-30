"""3d special orthogonal group so(3) with small-angle and pi-neighborhood guards."""

from __future__ import annotations

from typing import Any, overload

import numpy as np

from kalma.core.exceptions import DimensionError, NumericalError
from kalma.core.numerics import (
    DEFAULT_ATOL,
    is_rotation_matrix,
    skew,
    symmetrize,
    vee_skew,
)
from kalma.core.types import ArrayF64, as_float64, as_matrix, as_vector
from kalma.lie.quaternion import UnitQuaternion


_TAYLOR_ANGLE = 1e-3


class SO3:
    """element of the 3d rotation group so(3)."""

    __slots__ = ("_mat",)

    def __init__(self, matrix: ArrayF64, *, check: bool = True, atol: float = DEFAULT_ATOL) -> None:
        arr = as_matrix(matrix, rows=3, cols=3, name="SO3.matrix")
        if check and not is_rotation_matrix(arr, atol=atol):
            raise NumericalError("matrix is not a valid 3d rotation matrix in so(3)")
        self._mat: ArrayF64 = arr.copy()

    @classmethod
    def identity(cls) -> SO3:
        return cls(np.eye(3, dtype=np.float64), check=False)

    @classmethod
    def from_matrix(cls, matrix: Any, *, check: bool = True, atol: float = DEFAULT_ATOL) -> SO3:
        return cls(as_float64(matrix, shape=(3, 3), name="matrix"), check=check, atol=atol)

    @classmethod
    def from_quaternion(cls, q: UnitQuaternion) -> SO3:
        return q.to_so3()

    @classmethod
    def from_axis_angle(cls, axis: Any, angle: float) -> SO3:
        u = as_vector(axis, dim=3, name="axis")
        norm = float(np.linalg.norm(u))
        if norm == 0.0:
            raise NumericalError("rotation axis cannot be zero")
        return cls.exp((float(angle) / norm) * u)

    @classmethod
    def from_euler_zyx(cls, roll: float, pitch: float, yaw: float) -> SO3:
        return UnitQuaternion.from_euler_zyx(roll, pitch, yaw).to_so3()

    @staticmethod
    def hat(phi: Any) -> ArrayF64:
        return skew(phi)

    @staticmethod
    def vee(mat: Any, atol: float = DEFAULT_ATOL) -> ArrayF64:
        return vee_skew(mat, atol=atol)

    @classmethod
    def exp(cls, phi: Any) -> SO3:
        """rodrigues exponential map with taylor expansion for small angles."""
        vec = as_vector(phi, dim=3, name="phi")
        theta = float(np.linalg.norm(vec))
        k = skew(vec)
        if theta < _TAYLOR_ANGLE:
            t2 = theta * theta
            t4 = t2 * t2
            a = 1.0 - t2 / 6.0 + t4 / 120.0
            b = 0.5 - t2 / 24.0 + t4 / 720.0
        else:
            t2 = theta * theta
            a = np.sin(theta) / theta
            b = (1.0 - np.cos(theta)) / t2
        rot = np.eye(3, dtype=np.float64) + a * k + b * (k @ k)
        return cls(rot, check=False)

    def log(self) -> ArrayF64:
        """logarithm map with small-angle taylor and pi-neighborhood quaternion fallback."""
        r = self._mat
        v = vee_skew(r - r.T, atol=1e-6)
        sin_term = float(np.linalg.norm(v))
        cos_term = float(np.trace(r) - 1.0)
        theta = float(np.arctan2(sin_term, cos_term))
        if theta < _TAYLOR_ANGLE:
            t2 = theta * theta
            c = 0.5 + t2 / 12.0 + 7.0 * t2 * t2 / 720.0
            return c * v
        if np.pi - theta < 1e-4:
            return UnitQuaternion.from_so3(self, check=False).to_rotvec()
        c = 0.5 * theta / np.sin(theta)
        return c * v

    def to_quaternion(self) -> UnitQuaternion:
        return UnitQuaternion.from_so3(self, check=False)

    def to_euler_zyx(self) -> tuple[float, float, float]:
        return self.to_quaternion().to_euler_zyx()

    def as_matrix(self) -> ArrayF64:
        return self._mat.copy()

    def inverse(self) -> SO3:
        return SO3(self._mat.T, check=False)

    def act(self, v: Any) -> ArrayF64:
        return self._mat @ as_vector(v, dim=3, name="v")

    @overload
    def __matmul__(self, other: SO3) -> SO3: ...

    @overload
    def __matmul__(self, other: Any) -> ArrayF64: ...

    def __matmul__(self, other: SO3 | Any) -> SO3 | ArrayF64:
        if isinstance(other, SO3):
            return SO3(self._mat @ other._mat, check=False)
        arr = as_float64(other, name="other")
        if arr.ndim == 1 and arr.shape == (3,):
            return self._mat @ arr
        if arr.ndim == 2 and arr.shape[0] == 3:
            return self._mat @ arr
        raise DimensionError(f"cannot apply SO3 to shape {arr.shape}")

    def adjoint(self) -> ArrayF64:
        return self._mat.copy()

    @staticmethod
    def left_jacobian(phi: Any) -> ArrayF64:
        """left jacobian j_l(phi) of so(3)."""
        vec = as_vector(phi, dim=3, name="phi")
        theta = float(np.linalg.norm(vec))
        k = skew(vec)
        if theta < _TAYLOR_ANGLE:
            t2 = theta * theta
            t4 = t2 * t2
            c1 = 0.5 - t2 / 24.0 + t4 / 720.0
            c2 = 1.0 / 6.0 - t2 / 120.0 + t4 / 5040.0
        else:
            t2 = theta * theta
            c1 = (1.0 - np.cos(theta)) / t2
            c2 = (theta - np.sin(theta)) / (t2 * theta)
        return np.eye(3, dtype=np.float64) + c1 * k + c2 * (k @ k)

    @classmethod
    def right_jacobian(cls, phi: Any) -> ArrayF64:
        """right jacobian j_r(phi) = j_l(-phi) of so(3)."""
        return cls.left_jacobian(-as_vector(phi, dim=3, name="phi"))

    @staticmethod
    def left_jacobian_inv(phi: Any) -> ArrayF64:
        """inverse left jacobian j_l^{-1}(phi) of so(3)."""
        vec = as_vector(phi, dim=3, name="phi")
        theta = float(np.linalg.norm(vec))
        k = skew(vec)
        if theta < _TAYLOR_ANGLE:
            t2 = theta * theta
            c = 1.0 / 12.0 + t2 / 720.0 + (t2 * t2) / 30240.0
        else:
            half = 0.5 * theta
            if abs(np.pi - theta) < 1e-8:
                c = 1.0 / (theta * theta)
            else:
                c = 1.0 / (theta * theta) - 0.5 / (theta * np.tan(half))
        return np.eye(3, dtype=np.float64) - 0.5 * k + c * (k @ k)

    @classmethod
    def right_jacobian_inv(cls, phi: Any) -> ArrayF64:
        """inverse right jacobian j_r^{-1}(phi) = j_l^{-1}(-phi) of so(3)."""
        return cls.left_jacobian_inv(-as_vector(phi, dim=3, name="phi"))

    def boxplus(self, delta: Any) -> SO3:
        return self @ SO3.exp(delta)

    def boxminus(self, other: SO3) -> ArrayF64:
        return (other.inverse() @ self).log()

    def slerp(self, other: SO3, alpha: float) -> SO3:
        delta = (self.inverse() @ other).log()
        return self @ SO3.exp(float(alpha) * delta)

    def transform_covariance(self, cov: Any) -> ArrayF64:
        p = as_matrix(cov, rows=3, cols=3, name="cov")
        ad = self._mat
        return symmetrize(ad @ p @ ad.T)

    def __repr__(self) -> str:
        r, p, y = self.to_euler_zyx()
        return f"SO3(roll={r:.4f}, pitch={p:.4f}, yaw={y:.4f})"
