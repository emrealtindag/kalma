"""3d special euclidean group se(3) with translation-first twist [rho(3), phi(3)]."""

from __future__ import annotations

from typing import Any, overload

import numpy as np

from kalma.core.exceptions import DimensionError, NumericalError
from kalma.core.numerics import (
    DEFAULT_ATOL,
    is_rotation_matrix,
    skew,
    symmetrize,
)
from kalma.core.types import ArrayF64, as_float64, as_matrix, as_vector
from kalma.lie.quaternion import UnitQuaternion
from kalma.lie.so3 import SO3


def _q_matrix(rho: ArrayF64, phi: ArrayF64) -> ArrayF64:
    """barfoot q(rho, phi) coupling block of the se(3) left jacobian."""
    theta = float(np.linalg.norm(phi))
    p = skew(rho)
    k = skew(phi)
    kp = k @ p
    pk = p @ k
    kpk = kp @ k
    k2p = k @ kp
    pk2 = pk @ k
    kpk2 = kpk @ k
    k2pk = k2p @ k

    if theta < 1e-2:
        t2 = theta * theta
        t4 = t2 * t2
        c1 = 1.0 / 6.0 - t2 / 120.0 + t4 / 5040.0
        c2 = 1.0 / 24.0 - t2 / 720.0 + t4 / 40320.0
        c3 = 1.0 / 120.0 - t2 / 2520.0 + t4 / 120960.0
    else:
        t2 = theta * theta
        t3 = t2 * theta
        t4 = t2 * t2
        t5 = t4 * theta
        st = np.sin(theta)
        ct = np.cos(theta)
        c1 = (theta - st) / t3
        c2 = (t2 + 2.0 * ct - 2.0) / (2.0 * t4)
        c3 = (2.0 * theta - 3.0 * st + theta * ct) / (2.0 * t5)

    return (
        0.5 * p
        + c1 * (kp + pk + kpk)
        + c2 * (k2p + pk2 - 3.0 * kpk)
        + c3 * (kpk2 + k2pk)
    )


class SE3:
    """element of the 3d rigid transformation group se(3)."""

    __slots__ = ("_rot", "_t")

    def __init__(self, rotation: SO3, translation: Any) -> None:
        self._rot = rotation
        self._t: ArrayF64 = as_vector(translation, dim=3, name="translation").copy()

    @property
    def rotation(self) -> SO3:
        return self._rot

    @property
    def translation(self) -> ArrayF64:
        return self._t.copy()

    @classmethod
    def identity(cls) -> SE3:
        return cls(SO3.identity(), np.zeros(3, dtype=np.float64))

    @classmethod
    def from_rt(cls, rotation: SO3 | Any, translation: Any, *, check: bool = True) -> SE3:
        rot = rotation if isinstance(rotation, SO3) else SO3.from_matrix(rotation, check=check)
        return cls(rot, translation)

    @classmethod
    def from_quat_trans(cls, q: UnitQuaternion, translation: Any) -> SE3:
        return cls(q.to_so3(), translation)

    @classmethod
    def from_matrix(cls, matrix: Any, *, check: bool = True, atol: float = DEFAULT_ATOL) -> SE3:
        m = as_matrix(matrix, rows=4, cols=4, name="SE3.matrix")
        if check:
            if not is_rotation_matrix(m[:3, :3], atol=atol):
                raise NumericalError("upper-left 3x3 block is not in so(3)")
            if not np.allclose(m[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=atol):
                raise NumericalError("bottom row of se(3) matrix must be [0, 0, 0, 1]")
        return cls(SO3(m[:3, :3], check=False), m[:3, 3])

    def as_matrix(self) -> ArrayF64:
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = self._rot.as_matrix()
        out[:3, 3] = self._t
        return out

    @staticmethod
    def hat(xi: Any) -> ArrayF64:
        vec = as_vector(xi, dim=6, name="xi")
        out = np.zeros((4, 4), dtype=np.float64)
        out[:3, :3] = skew(vec[3:])
        out[:3, 3] = vec[:3]
        return out

    @staticmethod
    def vee(mat: Any, atol: float = DEFAULT_ATOL) -> ArrayF64:
        m = as_matrix(mat, rows=4, cols=4, name="mat")
        if np.max(np.abs(m[3, :])) > atol:
            raise NumericalError("bottom row of se(3) algebra matrix must be zero")
        phi = SO3.vee(m[:3, :3], atol=atol)
        return np.concatenate([m[:3, 3], phi])

    @classmethod
    def exp(cls, xi: Any) -> SE3:
        vec = as_vector(xi, dim=6, name="xi")
        rho = vec[:3]
        phi = vec[3:]
        rot = SO3.exp(phi)
        t = SO3.left_jacobian(phi) @ rho
        return cls(rot, t)

    def log(self) -> ArrayF64:
        phi = self._rot.log()
        rho = SO3.left_jacobian_inv(phi) @ self._t
        return np.concatenate([rho, phi])

    def inverse(self) -> SE3:
        r_inv = self._rot.inverse()
        return SE3(r_inv, -(r_inv @ self._t))

    def act(self, p: Any) -> ArrayF64:
        return self._rot.act(as_vector(p, dim=3, name="p")) + self._t

    @overload
    def __matmul__(self, other: SE3) -> SE3: ...

    @overload
    def __matmul__(self, other: Any) -> ArrayF64: ...

    def __matmul__(self, other: SE3 | Any) -> SE3 | ArrayF64:
        if isinstance(other, SE3):
            return SE3(self._rot @ other._rot, self._rot.act(other._t) + self._t)
        arr = as_float64(other, name="other")
        if arr.ndim == 1 and arr.shape == (3,):
            return self._rot.act(arr) + self._t
        if arr.ndim == 2 and arr.shape[0] == 3:
            return (self._rot.as_matrix() @ arr) + self._t[:, None]
        raise DimensionError(f"cannot apply SE3 to shape {arr.shape}")

    def adjoint(self) -> ArrayF64:
        r = self._rot.as_matrix()
        ad = np.zeros((6, 6), dtype=np.float64)
        ad[:3, :3] = r
        ad[:3, 3:] = skew(self._t) @ r
        ad[3:, 3:] = r
        return ad

    @staticmethod
    def left_jacobian(xi: Any) -> ArrayF64:
        """6x6 left jacobian j_l(xi) of se(3)."""
        vec = as_vector(xi, dim=6, name="xi")
        rho, phi = vec[:3], vec[3:]
        jl = SO3.left_jacobian(phi)
        q = _q_matrix(rho, phi)
        out = np.zeros((6, 6), dtype=np.float64)
        out[:3, :3] = jl
        out[:3, 3:] = q
        out[3:, 3:] = jl
        return out

    @classmethod
    def right_jacobian(cls, xi: Any) -> ArrayF64:
        """6x6 right jacobian j_r(xi) = j_l(-xi) of se(3)."""
        return cls.left_jacobian(-as_vector(xi, dim=6, name="xi"))

    @staticmethod
    def left_jacobian_inv(xi: Any) -> ArrayF64:
        """6x6 inverse left jacobian j_l^{-1}(xi) of se(3)."""
        vec = as_vector(xi, dim=6, name="xi")
        rho, phi = vec[:3], vec[3:]
        jl_inv = SO3.left_jacobian_inv(phi)
        q = _q_matrix(rho, phi)
        out = np.zeros((6, 6), dtype=np.float64)
        out[:3, :3] = jl_inv
        out[:3, 3:] = -(jl_inv @ q @ jl_inv)
        out[3:, 3:] = jl_inv
        return out

    @classmethod
    def right_jacobian_inv(cls, xi: Any) -> ArrayF64:
        """6x6 inverse right jacobian j_r^{-1}(xi) = j_l^{-1}(-xi) of se(3)."""
        return cls.left_jacobian_inv(-as_vector(xi, dim=6, name="xi"))

    def boxplus(self, delta: Any) -> SE3:
        return self @ SE3.exp(delta)

    def boxminus(self, other: SE3) -> ArrayF64:
        return (other.inverse() @ self).log()

    def slerp(self, other: SE3, alpha: float) -> SE3:
        delta = (self.inverse() @ other).log()
        return self @ SE3.exp(float(alpha) * delta)

    def transform_covariance(self, cov: Any) -> ArrayF64:
        p = as_matrix(cov, rows=6, cols=6, name="cov")
        ad = self.adjoint()
        return symmetrize(ad @ p @ ad.T)

    def __repr__(self) -> str:
        t = self._t
        return f"SE3(t=[{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}], rot={self._rot!r})"
