"""hamilton unit quaternion [w, x, y, z]."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from kalma.core.exceptions import DimensionError, NumericalError
from kalma.core.numerics import DEFAULT_ATOL, SMALL_ANGLE, is_rotation_matrix
from kalma.core.types import ArrayF64, as_float64, as_matrix, as_vector

if TYPE_CHECKING:
    from kalma.lie.so3 import SO3


class UnitQuaternion:
    """unit quaternion using hamilton convention [w, x, y, z]."""

    __slots__ = ("_q",)

    def __init__(self, wxyz: Any, *, normalize: bool = True, atol: float = DEFAULT_ATOL) -> None:
        arr = as_vector(wxyz, dim=4, name="wxyz").copy()
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            raise NumericalError("quaternion norm cannot be zero")
        if normalize:
            arr /= norm
        elif abs(norm - 1.0) > atol:
            raise NumericalError(f"quaternion is not unit norm within atol={atol} (norm={norm})")
        self._q: ArrayF64 = arr

    @property
    def w(self) -> float:
        return float(self._q[0])

    @property
    def vec(self) -> ArrayF64:
        return self._q[1:].copy()

    @property
    def wxyz(self) -> ArrayF64:
        return self._q.copy()

    @property
    def xyzw(self) -> ArrayF64:
        return np.array([self._q[1], self._q[2], self._q[3], self._q[0]], dtype=np.float64)

    @classmethod
    def identity(cls) -> UnitQuaternion:
        return cls(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), normalize=False)

    @classmethod
    def from_wxyz(
        cls,
        q: Any,
        *,
        normalize: bool = True,
        atol: float = DEFAULT_ATOL,
    ) -> UnitQuaternion:
        return cls(q, normalize=normalize, atol=atol)

    @classmethod
    def from_xyzw(
        cls,
        q: Any,
        *,
        normalize: bool = True,
        atol: float = DEFAULT_ATOL,
    ) -> UnitQuaternion:
        arr = as_vector(q, dim=4, name="xyzw")
        return cls(np.array([arr[3], arr[0], arr[1], arr[2]], dtype=np.float64), normalize=normalize, atol=atol)

    @classmethod
    def from_axis_angle(cls, axis: Any, angle: float) -> UnitQuaternion:
        u = as_vector(axis, dim=3, name="axis")
        norm = float(np.linalg.norm(u))
        if norm == 0.0:
            raise NumericalError("rotation axis cannot be zero")
        u = u / norm
        half = 0.5 * float(angle)
        return cls(
            np.array([np.cos(half), *(np.sin(half) * u)], dtype=np.float64),
            normalize=False,
        )

    @classmethod
    def from_rotvec(cls, phi: Any) -> UnitQuaternion:
        vec = as_vector(phi, dim=3, name="phi")
        theta = float(np.linalg.norm(vec))
        if theta < SMALL_ANGLE:
            t2 = theta * theta
            half_c = 1.0 - t2 / 8.0 + (t2 * t2) / 384.0
            half_s = 0.5 - t2 / 48.0 + (t2 * t2) / 3840.0
            return cls(np.array([half_c, *(half_s * vec)], dtype=np.float64), normalize=True)
        half = 0.5 * theta
        scale = np.sin(half) / theta
        return cls(np.array([np.cos(half), *(scale * vec)], dtype=np.float64), normalize=True)

    @classmethod
    def from_so3(cls, rot: SO3 | Any, *, check: bool = True, atol: float = DEFAULT_ATOL) -> UnitQuaternion:
        """shepperd method conversion from rotation matrix, singularity-free at theta=pi."""
        from kalma.lie.so3 import SO3

        if isinstance(rot, SO3):
            r = rot.as_matrix()
        else:
            r = as_matrix(rot, rows=3, cols=3, name="rot")
            if check and not is_rotation_matrix(r, atol=atol):
                raise NumericalError("matrix is not a valid 3d rotation matrix in so(3)")

        tr = float(r[0, 0] + r[1, 1] + r[2, 2])
        if tr > 0.0:
            s = 2.0 * np.sqrt(tr + 1.0)
            w = 0.25 * s
            x = (r[2, 1] - r[1, 2]) / s
            y = (r[0, 2] - r[2, 0]) / s
            z = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s

        q = np.array([w, x, y, z], dtype=np.float64)
        if q[0] < 0.0:
            q = -q
        return cls(q, normalize=True)

    @classmethod
    def from_euler_zyx(cls, roll: float, pitch: float, yaw: float) -> UnitQuaternion:
        cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
        cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
        cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
        return cls(
            np.array(
                [
                    cr * cp * cy + sr * sp * sy,
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy,
                ],
                dtype=np.float64,
            ),
            normalize=True,
        )

    def normalized(self) -> UnitQuaternion:
        return UnitQuaternion(self._q, normalize=True)

    def conjugate(self) -> UnitQuaternion:
        return UnitQuaternion(
            np.array([self._q[0], -self._q[1], -self._q[2], -self._q[3]], dtype=np.float64),
            normalize=False,
        )

    def inverse(self) -> UnitQuaternion:
        return self.conjugate()

    def rotate(self, v: Any) -> ArrayF64:
        vec = as_vector(v, dim=3, name="v")
        u = self._q[1:]
        uv = np.cross(u, vec)
        return vec + 2.0 * (self._q[0] * uv + np.cross(u, uv))

    @overload
    def __matmul__(self, other: UnitQuaternion) -> UnitQuaternion: ...

    @overload
    def __matmul__(self, other: Any) -> ArrayF64: ...

    def __matmul__(self, other: UnitQuaternion | Any) -> UnitQuaternion | ArrayF64:
        if isinstance(other, UnitQuaternion):
            w1, x1, y1, z1 = self._q
            w2, x2, y2, z2 = other._q
            out = np.array(
                [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ],
                dtype=np.float64,
            )
            return UnitQuaternion(out, normalize=True)
        arr = as_float64(other, name="other")
        if arr.ndim == 1 and arr.shape == (3,):
            return self.rotate(arr)
        raise DimensionError(f"cannot multiply UnitQuaternion with shape {arr.shape}")

    def to_so3(self) -> SO3:
        from kalma.lie.so3 import SO3

        w, x, y, z = self._q
        rot = np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        return SO3(rot, check=False)

    def to_rotvec(self) -> ArrayF64:
        q = self._q if self._q[0] >= 0.0 else -self._q
        w = float(q[0])
        v = q[1:]
        n = float(np.linalg.norm(v))
        if n < SMALL_ANGLE:
            return (2.0 / w) * v
        theta = 2.0 * float(np.arctan2(n, w))
        return (theta / n) * v

    def to_euler_zyx(self) -> tuple[float, float, float]:
        w, x, y, z = self._q
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = float(np.arctan2(sinr_cosp, cosr_cosp))

        sinp = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        pitch = float(np.arcsin(sinp))

        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = float(np.arctan2(siny_cosp, cosy_cosp))
        return roll, pitch, yaw

    def slerp(self, other: UnitQuaternion, alpha: float) -> UnitQuaternion:
        t = float(alpha)
        q0 = self._q
        q1 = other._q
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        if dot > 1.0 - 1e-8:
            return UnitQuaternion((1.0 - t) * q0 + t * q1, normalize=True)
        theta_0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
        sin_theta_0 = float(np.sin(theta_0))
        s0 = float(np.sin((1.0 - t) * theta_0)) / sin_theta_0
        s1 = float(np.sin(t * theta_0)) / sin_theta_0
        return UnitQuaternion(s0 * q0 + s1 * q1, normalize=True)

    def __repr__(self) -> str:
        w, x, y, z = self._q
        return f"UnitQuaternion(w={w:.5f}, x={x:.5f}, y={y:.5f}, z={z:.5f})"
