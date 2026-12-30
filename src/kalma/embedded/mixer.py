"""multirotor control allocation (quad-x mixer)."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_vector


class QuadXMixer:
    """quad-x mixer mapping between 4 motor thrusts and [total_thrust, tx, ty, tz].

    motor layout (flu body frame: x forward, y left, z up):
        f0: front-right (+x, -y), ccw (+yaw)
        f1: rear-left   (-x, +y), ccw (+yaw)
        f2: front-left  (+x, +y), cw  (-yaw)
        f3: rear-right  (-x, -y), cw  (-yaw)
    """

    def __init__(
        self,
        arm_length: float,
        *,
        k_yaw: float = 0.02,
        f_min: float = 0.0,
        f_max: float = 10.0,
    ) -> None:
        if arm_length <= 0.0 or k_yaw <= 0.0:
            raise NumericalError("arm_length and k_yaw must be positive")
        if f_min > f_max:
            raise NumericalError("f_min must be <= f_max")
        self.arm_length = float(arm_length)
        self.k_yaw = float(k_yaw)
        self.f_min = float(f_min)
        self.f_max = float(f_max)

        d = self.arm_length / float(np.sqrt(2.0))
        k = self.k_yaw
        self.alloc_matrix = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-d, d, d, -d],
                [-d, d, -d, d],
                [k, k, -k, -k],
            ],
            dtype=np.float64,
        )
        self.alloc_inv = np.linalg.inv(self.alloc_matrix)

    def mix_forward(self, motor_thrusts: Any) -> tuple[float, ArrayF64]:
        """map (4,) motor thrusts to (total_thrust, moment_3)."""
        f = as_vector(motor_thrusts, dim=4, name="motor_thrusts")
        wrench = self.alloc_matrix @ f
        return float(wrench[0]), wrench[1:].copy()

    def allocate(self, thrust: float, moment: Any) -> ArrayF64:
        """allocate total thrust and body moment to clamped (4,) motor thrusts."""
        m = as_vector(moment, dim=3, name="moment")
        wrench = np.array([float(thrust), m[0], m[1], m[2]], dtype=np.float64)
        motors = self.alloc_inv @ wrench
        return np.clip(motors, self.f_min, self.f_max)


class HexXMixer:
    """hex-x mixer mapping between 6 motor thrusts and [total_thrust, tx, ty, tz].

    motors are placed evenly at 30, 90, 150, 210, 270, 330 deg in the flu body frame
    with alternating ccw/cw yaw reaction torques.
    """

    def __init__(
        self,
        arm_length: float,
        *,
        k_yaw: float = 0.02,
        f_min: float = 0.0,
        f_max: float = 10.0,
    ) -> None:
        if arm_length <= 0.0 or k_yaw <= 0.0:
            raise NumericalError("arm_length and k_yaw must be positive")
        if f_min > f_max:
            raise NumericalError("f_min must be <= f_max")
        self.arm_length = float(arm_length)
        self.k_yaw = float(k_yaw)
        self.f_min = float(f_min)
        self.f_max = float(f_max)

        angles = np.deg2rad(np.array([30.0, 90.0, 150.0, 210.0, 270.0, 330.0], dtype=np.float64))
        xs = self.arm_length * np.cos(angles)
        ys = self.arm_length * np.sin(angles)
        yaw_signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        self.alloc_matrix = np.vstack(
            [
                np.ones(6, dtype=np.float64),
                ys,
                -xs,
                yaw_signs * self.k_yaw,
            ]
        )
        self.alloc_pinv = np.linalg.pinv(self.alloc_matrix)

    def mix_forward(self, motor_thrusts: Any) -> tuple[float, ArrayF64]:
        """map (6,) motor thrusts to (total_thrust, moment_3)."""
        f = as_vector(motor_thrusts, dim=6, name="motor_thrusts")
        wrench = self.alloc_matrix @ f
        return float(wrench[0]), wrench[1:].copy()

    def allocate(self, thrust: float, moment: Any) -> ArrayF64:
        """allocate minimum-norm clamped (6,) motor thrusts for target wrench."""
        m = as_vector(moment, dim=3, name="moment")
        wrench = np.array([float(thrust), m[0], m[1], m[2]], dtype=np.float64)
        motors = self.alloc_pinv @ wrench
        return np.clip(motors, self.f_min, self.f_max)
