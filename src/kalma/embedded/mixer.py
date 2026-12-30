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
