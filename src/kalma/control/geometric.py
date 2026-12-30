"""geometric tracking control on se(3) (taeyoung lee et al., ieee cdc 2010)."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.numerics import skew, vee_skew
from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.lie.so3 import SO3

_E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class LeeGeometricSE3:
    """singularity-free geometric position and attitude controller on so(3)/se(3).

    world frame convention: z-up (gravity acts along -e3).
    """

    def __init__(
        self,
        *,
        mass: float = 1.2,
        inertia: Any = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.02)),
        kp: Any = (6.0, 6.0, 8.0),
        kv: Any = (4.0, 4.0, 5.0),
        k_r: Any = (2.5, 2.5, 1.0),
        k_w: Any = (0.35, 0.35, 0.2),
        gravity: float = 9.80665,
        max_thrust: float | None = None,
    ) -> None:
        self.mass = float(mass)
        self.inertia = as_matrix(inertia, rows=3, cols=3, name="inertia").copy()
        self.kp = as_vector(kp, dim=3, name="kp").copy()
        self.kv = as_vector(kv, dim=3, name="kv").copy()
        self.k_r = as_vector(k_r, dim=3, name="k_r").copy()
        self.k_w = as_vector(k_w, dim=3, name="k_w").copy()
        self.gravity = float(gravity)
        self.max_thrust = None if max_thrust is None else float(max_thrust)

    def compute(
        self,
        p: Any,
        v: Any,
        rot: SO3,
        omega: Any,
        p_d: Any,
        *,
        v_d: Any = (0.0, 0.0, 0.0),
        a_d: Any = (0.0, 0.0, 0.0),
        yaw_d: float = 0.0,
        omega_d: Any = (0.0, 0.0, 0.0),
        alpha_d: Any = (0.0, 0.0, 0.0),
    ) -> tuple[float, ArrayF64]:
        """compute total body thrust (n) and torque vector (n*m)."""
        pos = as_vector(p, dim=3, name="p")
        vel = as_vector(v, dim=3, name="v")
        w = as_vector(omega, dim=3, name="omega")
        pd = as_vector(p_d, dim=3, name="p_d")
        vd = as_vector(v_d, dim=3, name="v_d")
        ad = as_vector(a_d, dim=3, name="a_d")
        wd = as_vector(omega_d, dim=3, name="omega_d")
        ald = as_vector(alpha_d, dim=3, name="alpha_d")

        r = rot.as_matrix()
        e_p = pos - pd
        e_v = vel - vd
        f_des = -self.kp * e_p - self.kv * e_v + self.mass * (self.gravity * _E3 + ad)
        f_norm = float(np.linalg.norm(f_des))
        if f_norm < 1e-9:
            b3_d = _E3.copy()
        else:
            b3_d = f_des / f_norm

        thrust = float(np.dot(f_des, r[:, 2]))
        thrust = max(0.0, thrust)
        if self.max_thrust is not None:
            thrust = min(thrust, self.max_thrust)

        b1_c = np.array([np.cos(yaw_d), np.sin(yaw_d), 0.0], dtype=np.float64)
        b2_raw = np.cross(b3_d, b1_c)
        if float(np.linalg.norm(b2_raw)) < 1e-6:
            b1_c = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            b2_raw = np.cross(b3_d, b1_c)
            if float(np.linalg.norm(b2_raw)) < 1e-6:
                b1_c = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                b2_raw = np.cross(b3_d, b1_c)
        b2_d = b2_raw / float(np.linalg.norm(b2_raw))
        b1_d = np.cross(b2_d, b3_d)
        r_d = np.column_stack([b1_d, b2_d, b3_d])

        rt_rd = r.T @ r_d
        e_r = 0.5 * vee_skew(r_d.T @ r - rt_rd)
        e_w = w - rt_rd @ wd
        gyro_term = np.cross(w, self.inertia @ w)
        ff_term = self.inertia @ (skew(w) @ rt_rd @ wd - rt_rd @ ald)
        moment = -self.k_r * e_r - self.k_w * e_w + gyro_term - ff_term
        return thrust, moment
