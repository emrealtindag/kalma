"""6-dof nonlinear quadrotor dynamics integrated with rk4 on so(3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.lie.so3 import SO3

_E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


@dataclass(frozen=True)
class QuadrotorParams:
    mass: float = 1.2
    inertia: ArrayF64 = field(
        default_factory=lambda: np.diag([0.01, 0.01, 0.02]).astype(np.float64)
    )
    drag_coeff: float = 0.05
    max_thrust: float = 30.0
    max_moment: ArrayF64 = field(
        default_factory=lambda: np.array([1.0, 1.0, 0.5], dtype=np.float64)
    )
    gravity: float = 9.80665

    def __post_init__(self) -> None:
        object.__setattr__(self, "inertia", as_matrix(self.inertia, rows=3, cols=3, name="inertia").copy())
        object.__setattr__(self, "max_moment", as_vector(self.max_moment, dim=3, name="max_moment").copy())


@dataclass
class QuadrotorState:
    p: ArrayF64
    v: ArrayF64
    rot: SO3
    omega: ArrayF64

    def __post_init__(self) -> None:
        self.p = as_vector(self.p, dim=3, name="p").copy()
        self.v = as_vector(self.v, dim=3, name="v").copy()
        self.omega = as_vector(self.omega, dim=3, name="omega").copy()


class Quadrotor6DoF:
    """nonlinear 6-dof rigid-body quadrotor model (z-up world frame)."""

    def __init__(self, params: QuadrotorParams | None = None) -> None:
        self.params = params if params is not None else QuadrotorParams()
        self._j = self.params.inertia
        self._j_inv = np.linalg.inv(self._j)

    def _deriv(
        self,
        v: ArrayF64,
        rot: SO3,
        omega: ArrayF64,
        thrust: float,
        moment: ArrayF64,
        wind: ArrayF64,
    ) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
        p = self.params
        f_thrust = thrust * rot.as_matrix()[:, 2]
        f_drag = -p.drag_coeff * (v - wind)
        f_grav = np.array([0.0, 0.0, -p.mass * p.gravity], dtype=np.float64)
        a = (f_thrust + f_drag + f_grav) / p.mass
        omega_dot = self._j_inv @ (moment - np.cross(omega, self._j @ omega))
        return v, a, omega_dot

    def step(
        self,
        state: QuadrotorState,
        thrust: float,
        moment: Any,
        dt: float,
        *,
        wind: Any | None = None,
    ) -> QuadrotorState:
        """advance 6-dof state by dt using rk4 with exponential-map rotation updates."""
        p_cfg = self.params
        f = float(np.clip(thrust, 0.0, p_cfg.max_thrust))
        m = np.clip(as_vector(moment, dim=3, name="moment"), -p_cfg.max_moment, p_cfg.max_moment)
        w_vec = np.zeros(3, dtype=np.float64) if wind is None else as_vector(wind, dim=3, name="wind")

        p0, v0, r0, w0 = state.p, state.v, state.rot, state.omega

        kp1, kv1, kw1 = self._deriv(v0, r0, w0, f, m, w_vec)
        r1 = r0 @ SO3.exp(0.5 * dt * w0)
        w1 = w0 + 0.5 * dt * kw1
        kp2, kv2, kw2 = self._deriv(v0 + 0.5 * dt * kv1, r1, w1, f, m, w_vec)
        r2 = r0 @ SO3.exp(0.5 * dt * w1)
        w2 = w0 + 0.5 * dt * kw2
        kp3, kv3, kw3 = self._deriv(v0 + 0.5 * dt * kv2, r2, w2, f, m, w_vec)
        r3 = r0 @ SO3.exp(dt * w2)
        w3 = w0 + dt * kw3
        kp4, kv4, kw4 = self._deriv(v0 + dt * kv3, r3, w3, f, m, w_vec)

        p_new = p0 + (dt / 6.0) * (kp1 + 2.0 * kp2 + 2.0 * kp3 + kp4)
        v_new = v0 + (dt / 6.0) * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
        w_new = w0 + (dt / 6.0) * (kw1 + 2.0 * kw2 + 2.0 * kw3 + kw4)
        w_avg = (1.0 / 6.0) * (w0 + 2.0 * w1 + 2.0 * w2 + w3)
        r_new = r0 @ SO3.exp(dt * w_avg)
        return QuadrotorState(p_new, v_new, r_new, w_new)
