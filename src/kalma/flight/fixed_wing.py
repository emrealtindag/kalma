"""6-dof fixed-wing uav aerodynamic dynamics (beard & mclain model, z-up world)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.lie.so3 import SO3


@dataclass(frozen=True)
class FixedWingParams:
    mass: float = 2.0
    inertia: ArrayF64 = field(
        default_factory=lambda: np.diag([0.08, 0.12, 0.18]).astype(np.float64)
    )
    wing_area: float = 0.55
    wingspan: float = 2.2
    chord: float = 0.25
    rho: float = 1.225
    c_l0: float = 0.28
    c_l_alpha: float = 3.45
    c_d0: float = 0.03
    c_d_alpha: float = 0.30
    c_m0: float = -0.02
    c_m_alpha: float = -0.38
    c_m_q: float = -3.6
    c_l_p: float = -0.26
    c_n_r: float = -0.35
    c_l_da: float = 0.08
    c_m_de: float = -0.50
    c_n_dr: float = -0.032
    max_thrust: float = 15.0
    gravity: float = 9.80665

    def __post_init__(self) -> None:
        object.__setattr__(self, "inertia", as_matrix(self.inertia, rows=3, cols=3, name="inertia").copy())


@dataclass
class FixedWingState:
    p: ArrayF64
    v: ArrayF64  # world-frame velocity
    rot: SO3  # body-to-world rotation (flu body, z-up world)
    omega: ArrayF64  # body angular rate [p, q, r]

    def __post_init__(self) -> None:
        self.p = as_vector(self.p, dim=3, name="p").copy()
        self.v = as_vector(self.v, dim=3, name="v").copy()
        self.omega = as_vector(self.omega, dim=3, name="omega").copy()


class FixedWing6DoF:
    """nonlinear 6-dof fixed-wing aircraft model integrated via rk4 on so(3)."""

    def __init__(self, params: FixedWingParams | None = None) -> None:
        self.params = params if params is not None else FixedWingParams()
        self._j = self.params.inertia
        self._j_inv = np.linalg.inv(self._j)

    def _forces_moments(
        self,
        v_world: ArrayF64,
        rot: SO3,
        omega: ArrayF64,
        throttle: float,
        aileron: float,
        elevator: float,
        rudder: float,
        wind: ArrayF64,
    ) -> tuple[ArrayF64, ArrayF64]:
        p = self.params
        v_body = rot.inverse().act(v_world - wind)
        va = float(np.linalg.norm(v_body))
        if va < 1e-3:
            f_aero_body = np.array([throttle * p.max_thrust, 0.0, 0.0], dtype=np.float64)
            return rot.act(f_aero_body) + np.array([0.0, 0.0, -p.mass * p.gravity]), np.zeros(3)

        # flu body: x forward, y left, z up -> positive aoa has negative v_z
        alpha = float(np.arctan2(-v_body[2], v_body[0]))
        qbar = 0.5 * p.rho * va * va

        cl = p.c_l0 + p.c_l_alpha * alpha
        cd = p.c_d0 + p.c_d_alpha * (alpha * alpha)
        lift = qbar * p.wing_area * cl
        drag = qbar * p.wing_area * cd

        ca, sa = np.cos(alpha), np.sin(alpha)
        fx = -drag * ca + lift * sa + throttle * p.max_thrust
        fz = drag * sa + lift * ca
        f_world = rot.act(np.array([fx, 0.0, fz], dtype=np.float64)) + np.array(
            [0.0, 0.0, -p.mass * p.gravity], dtype=np.float64
        )

        # compute moments in standard frd aero convention, then map to flu body (x, -y, -z)
        p_rate, q_rate, r_rate = float(omega[0]), -float(omega[1]), -float(omega[2])
        roll_m_frd = qbar * p.wing_area * p.wingspan * (p.c_l_p * (0.5 * p.wingspan * p_rate / va) + p.c_l_da * aileron)
        pitch_m_frd = qbar * p.wing_area * p.chord * (
            p.c_m0 + p.c_m_alpha * alpha + p.c_m_q * (0.5 * p.chord * q_rate / va) + p.c_m_de * elevator
        )
        yaw_m_frd = qbar * p.wing_area * p.wingspan * (p.c_n_r * (0.5 * p.wingspan * r_rate / va) + p.c_n_dr * rudder)
        return f_world, np.array([roll_m_frd, -pitch_m_frd, -yaw_m_frd], dtype=np.float64)

    def step(
        self,
        state: FixedWingState,
        throttle: float,
        aileron: float,
        elevator: float,
        rudder: float,
        dt: float,
        *,
        wind: Any | None = None,
    ) -> FixedWingState:
        thr = float(np.clip(throttle, 0.0, 1.0))
        da = float(np.clip(aileron, -0.5, 0.5))
        de = float(np.clip(elevator, -0.5, 0.5))
        dr = float(np.clip(rudder, -0.5, 0.5))
        w_vec = np.zeros(3, dtype=np.float64) if wind is None else as_vector(wind, dim=3, name="wind")

        p0, v0, r0, w0 = state.p, state.v, state.rot, state.omega

        def deriv(v: ArrayF64, r: SO3, w: ArrayF64) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
            f_w, m_b = self._forces_moments(v, r, w, thr, da, de, dr, w_vec)
            return v, f_w / self.params.mass, self._j_inv @ (m_b - np.cross(w, self._j @ w))

        kp1, kv1, kw1 = deriv(v0, r0, w0)
        r1 = r0 @ SO3.exp(0.5 * dt * w0)
        w1 = w0 + 0.5 * dt * kw1
        kp2, kv2, kw2 = deriv(v0 + 0.5 * dt * kv1, r1, w1)
        r2 = r0 @ SO3.exp(0.5 * dt * w1)
        w2 = w0 + 0.5 * dt * kw2
        kp3, kv3, kw3 = deriv(v0 + 0.5 * dt * kv2, r2, w2)
        r3 = r0 @ SO3.exp(dt * w2)
        w3 = w0 + dt * kw3
        kp4, kv4, kw4 = deriv(v0 + dt * kv3, r3, w3)

        p_new = p0 + (dt / 6.0) * (kp1 + 2.0 * kp2 + 2.0 * kp3 + kp4)
        v_new = v0 + (dt / 6.0) * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
        w_new = w0 + (dt / 6.0) * (kw1 + 2.0 * kw2 + 2.0 * kw3 + kw4)
        r_new = r0 @ SO3.exp((dt / 6.0) * (w0 + 2.0 * w1 + 2.0 * w2 + w3))
        return FixedWingState(p_new, v_new, r_new, w_new)
