"""closed-loop quadrotor flight simulator and flight log container."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.control.geometric import LeeGeometricSE3
from kalma.core.types import ArrayF64
from kalma.flight.quadrotor import Quadrotor6DoF, QuadrotorState
from kalma.lie.so3 import SO3


@dataclass(frozen=True)
class FlightLog:
    t: ArrayF64
    p: ArrayF64
    v: ArrayF64
    rot: list[SO3]
    omega: ArrayF64
    thrust: ArrayF64
    moment: ArrayF64


def simulate_quadrotor(
    vehicle: Quadrotor6DoF,
    controller: LeeGeometricSE3,
    reference_fn: Callable[[float], dict[str, Any]],
    initial_state: QuadrotorState,
    *,
    duration: float,
    dt: float = 0.005,
    wind_fn: Callable[[float], Any] | None = None,
) -> FlightLog:
    """run closed-loop 6-dof quadrotor simulation and record telemetry log."""
    n_steps = int(np.ceil(duration / dt))
    ts = np.empty(n_steps, dtype=np.float64)
    ps = np.empty((n_steps, 3), dtype=np.float64)
    vs = np.empty((n_steps, 3), dtype=np.float64)
    ws = np.empty((n_steps, 3), dtype=np.float64)
    thrusts = np.empty(n_steps, dtype=np.float64)
    moments = np.empty((n_steps, 3), dtype=np.float64)
    rots: list[SO3] = []

    state = QuadrotorState(initial_state.p, initial_state.v, initial_state.rot, initial_state.omega)
    for k in range(n_steps):
        t = k * dt
        ref = reference_fn(t)
        thrust, moment = controller.compute(
            state.p,
            state.v,
            state.rot,
            state.omega,
            ref["p_d"],
            v_d=ref.get("v_d", (0.0, 0.0, 0.0)),
            a_d=ref.get("a_d", (0.0, 0.0, 0.0)),
            yaw_d=float(ref.get("yaw_d", 0.0)),
            omega_d=ref.get("omega_d", (0.0, 0.0, 0.0)),
            alpha_d=ref.get("alpha_d", (0.0, 0.0, 0.0)),
        )
        wind = None if wind_fn is None else wind_fn(t)
        ts[k] = t
        ps[k] = state.p
        vs[k] = state.v
        ws[k] = state.omega
        rots.append(state.rot)
        thrusts[k] = thrust
        moments[k] = moment
        state = vehicle.step(state, thrust, moment, dt, wind=wind)

    return FlightLog(t=ts, p=ps, v=vs, rot=rots, omega=ws, thrust=thrusts, moment=moments)
