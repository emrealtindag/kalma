"""closed-loop autonomous quadrotor simulation (imu + eskf + lee se3 + mixer)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.control.geometric import LeeGeometricSE3
from kalma.core.types import ArrayF64, as_vector
from kalma.embedded.mixer import QuadXMixer
from kalma.estimation.eskf import ESKF
from kalma.flight.quadrotor import Quadrotor6DoF, QuadrotorState
from kalma.flight.simulator import FlightLog
from kalma.lie.so3 import SO3


@dataclass(frozen=True)
class AutonomyLog:
    """telemetry comparing ground-truth vehicle state against eskf estimate."""

    flight_log: FlightLog
    est_p: ArrayF64
    est_v: ArrayF64
    est_ba: ArrayF64
    est_bg: ArrayF64
    motor_thrusts: ArrayF64


def simulate_autonomous_quadrotor(
    vehicle: Quadrotor6DoF,
    eskf: ESKF,
    controller: LeeGeometricSE3,
    mixer: QuadXMixer,
    reference_fn: Callable[[float], dict[str, Any]],
    initial_true_state: QuadrotorState,
    *,
    duration: float,
    dt: float = 0.005,
    gps_period_steps: int = 10,
    gps_std: float = 0.04,
    true_ba: Any = (0.0, 0.0, 0.0),
    true_bg: Any = (0.0, 0.0, 0.0),
    wind_fn: Callable[[float], Any] | None = None,
    rng: np.random.Generator | None = None,
) -> AutonomyLog:
    """run sensor-in-the-loop autonomous flight using eskf estimates for control."""
    gen = rng if rng is not None else np.random.default_rng(0)
    ba = as_vector(true_ba, dim=3, name="true_ba")
    bg = as_vector(true_bg, dim=3, name="true_bg")
    n_steps = int(np.ceil(duration / dt))

    ts = np.empty(n_steps, dtype=np.float64)
    ps = np.empty((n_steps, 3), dtype=np.float64)
    vs = np.empty((n_steps, 3), dtype=np.float64)
    ws = np.empty((n_steps, 3), dtype=np.float64)
    thrusts = np.empty(n_steps, dtype=np.float64)
    moments = np.empty((n_steps, 3), dtype=np.float64)
    rots: list[SO3] = []

    est_p = np.empty((n_steps, 3), dtype=np.float64)
    est_v = np.empty((n_steps, 3), dtype=np.float64)
    est_ba = np.empty((n_steps, 3), dtype=np.float64)
    est_bg = np.empty((n_steps, 3), dtype=np.float64)
    motors_log = np.empty((n_steps, 4), dtype=np.float64)

    state = QuadrotorState(
        initial_true_state.p,
        initial_true_state.v,
        initial_true_state.rot,
        initial_true_state.omega,
    )
    r_gps = (gps_std * gps_std) * np.eye(3, dtype=np.float64)
    accel_sigma = eskf.imu_noise.accel_noise_density / float(np.sqrt(dt))
    gyro_sigma = eskf.imu_noise.gyro_noise_density / float(np.sqrt(dt))
    g_vec = np.array([0.0, 0.0, -vehicle.params.gravity], dtype=np.float64)

    last_w_meas = initial_true_state.omega + bg

    for k in range(n_steps):
        t = k * dt
        ref = reference_fn(t)

        # control computed strictly from eskf estimated state and measured gyro
        s_est = eskf.state
        cmd_thrust, cmd_moment = controller.compute(
            s_est.p,
            s_est.v,
            s_est.q.to_so3(),
            last_w_meas - s_est.bg,
            ref["p_d"],
            v_d=ref.get("v_d", (0.0, 0.0, 0.0)),
            a_d=ref.get("a_d", (0.0, 0.0, 0.0)),
            yaw_d=float(ref.get("yaw_d", 0.0)),
        )
        m_thrusts = mixer.allocate(cmd_thrust, cmd_moment)
        act_thrust, act_moment = mixer.mix_forward(m_thrusts)

        wind = np.zeros(3, dtype=np.float64) if wind_fn is None else as_vector(wind_fn(t), dim=3, name="wind")
        f_thrust = act_thrust * state.rot.as_matrix()[:, 2]
        f_drag = -vehicle.params.drag_coeff * (state.v - wind)
        a_world_true = (f_thrust + f_drag) / vehicle.params.mass + g_vec

        # log current step
        ts[k] = t
        ps[k] = state.p
        vs[k] = state.v
        ws[k] = state.omega
        rots.append(state.rot)
        thrusts[k] = act_thrust
        moments[k] = act_moment
        est_p[k] = s_est.p
        est_v[k] = s_est.v
        est_ba[k] = s_est.ba
        est_bg[k] = s_est.bg
        motors_log[k] = m_thrusts

        # simulate body-frame imu sample from specific force
        a_body_true = state.rot.inverse().act(a_world_true - g_vec)
        a_meas = a_body_true + ba + gen.normal(0.0, accel_sigma, size=3)
        w_meas = state.omega + bg + gen.normal(0.0, gyro_sigma, size=3)
        last_w_meas = w_meas

        state = vehicle.step(state, act_thrust, act_moment, dt, wind=wind)
        eskf.predict(a_meas, w_meas, dt)
        if k % gps_period_steps == 0:
            z_gps = state.p + gen.normal(0.0, gps_std, size=3)
            eskf.update_position(z_gps, r_gps)

    return AutonomyLog(
        flight_log=FlightLog(t=ts, p=ps, v=vs, rot=rots, omega=ws, thrust=thrusts, moment=moments),
        est_p=est_p,
        est_v=est_v,
        est_ba=est_ba,
        est_bg=est_bg,
        motor_thrusts=motors_log,
    )
