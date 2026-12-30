"""unit tests for kalma.flight."""

import numpy as np

from kalma.control import LeeGeometricSE3
from kalma.core import is_rotation_matrix
from kalma.embedded import QuadXMixer
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.flight import (
    FixedWing6DoF,
    FixedWingState,
    Quadrotor6DoF,
    QuadrotorParams,
    QuadrotorState,
    simulate_autonomous_quadrotor,
    simulate_quadrotor,
)
from kalma.lie import SO3, UnitQuaternion
from kalma.planning import MinimumSnap


def test_quadrotor_hover_equilibrium() -> None:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    state = QuadrotorState(p=[0.0, 0.0, 1.0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])
    nxt = quad.step(state, thrust=params.mass * params.gravity, moment=[0.0, 0.0, 0.0], dt=0.01)
    assert np.allclose(nxt.p, state.p, atol=1e-12)
    assert np.allclose(nxt.v, np.zeros(3), atol=1e-12)
    assert np.allclose(nxt.rot.as_matrix(), np.eye(3), atol=1e-12)
    assert np.allclose(nxt.omega, np.zeros(3), atol=1e-12)


def test_lee_geometric_recovery_from_178_deg() -> None:
    # test near-inverted 178 deg attitude (avoiding exact 180 deg antipodal equilibrium)
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    ctrl = LeeGeometricSE3(
        mass=params.mass,
        inertia=params.inertia,
        kp=[6.0, 6.0, 8.0],
        kv=[4.0, 4.0, 5.0],
        k_r=[2.5, 2.5, 1.0],
        k_w=[0.35, 0.35, 0.2],
        max_thrust=params.max_thrust,
    )
    init = QuadrotorState(
        p=[0.0, 0.0, 5.0],
        v=[0.0, 0.0, 0.0],
        rot=SO3.from_axis_angle([1.0, 0.0, 0.0], np.deg2rad(178.0)),
        omega=[0.0, 0.0, 0.0],
    )
    log = simulate_quadrotor(
        quad,
        ctrl,
        reference_fn=lambda _: {"p_d": [0.0, 0.0, 5.0]},
        initial_state=init,
        duration=8.0,
        dt=0.004,
    )
    assert all(is_rotation_matrix(r.as_matrix(), atol=1e-10) for r in log.rot[::20])
    att_err = float(np.linalg.norm(log.rot[-1].log()))
    pos_err = float(np.linalg.norm(log.p[-1] - np.array([0.0, 0.0, 5.0])))
    assert att_err < 0.05
    assert pos_err < 0.1


def test_quadrotor_tracks_minimum_snap_under_wind() -> None:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)
    wps = np.array([[0.0, 0.0, 1.0], [2.0, 1.0, 2.0], [4.0, 0.0, 1.5]])
    traj = MinimumSnap(wps, segment_times=[2.5, 2.5])

    init = QuadrotorState(p=wps[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])
    log = simulate_quadrotor(
        quad,
        ctrl,
        reference_fn=lambda t: {
            "p_d": traj.position(t),
            "v_d": traj.velocity(t),
            "a_d": traj.acceleration(t),
        },
        initial_state=init,
        duration=traj.total_time + 1.0,
        dt=0.005,
        wind_fn=lambda _: np.array([0.5, -0.3, 0.0]),
    )
    errors = [float(np.linalg.norm(log.p[k] - traj.position(float(log.t[k])))) for k in range(len(log.t))]
    assert float(np.max(errors)) < 0.35
    assert float(np.linalg.norm(log.p[-1] - wps[-1])) < 0.15


def test_fixed_wing_forward_flight() -> None:
    fw = FixedWing6DoF()
    state = FixedWingState(p=[0.0, 0.0, 50.0], v=[15.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])
    for _ in range(200):
        state = fw.step(state, throttle=0.5, aileron=0.0, elevator=-0.02, rudder=0.0, dt=0.01)
        assert is_rotation_matrix(state.rot.as_matrix(), atol=1e-11)
    assert state.p[0] > 20.0
    assert np.all(np.isfinite(state.v))


def test_autonomous_sensor_in_loop_quadrotor_flight() -> None:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)
    noise = IMUNoiseModel.default_mems()

    wps = np.array([[0.0, 0.0, 1.0], [2.0, 0.8, 1.8], [3.5, 0.0, 1.4]])
    traj = MinimumSnap(wps, segment_times=[2.5, 2.5])
    init_true = QuadrotorState(p=wps[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])
    init_cov = np.diag([*(3 * [0.05]), *(3 * [0.05]), *(3 * [0.02]), *(3 * [0.02]), *(3 * [0.005])])
    eskf = ESKF(
        ESKFState(p=wps[0], v=np.zeros(3), q=UnitQuaternion.identity(), ba=np.zeros(3), bg=np.zeros(3), cov=init_cov),
        noise,
    )

    log = simulate_autonomous_quadrotor(
        quad,
        eskf,
        ctrl,
        mixer,
        lambda t: {"p_d": traj.position(t), "v_d": traj.velocity(t), "a_d": traj.acceleration(t)},
        init_true,
        duration=traj.total_time + 1.0,
        dt=0.005,
        gps_period_steps=10,
        gps_std=0.03,
        true_ba=[0.03, -0.02, 0.01],
        true_bg=[0.004, -0.003, 0.002],
        rng=np.random.default_rng(11),
    )
    track_errs = [float(np.linalg.norm(log.flight_log.p[k] - traj.position(float(log.flight_log.t[k])))) for k in range(len(log.flight_log.t))]
    est_errs = np.linalg.norm(log.est_p - log.flight_log.p, axis=1)
    assert float(np.sqrt(np.mean(np.square(track_errs)))) < 0.15
    assert float(np.sqrt(np.mean(np.square(est_errs)))) < 0.06
    assert np.all((log.motor_thrusts >= 0.0) & (log.motor_thrusts <= params.max_thrust / 4.0))
