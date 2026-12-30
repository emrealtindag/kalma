"""unit tests for kalma.estimation."""

import numpy as np

from kalma.core import is_spd, wrap_to_pi
from kalma.estimation import (
    EKF,
    ESKF,
    KF,
    UKF,
    ESKFState,
    GaussianState,
    IMUNoiseModel,
    RightIEKF,
    SE3Belief,
)
from kalma.lie import SE3, SO3, UnitQuaternion


def test_kf_constant_velocity_tracking(rng: np.random.Generator) -> None:
    dt = 0.1
    f = np.array([[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    q = 1e-3 * np.eye(4)
    r = 0.25 * np.eye(2)

    kf = KF(GaussianState(np.zeros(4), np.eye(4)))
    x_true = np.array([0.0, 0.0, 1.5, -0.8])
    meas_errs: list[float] = []
    est_errs: list[float] = []

    for step in range(80):
        x_true = f @ x_true
        z = h @ x_true + rng.normal(0.0, 0.5, size=2)
        kf.predict(f, q)
        kf.update(z, h, r)
        assert is_spd(kf.state.cov)
        if step >= 20:
            meas_errs.append(float(np.linalg.norm(z - x_true[:2])))
            est_errs.append(float(np.linalg.norm(kf.state.mean[:2] - x_true[:2])))

    assert np.mean(est_errs) < 0.7 * np.mean(meas_errs)


def test_ekf_and_ukf_range_bearing(rng: np.random.Generator) -> None:
    landmark = np.array([5.0, 4.0])
    dt = 0.1

    def f_fn(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] + x[2] * dt, x[1] + x[3] * dt, x[2], x[3]])

    f_jac = np.array(
        [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )

    def h_fn(x: np.ndarray) -> np.ndarray:
        dx, dy = landmark[0] - x[0], landmark[1] - x[1]
        return np.array([np.hypot(dx, dy), np.arctan2(dy, dx)])

    def h_jac(x: np.ndarray) -> np.ndarray:
        dx, dy = landmark[0] - x[0], landmark[1] - x[1]
        r2 = dx * dx + dy * dy
        r = np.sqrt(r2)
        return np.array([[-dx / r, -dy / r, 0.0, 0.0], [dy / r2, -dx / r2, 0.0, 0.0]])

    def innov_fn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.array([a[0] - b[0], wrap_to_pi(a[1] - b[1])])

    def z_mean_fn(z_pts: np.ndarray, w: np.ndarray) -> np.ndarray:
        r_mean = float(w @ z_pts[:, 0])
        ang_mean = float(np.arctan2(w @ np.sin(z_pts[:, 1]), w @ np.cos(z_pts[:, 1])))
        return np.array([r_mean, ang_mean])

    q = 1e-4 * np.eye(4)
    r = np.diag([0.05**2, 0.02**2])
    init = GaussianState(np.array([0.2, -0.2, 0.8, 0.3]), np.diag([0.5, 0.5, 0.5, 0.5]))
    ekf = EKF(init)
    ukf = UKF(init)

    x_true = np.array([0.0, 0.0, 1.0, 0.4])
    for _ in range(60):
        x_true = f_fn(x_true)
        z = h_fn(x_true) + rng.normal(0.0, [0.05, 0.02])
        ekf.predict(f_fn, f_jac, q)
        ekf.update(z, h_fn, h_jac(ekf.state.mean), r, innovation_fn=innov_fn)
        ukf.predict(f_fn, q)
        ukf.update(z, h_fn, r, innovation_fn=innov_fn, z_mean_fn=z_mean_fn)
        assert is_spd(ekf.state.cov)
        assert is_spd(ukf.state.cov)

    assert np.linalg.norm(ekf.state.mean[:2] - x_true[:2]) < 0.15
    assert np.linalg.norm(ukf.state.mean[:2] - x_true[:2]) < 0.15


def test_eskf_15_state_imu_gps_fusion(rng: np.random.Generator) -> None:
    dt = 0.01
    gravity = np.array([0.0, 0.0, -9.80665])
    true_ba = np.array([0.08, -0.05, 0.04])
    true_bg = np.array([0.01, -0.015, 0.008])
    noise = IMUNoiseModel(
        accel_noise_density=5e-3,
        gyro_noise_density=5e-4,
        accel_random_walk=1e-4,
        gyro_random_walk=1e-5,
    )

    p_true = np.zeros(3)
    v_true = np.zeros(3)
    q_true = UnitQuaternion.identity()

    init_cov = np.diag([*(3 * [0.1]), *(3 * [0.1]), *(3 * [0.05]), *(3 * [0.05]), *(3 * [0.01])])
    eskf = ESKF(
        ESKFState(
            p=np.array([0.1, -0.1, 0.05]),
            v=np.zeros(3),
            q=UnitQuaternion.from_rotvec([0.02, -0.01, 0.01]),
            ba=np.zeros(3),
            bg=np.zeros(3),
            cov=init_cov,
        ),
        noise,
        gravity=gravity,
    )

    r_gps = (0.05**2) * np.eye(3)
    for k in range(600):
        t = k * dt
        # excited 3d maneuver so biases are observable
        a_world = np.array([1.2 * np.cos(0.8 * t), 1.0 * np.sin(1.1 * t), 0.3 * np.cos(0.6 * t)])
        w_body = np.array([0.25 * np.sin(0.9 * t), 0.2 * np.cos(0.7 * t), 0.3])

        a_true_body = q_true.inverse().rotate(a_world - gravity)
        a_meas = a_true_body + true_ba + rng.normal(0.0, noise.accel_noise_density / np.sqrt(dt), size=3)
        w_meas = w_body + true_bg + rng.normal(0.0, noise.gyro_noise_density / np.sqrt(dt), size=3)

        p_true = p_true + v_true * dt + 0.5 * a_world * (dt * dt)
        v_true = v_true + a_world * dt
        q_true = q_true @ UnitQuaternion.from_rotvec(w_body * dt)

        eskf.predict(a_meas, w_meas, dt)
        if k % 10 == 0:
            z_gps = p_true + rng.normal(0.0, 0.05, size=3)
            eskf.update_position(z_gps, r_gps)
        assert is_spd(eskf.state.cov, atol=1e-12)

    assert np.linalg.norm(eskf.state.p - p_true) < 0.08
    att_err = np.linalg.norm((eskf.state.q.to_so3().inverse() @ q_true.to_so3()).log())
    assert att_err < 0.05
    assert np.linalg.norm(eskf.state.ba - true_ba) < 0.08
    assert np.linalg.norm(eskf.state.bg - true_bg) < 0.02


def test_right_iekf_se3_pose_tracking(rng: np.random.Generator) -> None:
    iekf = RightIEKF(SE3Belief(SE3.identity(), 0.2 * np.eye(6)))
    t_true = SE3.identity()
    q_twist = np.diag([*(3 * [1e-4]), *(3 * [2e-5])])
    r_pose = np.diag([*(3 * [4e-3]), *(3 * [1e-3])])
    meas_pos_errs: list[float] = []
    est_pos_errs: list[float] = []

    for step in range(150):
        xi = np.array([0.2, 0.02 * np.sin(0.2 * step), 0.01, 0.01, -0.005, 0.05])
        t_true = t_true @ SE3.exp(xi)
        xi_noisy = xi + rng.multivariate_normal(np.zeros(6), q_twist)
        iekf.predict(xi_noisy, q_twist)
        if step % 5 == 0:
            z = t_true @ SE3.exp(rng.multivariate_normal(np.zeros(6), r_pose))
            iekf.update_pose(z, r_pose)
            if step >= 20:
                meas_pos_errs.append(float(np.linalg.norm(z.translation - t_true.translation)))
                est_pos_errs.append(float(np.linalg.norm(iekf.belief.pose.translation - t_true.translation)))
        assert is_spd(iekf.belief.cov)

    assert np.mean(est_pos_errs) < 0.75 * np.mean(meas_pos_errs)
    err = (t_true.inverse() @ iekf.belief.pose).log()
    assert np.linalg.norm(err[3:]) < 0.06
