"""15-state eskf fusing noisy imu measurements with gps position updates."""

import numpy as np

from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.lie import UnitQuaternion


def main() -> None:
    rng = np.random.default_rng(7)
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
        ESKFState(p=[0.1, -0.1, 0.05], v=np.zeros(3), q=UnitQuaternion.identity(), ba=np.zeros(3), bg=np.zeros(3), cov=init_cov),
        noise,
        gravity=gravity,
    )

    r_gps = (0.05**2) * np.eye(3)
    for k in range(600):
        t = k * dt
        a_world = np.array([1.2 * np.cos(0.8 * t), 1.0 * np.sin(1.1 * t), 0.3 * np.cos(0.6 * t)])
        w_body = np.array([0.25 * np.sin(0.9 * t), 0.2 * np.cos(0.7 * t), 0.3])

        a_meas = q_true.inverse().rotate(a_world - gravity) + true_ba + rng.normal(0.0, noise.accel_noise_density / np.sqrt(dt), 3)
        w_meas = w_body + true_bg + rng.normal(0.0, noise.gyro_noise_density / np.sqrt(dt), 3)

        p_true = p_true + v_true * dt + 0.5 * a_world * (dt * dt)
        v_true = v_true + a_world * dt
        q_true = q_true @ UnitQuaternion.from_rotvec(w_body * dt)

        eskf.predict(a_meas, w_meas, dt)
        if k % 10 == 0:
            eskf.update_position(p_true + rng.normal(0.0, 0.05, 3), r_gps)

    att_err = float(np.linalg.norm((eskf.state.q.to_so3().inverse() @ q_true.to_so3()).log()))
    print(f"position error: {np.linalg.norm(eskf.state.p - p_true):.4f} m")
    print(f"attitude error: {np.rad2deg(att_err):.3f} deg")
    print(f"ba error:       {np.linalg.norm(eskf.state.ba - true_ba):.4f} m/s^2")
    print(f"bg error:       {np.linalg.norm(eskf.state.bg - true_bg):.5f} rad/s")


if __name__ == "__main__":
    main()
