"""sensor-in-the-loop autonomous quadrotor: imu + 15-state eskf + lee se3 + mixer."""

import numpy as np

from kalma.control import LeeGeometricSE3
from kalma.embedded import QuadXMixer
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.flight import Quadrotor6DoF, QuadrotorParams, QuadrotorState, simulate_autonomous_quadrotor
from kalma.lie import SO3, UnitQuaternion
from kalma.planning import MinimumSnap


def main() -> None:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)
    noise = IMUNoiseModel.default_mems()

    waypoints = np.array([[0.0, 0.0, 1.0], [2.0, 1.0, 2.0], [4.0, 0.0, 1.5]])
    traj = MinimumSnap(waypoints, segment_times=[2.5, 2.5])
    init_true = QuadrotorState(p=waypoints[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])

    init_cov = np.diag([*(3 * [0.05]), *(3 * [0.05]), *(3 * [0.02]), *(3 * [0.02]), *(3 * [0.005])])
    eskf = ESKF(
        ESKFState(p=waypoints[0], v=np.zeros(3), q=UnitQuaternion.identity(), ba=np.zeros(3), bg=np.zeros(3), cov=init_cov),
        noise,
    )

    log = simulate_autonomous_quadrotor(
        quad,
        eskf,
        ctrl,
        mixer,
        lambda t: {
            "p_d": traj.position(t),
            "v_d": traj.velocity(t),
            "a_d": traj.acceleration(t),
        },
        init_true,
        duration=traj.total_time + 1.0,
        dt=0.005,
        gps_period_steps=10,
        gps_std=0.03,
        true_ba=[0.03, -0.02, 0.01],
        true_bg=[0.004, -0.003, 0.002],
        rng=np.random.default_rng(11),
    )

    track_errs = np.array([np.linalg.norm(log.flight_log.p[k] - traj.position(float(log.flight_log.t[k]))) for k in range(len(log.flight_log.t))])
    est_errs = np.linalg.norm(log.est_p - log.flight_log.p, axis=1)
    print(f"tracking rmse:   {np.sqrt(np.mean(track_errs**2)):.4f} m")
    print(f"estimation rmse: {np.sqrt(np.mean(est_errs**2)):.4f} m")
    print(f"final error:     {track_errs[-1]:.4f} m")


if __name__ == "__main__":
    main()
