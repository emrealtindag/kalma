"""6-dof quadrotor tracking a minimum-snap trajectory with lee se(3) control under wind."""

import numpy as np

from kalma.control import LeeGeometricSE3
from kalma.flight import Quadrotor6DoF, QuadrotorParams, QuadrotorState, simulate_quadrotor
from kalma.lie import SO3
from kalma.planning import MinimumSnap


def main() -> None:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)

    waypoints = np.array(
        [
            [0.0, 0.0, 1.0],
            [2.0, 1.5, 2.2],
            [4.0, 0.0, 1.8],
            [2.0, -1.5, 1.2],
            [0.0, 0.0, 1.0],
        ]
    )
    traj = MinimumSnap(waypoints, segment_times=[2.5, 2.5, 2.5, 2.5])
    init = QuadrotorState(p=waypoints[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])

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
        wind_fn=lambda t: np.array([0.5, -0.3 * np.sin(0.5 * t), 0.0]),
    )
    errs = np.array([np.linalg.norm(log.p[k] - traj.position(float(log.t[k]))) for k in range(len(log.t))])
    print(f"tracking rmse: {np.sqrt(np.mean(errs**2)):.4f} m")
    print(f"max error:     {np.max(errs):.4f} m")
    print(f"final error:   {errs[-1]:.4f} m")


if __name__ == "__main__":
    main()
