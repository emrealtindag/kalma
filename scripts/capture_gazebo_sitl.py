"""run live gazebo harmonic sitl through 3 racing gates and save dual-cam gif."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalma.control import LeeGeometricSE3
from kalma.embedded import QuadXMixer
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.flight import QuadrotorParams
from kalma.lie import UnitQuaternion
from kalma.planning import MinimumSnap
from kalma.sim import (
    GateSpec,
    ObstacleCylinder,
    compose_gazebo_sitl_gif,
    run_gazebo_sitl,
)


def main() -> None:
    params = QuadrotorParams()
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)
    ctrl = LeeGeometricSE3(
        mass=params.mass,
        inertia=params.inertia,
        kp=[8.0, 8.0, 12.0],
        kv=[4.8, 4.8, 6.4],
        k_r=[3.2, 3.2, 1.4],
        k_w=[0.42, 0.42, 0.25],
        max_thrust=params.max_thrust,
    )

    gates = [
        GateSpec([2.0, 0.45, 1.35], yaw=0.22, width=1.6, height=1.5),
        GateSpec([4.2, -0.45, 1.55], yaw=-0.22, width=1.6, height=1.5),
        GateSpec([6.3, 0.15, 1.30], yaw=0.14, width=1.6, height=1.5),
    ]
    obstacles = [
        ObstacleCylinder((1.0, -1.3), radius=0.24, height=2.2),
        ObstacleCylinder((3.1, 1.5), radius=0.24, height=2.3),
        ObstacleCylinder((5.2, -1.6), radius=0.24, height=2.1),
    ]

    wps = np.array(
        [
            [0.0, 0.0, 1.25],
            [2.0, 0.45, 1.35],
            [4.2, -0.45, 1.55],
            [6.3, 0.15, 1.30],
            [7.5, 0.0, 1.25],
        ],
        dtype=np.float64,
    )
    traj = MinimumSnap(wps, segment_times=[2.0, 2.0, 2.0, 1.8])
    init_cov = np.diag([*(3 * [0.05]), *(3 * [0.05]), *(3 * [0.02]), *(3 * [0.02]), *(3 * [0.005])])
    eskf = ESKF(
        ESKFState(p=wps[0], v=np.zeros(3), q=UnitQuaternion.identity(), ba=np.zeros(3), bg=np.zeros(3), cov=init_cov),
        IMUNoiseModel.default_mems(),
    )

    sitl_log = run_gazebo_sitl(
        params,
        ctrl,
        mixer,
        lambda t: {
            "p_d": traj.position(min(t, traj.total_time)),
            "v_d": traj.velocity(min(t, traj.total_time)),
            "a_d": traj.acceleration(min(t, traj.total_time)),
            "yaw_d": 0.0,
        },
        eskf=eskf,
        gates=gates,
        obstacles=obstacles,
        initial_hover_pos=(0.0, 0.0, 1.25),
        warmup_duration=1.8,
        duration=traj.total_time + 0.6,
        arm_length=0.25,
        k_yaw=0.02,
        motor_constant=8.54858e-06,
        max_rot_velocity=1200.0,
        chase_camera_pose=(-1.8, -3.6, 2.65, 0.0, 0.25, 0.64),
        render_engine="ogre",
        shadows=False,
        real_time_factor=0.6,
        capture_cameras=True,
        capture_fps=8.0,
        wall_timeout=150.0,
        validate_sdf=True,
    )

    ref_pts = np.array([traj.position(min(float(t), traj.total_time)) for t in sitl_log.t])
    track_err = np.linalg.norm(sitl_log.p - ref_pts, axis=1)
    est_err = np.linalg.norm(sitl_log.est_p - sitl_log.p, axis=1)
    track_rmse = float(np.sqrt(np.mean(track_err**2)))
    est_rmse = float(np.sqrt(np.mean(est_err**2)))
    max_x = float(np.max(sitl_log.p[:, 0]))
    print(f"gazebo samples:   {sitl_log.t.shape[0]}")
    print(f"captured frames:  {len(sitl_log.chase_frames)}")
    print(f"max x reached:    {max_x:.3f} m")
    print(f"tracking rmse:    {track_rmse:.4f} m")
    print(f"eskf pos rmse:    {est_rmse:.4f} m")

    assert max_x > 6.0, f"quadrotor did not clear gates (max_x={max_x:.2f} m)"
    assert track_rmse < 0.35, f"gazebo tracking rmse too high ({track_rmse:.3f} m)"
    assert len(sitl_log.chase_frames) >= 25, f"too few camera frames ({len(sitl_log.chase_frames)})"

    out = ROOT / "assets" / "gazebo_harmonic_sitl.gif"
    compose_gazebo_sitl_gif(sitl_log, out, fps=10)
    print(f"saved {out.name} ({out.stat().st_size / 1024.0:.1f} kb)")


if __name__ == "__main__":
    main()
