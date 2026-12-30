"""export gazebo sdf, ros2 urdf, px4 ulog, mavlink tlog, ply/obj meshes, and offline 3d html replay."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import numpy as np

from kalma.control import LeeGeometricSE3
from kalma.embedded import QuadXMixer
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.flight import Quadrotor6DoF, QuadrotorParams, QuadrotorState, simulate_autonomous_quadrotor
from kalma.lie import SE3, SO3, UnitQuaternion
from kalma.planning import MinimumSnap
from kalma.robotics import DHLink, LinkInertia, SerialManipulator
from kalma.sim import (
    GateSpec,
    ObstacleCylinder,
    build_gazebo_world_sdf,
    export_flight_ulog,
    export_interactive_html,
    export_mavlink_tlog,
    export_point_cloud_ply,
    export_scene_obj,
    manipulator_to_urdf,
    quadrotor_to_urdf,
)


def export_bundle(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = QuadrotorParams()
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)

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
        ]
    )
    traj = MinimumSnap(wps, segment_times=[2.0, 2.0, 2.0, 1.8])
    init_cov = np.diag([*(3 * [0.05]), *(3 * [0.05]), *(3 * [0.02]), *(3 * [0.02]), *(3 * [0.005])])
    eskf = ESKF(
        ESKFState(p=wps[0], v=np.zeros(3), q=UnitQuaternion.identity(), ba=np.zeros(3), bg=np.zeros(3), cov=init_cov),
        IMUNoiseModel.default_mems(),
    )
    log = simulate_autonomous_quadrotor(
        Quadrotor6DoF(params),
        eskf,
        ctrl,
        mixer,
        lambda t: {"p_d": traj.position(t), "v_d": traj.velocity(t), "a_d": traj.acceleration(t)},
        QuadrotorState(p=wps[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0]),
        duration=traj.total_time + 0.4,
        dt=0.01,
        gps_period_steps=5,
        gps_std=0.03,
        rng=np.random.default_rng(11),
    )

    sdf_path = out_dir / "kalma_arena.sdf"
    sdf_path.write_text(build_gazebo_world_sdf(params, gates=gates, obstacles=obstacles), encoding="utf-8")

    quad_urdf = out_dir / "kalma_quad.urdf"
    quad_urdf.write_text(quadrotor_to_urdf(params), encoding="utf-8")

    arm = SerialManipulator(
        [
            DHLink(a=0.0, alpha=np.pi / 2.0, d=0.32),
            DHLink(a=0.40, alpha=0.0, d=0.0),
            DHLink(a=0.30, alpha=0.0, d=0.0),
        ]
    )
    inertias = [
        LinkInertia(mass=1.2, com=[0.0, 0.0, 0.1], inertia=np.diag([0.02, 0.02, 0.01])),
        LinkInertia(mass=1.0, com=[-0.2, 0.0, 0.0], inertia=np.diag([0.01, 0.02, 0.02])),
        LinkInertia(mass=0.7, com=[-0.15, 0.0, 0.0], inertia=np.diag([0.006, 0.01, 0.01])),
    ]
    arm_urdf = out_dir / "kalma_arm.urdf"
    arm_urdf.write_text(manipulator_to_urdf(arm, inertias), encoding="utf-8")

    ulg_path = export_flight_ulog(log, out_dir / "flight_review.ulg", params=params)
    tlog_path = export_mavlink_tlog(log, out_dir / "qgroundcontrol.tlog", stride=2)

    fl = log.flight_log
    cloud_colors = np.column_stack(
        [
            np.linspace(0.2, 0.95, fl.p.shape[0]),
            np.linspace(0.85, 0.35, fl.p.shape[0]),
            np.full(fl.p.shape[0], 0.9),
        ]
    )
    ply_path = export_point_cloud_ply(fl.p, out_dir / "slam_cloud.ply", colors=cloud_colors)
    sample_poses = [SE3.from_rt(fl.rot[k], fl.p[k]) for k in range(0, fl.p.shape[0], 80)]
    obj_path = export_scene_obj(out_dir / "arena_scene.obj", trajectory=fl.p, poses=sample_poses, gates=gates)
    html_path = export_interactive_html(log, out_dir / "flight_replay_3d.html", gates=gates, obstacles=obstacles)

    for artifact in (sdf_path, quad_urdf, arm_urdf, ulg_path, tlog_path, ply_path, obj_path, html_path):
        print(f"wrote {artifact.name:24s} ({artifact.stat().st_size:8d} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="export kalma simulator, autopilot, and 3d scene files")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to persist exported files")
    args = parser.parse_args()
    if args.out_dir is None:
        with tempfile.TemporaryDirectory(prefix="kalma_export_") as tmp:
            export_bundle(Path(tmp))
    else:
        export_bundle(args.out_dir)


if __name__ == "__main__":
    main()
