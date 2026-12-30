"""tests for kalma.sim urdf/sdf generators, autopilot exporters, and 3d fpv renderer."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
import pytest

from kalma.control import LeeGeometricSE3
from kalma.core.exceptions import NumericalError
from kalma.embedded import QuadXMixer, parse_ulog
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.flight import (
    Quadrotor6DoF,
    QuadrotorParams,
    QuadrotorState,
    simulate_autonomous_quadrotor,
)
from kalma.lie import SE3, SO3, UnitQuaternion
from kalma.planning import MinimumSnap
from kalma.robotics import DHLink, LinkInertia, SerialManipulator
from kalma.sim import (
    MAVLINK_CRC_EXTRA,
    GateSpec,
    ObstacleCylinder,
    build_gazebo_world_sdf,
    export_flight_ulog,
    export_interactive_html,
    export_mavlink_tlog,
    export_point_cloud_ply,
    export_scene_obj,
    manipulator_to_urdf,
    motor_thrusts_to_speeds,
    parse_mavlink_tlog,
    quadrotor_to_sdf,
    quadrotor_to_urdf,
    render_fpv_simulator_frame,
    save_fpv_simulator_gif,
)


def _sample_autonomy_log():
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)
    noise = IMUNoiseModel.default_mems()
    wps = np.array([[0.0, 0.0, 1.2], [2.0, 0.5, 1.4], [4.0, -0.4, 1.5]])
    traj = MinimumSnap(wps, segment_times=[1.5, 1.5])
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
        QuadrotorState(p=wps[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0]),
        duration=traj.total_time,
        dt=0.02,
        gps_period_steps=5,
        gps_std=0.02,
        rng=np.random.default_rng(3),
    )
    ref_p = np.array([traj.position(float(t)) for t in log.flight_log.t])
    return params, log, ref_p


def test_motor_thrusts_to_speeds_exact_and_clamped() -> None:
    kf = 8.54858e-06
    thrusts = np.array([0.0, 2.0, 5.0, 50.0])
    speeds = motor_thrusts_to_speeds(thrusts, motor_constant=kf, max_rot_velocity=1200.0)
    assert speeds[0] == 0.0
    assert np.isclose(kf * speeds[1] ** 2, 2.0, atol=1e-12)
    assert np.isclose(kf * speeds[2] ** 2, 5.0, atol=1e-12)
    assert speeds[3] == 1200.0

    with pytest.raises(NumericalError):
        motor_thrusts_to_speeds([1.0], motor_constant=0.0)


def test_quadrotor_urdf_valid_xml_and_joints() -> None:
    params = QuadrotorParams(mass=1.45, inertia=np.diag([0.012, 0.013, 0.024]))
    xml = quadrotor_to_urdf(params, name="test_quad", arm_length=0.28)
    root = ET.fromstring(xml)
    assert root.tag == "robot"
    assert root.attrib["name"] == "test_quad"
    links = [el.attrib["name"] for el in root.findall("link")]
    joints = [el.attrib["name"] for el in root.findall("joint")]
    assert "base_link" in links
    assert len(links) == 5
    assert len(joints) == 4
    mass_val = float(root.find("link[@name='base_link']/inertial/mass").attrib["value"])
    assert np.isclose(mass_val, 1.45)


def test_manipulator_urdf_revolute_and_prismatic() -> None:
    arm = SerialManipulator(
        [
            DHLink(a=0.0, alpha=np.pi / 2.0, d=0.35, joint_type="revolute"),
            DHLink(a=0.45, alpha=0.0, d=0.0, joint_type="revolute"),
            DHLink(a=0.0, alpha=0.0, d=0.15, joint_type="prismatic"),
        ]
    )
    inertias = [
        LinkInertia(mass=1.5, com=[0.0, 0.0, 0.1], inertia=np.diag([0.02, 0.02, 0.01])),
        LinkInertia(mass=1.2, com=[-0.2, 0.0, 0.0], inertia=np.diag([0.01, 0.03, 0.03])),
        LinkInertia(mass=0.6, com=[0.0, 0.0, 0.05], inertia=np.diag([0.005, 0.005, 0.005])),
    ]
    xml = manipulator_to_urdf(arm, inertias, name="kalma_3dof")
    root = ET.fromstring(xml)
    assert root.tag == "robot"
    j_types = {j.attrib["name"]: j.attrib["type"] for j in root.findall("joint")}
    assert j_types["joint_1"] == "revolute"
    assert j_types["joint_2"] == "revolute"
    assert j_types["joint_3"] == "prismatic"
    assert j_types["dh_offset_1"] == "fixed"
    assert len(root.findall("link[@name='dh_frame_2']/inertial")) == 1


def test_quadrotor_sdf_and_world_sdf_plugins() -> None:
    model_xml = quadrotor_to_sdf(name="kquad")
    mroot = ET.fromstring(model_xml)
    assert mroot.tag == "sdf"
    model = mroot.find("model")
    assert model is not None
    plugs = [p for p in model.findall("plugin") if "MulticopterMotorModel" in p.attrib["name"]]
    assert len(plugs) == 4
    dirs = [p.findtext("turningDirection") for p in plugs]
    acts = [p.findtext("actuator_number") for p in plugs]
    assert dirs == ["cw", "cw", "ccw", "ccw"]
    assert acts == ["0", "1", "2", "3"]
    assert model.find("plugin[@name='gz::sim::systems::OdometryPublisher']") is not None
    assert model.find("link[@name='base_link']/sensor[@name='imu_sensor']") is not None
    assert model.find("link[@name='base_link']/sensor[@name='fpv_camera']") is not None

    gates = [GateSpec([2.0, 0.5, 1.4], yaw=0.15), GateSpec([4.2, -0.5, 1.5], yaw=-0.1)]
    obs = [ObstacleCylinder((3.1, 1.1), radius=0.22, height=2.2)]
    world_xml = build_gazebo_world_sdf(gates=gates, obstacles=obs, world_name="arena_test")
    wroot = ET.fromstring(world_xml)
    world = wroot.find("world")
    assert world is not None
    assert "fuel.gazebosim.org" not in world_xml
    assert world.find("model[@name='gate_0']") is not None
    assert world.find("model[@name='gate_1']") is not None
    assert world.find("model[@name='obstacle_0']") is not None
    assert world.find("model[@name='chase_camera']") is not None


def test_ulog_and_mavlink_tlog_roundtrip(tmp_path: Path) -> None:
    params, log, _ = _sample_autonomy_log()
    ulg_path = export_flight_ulog(log, tmp_path / "flight.ulg", params=params)
    parsed = parse_ulog(ulg_path.read_bytes())
    assert "vehicle_local_position" in parsed.topics
    assert "vehicle_attitude" in parsed.topics
    assert "estimator_local_position" in parsed.topics
    assert "actuator_motors" in parsed.topics
    # enu z up -> ned z down
    assert np.allclose(
        parsed.topics["vehicle_local_position"]["z"],
        -log.flight_log.p[:, 2].astype(np.float32),
        atol=1e-5,
    )
    assert np.isclose(parsed.parameters["MPC_MASS"], params.mass, atol=1e-5)

    tlog_path = export_mavlink_tlog(log, tmp_path / "flight.tlog", stride=5)
    packets = parse_mavlink_tlog(tlog_path)
    names = {p["name"] for p in packets}
    assert {"HEARTBEAT", "ATTITUDE", "LOCAL_POSITION_NED"} <= names
    assert set(MAVLINK_CRC_EXTRA.keys()) == {0, 30, 32}
    pos_pkts = [p for p in packets if p["name"] == "LOCAL_POSITION_NED"]
    assert np.isclose(pos_pkts[0]["fields"]["z"], -float(log.flight_log.p[0, 2]), atol=1e-4)


def test_ply_and_obj_exports(tmp_path: Path) -> None:
    pts = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
    cols = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    norms = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    ply_path = export_point_cloud_ply(pts, tmp_path / "cloud.ply", colors=cols, normals=norms)
    ply_lines = ply_path.read_text(encoding="ascii").splitlines()
    assert ply_lines[0] == "ply"
    assert "element vertex 3" in ply_lines
    assert "property float nx" in ply_lines
    assert "property uchar red" in ply_lines
    assert ply_lines[-1].endswith("0 0 255")

    gates = [GateSpec([2.0, 0.0, 1.3])]
    poses = [SE3.identity(), SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, 0.2), [1.0, 0.2, 1.2])]
    obj_path = export_scene_obj(tmp_path / "scene.obj", trajectory=pts, poses=poses, gates=gates)
    text = obj_path.read_text(encoding="ascii")
    assert "o gate_0" in text
    assert "o frustum_0" in text
    assert "o trajectory" in text
    assert "\nl " in text


def test_fpv_renderer_gif_and_offline_html(tmp_path: Path) -> None:
    _, log, ref_p = _sample_autonomy_log()
    gates = [GateSpec([2.0, 0.5, 1.4], yaw=0.15), GateSpec([3.6, -0.3, 1.4], yaw=-0.1)]
    obs = [ObstacleCylinder((2.8, 1.1), radius=0.22, height=2.2)]
    fl = log.flight_log

    frame = render_fpv_simulator_frame(
        fl.p[10],
        fl.rot[10],
        fl.v[10],
        gates=gates,
        obstacles=obs,
        trail_true=fl.p[:11],
        trail_est=log.est_p[:11],
        ref_path=ref_p,
        motors=log.motor_thrusts[10],
        t_s=float(fl.t[10]),
        track_err=0.04,
    )
    assert frame.shape == (440, 960, 3)
    assert frame.dtype == np.uint8
    assert float(np.std(frame[:, :480])) > 10.0
    assert float(np.std(frame[:, 500:])) > 10.0

    gif_path = save_fpv_simulator_gif(
        log,
        tmp_path / "fpv.gif",
        gates=gates,
        obstacles=obs,
        ref_positions=ref_p,
        n_frames=10,
        fps=10,
    )
    with Image.open(gif_path) as im:
        assert im.n_frames == 10

    html_path = export_interactive_html(log, tmp_path / "replay.html", gates=gates, obstacles=obs)
    html_text = html_path.read_text(encoding="utf-8")
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "onboard fpv" in html_text
    assert '"gates"' in html_text
