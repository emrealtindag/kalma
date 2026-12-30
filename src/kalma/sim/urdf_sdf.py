"""urdf and gazebo harmonic sdformat (sdf 1.9) exporters for vehicles, arms, and arenas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_vector
from kalma.flight.quadrotor import QuadrotorParams
from kalma.robotics.dynamics import LinkInertia
from kalma.robotics.manipulator import SerialManipulator


@dataclass(frozen=True)
class GateSpec:
    """3d rectangular racing gate centered at `center` facing along its local x axis."""

    center: ArrayF64
    yaw: float = 0.0
    width: float = 1.5
    height: float = 1.5
    thickness: float = 0.10

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", as_vector(self.center, dim=3, name="center").copy())
        if self.width <= 0.0 or self.height <= 0.0 or self.thickness <= 0.0:
            raise NumericalError("gate width, height, and thickness must be positive")


@dataclass(frozen=True)
class ObstacleCylinder:
    """vertical cylindrical obstacle resting on the z=0 ground plane."""

    center_xy: tuple[float, float]
    radius: float = 0.25
    height: float = 2.4

    def __post_init__(self) -> None:
        if len(self.center_xy) != 2:
            raise NumericalError("center_xy must have length 2")
        object.__setattr__(self, "center_xy", (float(self.center_xy[0]), float(self.center_xy[1])))
        if self.radius <= 0.0 or self.height <= 0.0:
            raise NumericalError("obstacle radius and height must be positive")


def _fmt(val: float) -> str:
    return f"{float(val):.6g}"


def _fmt_vec(vals: Any) -> str:
    return " ".join(_fmt(v) for v in vals)


def _indent_xml(elem: ET.Element) -> str:
    ET.indent(elem, space="  ")
    return '<?xml version="1.0" ?>\n' + ET.tostring(elem, encoding="unicode") + "\n"


def _add_sdf_inertia(parent: ET.Element, mass: float, inertia: np.ndarray, com: Any | None = None) -> None:
    inertial = ET.SubElement(parent, "inertial")
    if com is not None:
        pose = ET.SubElement(inertial, "pose")
        pose.text = f"{_fmt_vec(com)} 0 0 0"
    m_el = ET.SubElement(inertial, "mass")
    m_el.text = _fmt(mass)
    i_el = ET.SubElement(inertial, "inertia")
    for tag, r, c in (
        ("ixx", 0, 0),
        ("ixy", 0, 1),
        ("ixz", 0, 2),
        ("iyy", 1, 1),
        ("iyz", 1, 2),
        ("izz", 2, 2),
    ):
        sub = ET.SubElement(i_el, tag)
        sub.text = _fmt(inertia[r, c])


def _add_sdf_material(parent: ET.Element, rgba: tuple[float, float, float, float]) -> None:
    mat = ET.SubElement(parent, "material")
    txt = _fmt_vec(rgba)
    for tag in ("ambient", "diffuse"):
        el = ET.SubElement(mat, tag)
        el.text = txt
    spec = ET.SubElement(mat, "specular")
    spec.text = "0.25 0.25 0.25 1"


def _add_sdf_box_visual(
    link: ET.Element,
    name: str,
    pose: tuple[float, float, float, float, float, float],
    size: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
    *,
    with_collision: bool = False,
) -> None:
    if with_collision:
        col = ET.SubElement(link, "collision", name=f"{name}_col")
        cp = ET.SubElement(col, "pose")
        cp.text = _fmt_vec(pose)
        cg = ET.SubElement(col, "geometry")
        cb = ET.SubElement(cg, "box")
        cs = ET.SubElement(cb, "size")
        cs.text = _fmt_vec(size)
    vis = ET.SubElement(link, "visual", name=name)
    vp = ET.SubElement(vis, "pose")
    vp.text = _fmt_vec(pose)
    vg = ET.SubElement(vis, "geometry")
    vb = ET.SubElement(vg, "box")
    vs = ET.SubElement(vb, "size")
    vs.text = _fmt_vec(size)
    _add_sdf_material(vis, rgba)


def _add_sdf_cylinder_visual(
    link: ET.Element,
    name: str,
    pose: tuple[float, float, float, float, float, float],
    radius: float,
    length: float,
    rgba: tuple[float, float, float, float],
    *,
    with_collision: bool = False,
) -> None:
    if with_collision:
        col = ET.SubElement(link, "collision", name=f"{name}_col")
        cp = ET.SubElement(col, "pose")
        cp.text = _fmt_vec(pose)
        cg = ET.SubElement(col, "geometry")
        cc = ET.SubElement(cg, "cylinder")
        ET.SubElement(cc, "radius").text = _fmt(radius)
        ET.SubElement(cc, "length").text = _fmt(length)
    vis = ET.SubElement(link, "visual", name=name)
    vp = ET.SubElement(vis, "pose")
    vp.text = _fmt_vec(pose)
    vg = ET.SubElement(vis, "geometry")
    vc = ET.SubElement(vg, "cylinder")
    ET.SubElement(vc, "radius").text = _fmt(radius)
    ET.SubElement(vc, "length").text = _fmt(length)
    _add_sdf_material(vis, rgba)


def motor_thrusts_to_speeds(
    motor_thrusts: Any,
    *,
    motor_constant: float = 8.54858e-06,
    max_rot_velocity: float = 1200.0,
) -> ArrayF64:
    """convert per-motor thrusts (n) to clamped rotor angular speeds (rad/s)."""
    if motor_constant <= 0.0 or max_rot_velocity <= 0.0:
        raise NumericalError("motor_constant and max_rot_velocity must be positive")
    f = np.maximum(np.asarray(motor_thrusts, dtype=np.float64), 0.0)
    return np.clip(np.sqrt(f / float(motor_constant)), 0.0, float(max_rot_velocity))


def _quad_rotor_specs(arm_length: float) -> list[tuple[int, float, float, str, float]]:
    """return (idx, x, y, gz_turning_direction, yaw_rad) matching kalma QuadXMixer."""
    # verified against gazebo harmonic multicopter motor model:
    # turningDirection='cw' applies +z (ccw) reaction torque on base_link,
    # matching QuadXMixer alloc_matrix[3] = [+k, +k, -k, -k].
    d = float(arm_length) / float(np.sqrt(2.0))
    return [
        (0, d, -d, "cw", -np.pi / 4.0),
        (1, -d, d, "cw", 3.0 * np.pi / 4.0),
        (2, d, d, "ccw", np.pi / 4.0),
        (3, -d, -d, "ccw", -3.0 * np.pi / 4.0),
    ]


def quadrotor_to_urdf(
    params: QuadrotorParams | None = None,
    *,
    name: str = "kalma_quad",
    arm_length: float = 0.25,
) -> str:
    """export quadrotor parameters and quad-x geometry as a valid urdf xml string."""
    p = params if params is not None else QuadrotorParams()
    if arm_length <= 0.0:
        raise NumericalError("arm_length must be positive")

    robot = ET.Element("robot", name=name)

    def add_mat(parent: ET.Element, mat_name: str, rgba: tuple[float, float, float, float]) -> None:
        m = ET.SubElement(parent, "material", name=mat_name)
        ET.SubElement(m, "color", rgba=_fmt_vec(rgba))

    base = ET.SubElement(robot, "link", name="base_link")
    inertial = ET.SubElement(base, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=_fmt(p.mass))
    j = p.inertia
    ET.SubElement(
        inertial,
        "inertia",
        ixx=_fmt(j[0, 0]),
        ixy=_fmt(j[0, 1]),
        ixz=_fmt(j[0, 2]),
        iyy=_fmt(j[1, 1]),
        iyz=_fmt(j[1, 2]),
        izz=_fmt(j[2, 2]),
    )

    col = ET.SubElement(base, "collision")
    ET.SubElement(col, "origin", xyz="0 0 -0.02", rpy="0 0 0")
    cg = ET.SubElement(col, "geometry")
    ET.SubElement(cg, "box", size="0.36 0.36 0.12")

    vis_body = ET.SubElement(base, "visual")
    ET.SubElement(vis_body, "origin", xyz="0 0 0", rpy="0 0 0")
    vg = ET.SubElement(vis_body, "geometry")
    ET.SubElement(vg, "box", size="0.18 0.12 0.05")
    add_mat(vis_body, "graphite", (0.16, 0.19, 0.23, 1.0))

    for side_y in (-0.09, 0.09):
        vis_skid = ET.SubElement(base, "visual")
        ET.SubElement(vis_skid, "origin", xyz=f"0 {_fmt(side_y)} -0.065", rpy="0 0 0")
        sg = ET.SubElement(vis_skid, "geometry")
        ET.SubElement(sg, "box", size="0.22 0.015 0.015")
        add_mat(vis_skid, "skid_gray", (0.35, 0.38, 0.42, 1.0))

    for idx, rx, ry, _, arm_yaw in _quad_rotor_specs(arm_length):
        is_front = rx > 0.0
        arm_vis = ET.SubElement(base, "visual")
        ET.SubElement(
            arm_vis,
            "origin",
            xyz=f"{_fmt(0.5 * rx)} {_fmt(0.5 * ry)} 0",
            rpy=f"0 0 {_fmt(arm_yaw)}",
        )
        ag = ET.SubElement(arm_vis, "geometry")
        ET.SubElement(ag, "box", size=f"{_fmt(arm_length)} 0.022 0.014")
        add_mat(
            arm_vis,
            f"arm_{idx}_mat",
            (0.95, 0.42, 0.10, 1.0) if is_front else (0.16, 0.68, 0.85, 1.0),
        )

        rlink = ET.SubElement(robot, "link", name=f"rotor_{idx}")
        rin = ET.SubElement(rlink, "inertial")
        ET.SubElement(rin, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(rin, "mass", value="0.005")
        ET.SubElement(rin, "inertia", ixx="1e-05", ixy="0", ixz="0", iyy="1e-05", iyz="0", izz="2e-05")
        rvis = ET.SubElement(rlink, "visual")
        rg = ET.SubElement(rvis, "geometry")
        ET.SubElement(rg, "cylinder", radius="0.1", length="0.008")
        add_mat(
            rvis,
            f"rotor_{idx}_mat",
            (0.98, 0.56, 0.18, 0.85) if is_front else (0.26, 0.78, 0.92, 0.85),
        )

        joint = ET.SubElement(robot, "joint", name=f"rotor_{idx}_joint", type="continuous")
        ET.SubElement(joint, "parent", link="base_link")
        ET.SubElement(joint, "child", link=f"rotor_{idx}")
        ET.SubElement(joint, "origin", xyz=f"{_fmt(rx)} {_fmt(ry)} 0.025", rpy="0 0 0")
        ET.SubElement(joint, "axis", xyz="0 0 1")

    return _indent_xml(robot)


def manipulator_to_urdf(
    manipulator: SerialManipulator,
    link_inertias: list[LinkInertia] | None = None,
    *,
    name: str = "kalma_arm",
) -> str:
    """export a standard-dh serial manipulator (and optional inertias) to urdf xml."""
    n = manipulator.n_joints
    if link_inertias is not None and len(link_inertias) != n:
        raise NumericalError(f"expected {n} LinkInertia entries, got {len(link_inertias)}")

    robot = ET.Element("robot", name=name)
    ET.SubElement(robot, "link", name="dh_frame_0")

    for i, link in enumerate(manipulator.links, start=1):
        stage_name = f"joint_stage_{i}"
        frame_name = f"dh_frame_{i}"
        prev_name = f"dh_frame_{i - 1}"

        # exact standard-dh factorization: T_{i-1}^i(q) = motion_z(q) @ T_i(0)
        ET.SubElement(robot, "link", name=stage_name)
        j_act = ET.SubElement(robot, "joint", name=f"joint_{i}", type=link.joint_type)
        ET.SubElement(j_act, "parent", link=prev_name)
        ET.SubElement(j_act, "child", link=stage_name)
        ET.SubElement(j_act, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(j_act, "axis", xyz="0 0 1")
        if link.joint_type == "revolute":
            ET.SubElement(j_act, "limit", lower="-3.14159", upper="3.14159", effort="50.0", velocity="4.0")
        else:
            ET.SubElement(j_act, "limit", lower="-1.0", upper="1.0", effort="50.0", velocity="4.0")

        t0 = link.transform(0.0)
        roll, pitch, yaw = t0.rotation.to_euler_zyx()
        j_fix = ET.SubElement(robot, "joint", name=f"dh_offset_{i}", type="fixed")
        ET.SubElement(j_fix, "parent", link=stage_name)
        ET.SubElement(j_fix, "child", link=frame_name)
        ET.SubElement(
            j_fix,
            "origin",
            xyz=_fmt_vec(t0.translation),
            rpy=f"{_fmt(roll)} {_fmt(pitch)} {_fmt(yaw)}",
        )

        flink = ET.SubElement(robot, "link", name=frame_name)
        if link_inertias is not None:
            li = link_inertias[i - 1]
            inertial = ET.SubElement(flink, "inertial")
            ET.SubElement(inertial, "origin", xyz=_fmt_vec(li.com), rpy="0 0 0")
            ET.SubElement(inertial, "mass", value=_fmt(li.mass))
            im = li.inertia
            ET.SubElement(
                inertial,
                "inertia",
                ixx=_fmt(im[0, 0]),
                ixy=_fmt(im[0, 1]),
                ixz=_fmt(im[0, 2]),
                iyy=_fmt(im[1, 1]),
                iyz=_fmt(im[1, 2]),
                izz=_fmt(im[2, 2]),
            )

        seg_len = float(np.linalg.norm(t0.translation))
        if seg_len > 1e-4:
            vis = ET.SubElement(flink, "visual")
            mid = -0.5 * t0.rotation.inverse().act(t0.translation)
            ET.SubElement(vis, "origin", xyz=_fmt_vec(mid), rpy="0 0 0")
            vg = ET.SubElement(vis, "geometry")
            ET.SubElement(vg, "box", size=f"{_fmt(max(abs(link.a), 0.04))} 0.04 {_fmt(max(abs(link.d), 0.04))}")
            mat = ET.SubElement(vis, "material", name=f"link_{i}_mat")
            ET.SubElement(mat, "color", rgba="0.2 0.55 0.85 1.0")

    return _indent_xml(robot)


def _build_quadrotor_model_element(
    params: QuadrotorParams,
    *,
    name: str,
    pose: tuple[float, float, float, float, float, float],
    arm_length: float,
    k_yaw: float,
    motor_constant: float,
    max_rot_velocity: float,
    onboard_camera: bool,
) -> ET.Element:
    model = ET.Element("model", name=name)
    ET.SubElement(model, "pose").text = _fmt_vec(pose)

    base = ET.SubElement(model, "link", name="base_link")
    _add_sdf_inertia(base, params.mass, params.inertia)

    col = ET.SubElement(base, "collision", name="base_collision")
    ET.SubElement(col, "pose").text = "0 0 -0.02 0 0 0"
    cg = ET.SubElement(col, "geometry")
    ET.SubElement(ET.SubElement(cg, "box"), "size").text = "0.36 0.36 0.12"

    # high-contrast quadrotor frame so vehicle silhouette pops in gazebo chase cams
    _add_sdf_box_visual(base, "fuselage", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.19, 0.13, 0.055), (0.14, 0.17, 0.22, 1.0))
    _add_sdf_box_visual(base, "canopy", (0.02, 0.0, 0.036, 0.0, 0.0, 0.0), (0.12, 0.085, 0.025), (0.96, 0.42, 0.10, 1.0))
    _add_sdf_box_visual(base, "cam_pod", (0.10, 0.0, 0.02, 0.0, 0.0, 0.0), (0.04, 0.05, 0.032), (0.08, 0.09, 0.11, 1.0))
    _add_sdf_box_visual(base, "skid_l", (0.0, 0.09, -0.068, 0.0, 0.0, 0.0), (0.24, 0.018, 0.016), (0.30, 0.34, 0.40, 1.0))
    _add_sdf_box_visual(base, "skid_r", (0.0, -0.09, -0.068, 0.0, 0.0, 0.0), (0.24, 0.018, 0.016), (0.30, 0.34, 0.40, 1.0))

    imu = ET.SubElement(base, "sensor", name="imu_sensor", type="imu")
    ET.SubElement(imu, "always_on").text = "1"
    ET.SubElement(imu, "update_rate").text = "250"
    ET.SubElement(imu, "topic").text = f"/{name}/imu"

    if onboard_camera:
        fpv = ET.SubElement(base, "sensor", name="fpv_camera", type="camera")
        ET.SubElement(fpv, "pose").text = "0.11 0 0.03 0 0.03 0"
        cam = ET.SubElement(fpv, "camera")
        ET.SubElement(cam, "horizontal_fov").text = "1.25"
        img = ET.SubElement(cam, "image")
        ET.SubElement(img, "width").text = "480"
        ET.SubElement(img, "height").text = "320"
        ET.SubElement(img, "format").text = "R8G8B8"
        clip = ET.SubElement(cam, "clip")
        ET.SubElement(clip, "near").text = "0.08"
        ET.SubElement(clip, "far").text = "80"
        ET.SubElement(fpv, "always_on").text = "1"
        ET.SubElement(fpv, "update_rate").text = "15"
        ET.SubElement(fpv, "topic").text = f"/{name}/fpv_camera"

    r_inertia = np.diag([1e-5, 1e-5, 2e-5])
    for idx, rx, ry, turning_dir, arm_yaw in _quad_rotor_specs(arm_length):
        is_front = rx > 0.0
        arm_rgba = (0.96, 0.42, 0.10, 1.0) if is_front else (0.14, 0.72, 0.90, 1.0)
        disc_rgba = (0.98, 0.56, 0.22, 0.85) if is_front else (0.24, 0.82, 0.96, 0.85)
        _add_sdf_box_visual(base, f"arm_{idx}", (0.5 * rx, 0.5 * ry, 0.0, 0.0, 0.0, arm_yaw), (arm_length, 0.024, 0.015), arm_rgba)
        _add_sdf_cylinder_visual(base, f"motor_pod_{idx}", (rx, ry, 0.006, 0.0, 0.0, 0.0), 0.024, 0.032, (0.22, 0.25, 0.30, 1.0))

        rlink = ET.SubElement(model, "link", name=f"rotor_{idx}")
        ET.SubElement(rlink, "pose").text = f"{_fmt(rx)} {_fmt(ry)} 0.028 0 0 0"
        _add_sdf_inertia(rlink, 0.005, r_inertia)
        _add_sdf_cylinder_visual(rlink, f"rotor_disc_{idx}", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.105, 0.008, disc_rgba)
        _add_sdf_box_visual(rlink, f"rotor_blade_{idx}", (0.0, 0.0, 0.002, 0.0, 0.0, 0.0), (0.21, 0.022, 0.005), (0.12, 0.14, 0.18, 1.0))

        joint = ET.SubElement(model, "joint", name=f"rotor_{idx}_joint", type="revolute")
        ET.SubElement(joint, "parent").text = "base_link"
        ET.SubElement(joint, "child").text = f"rotor_{idx}"
        axis = ET.SubElement(joint, "axis")
        ET.SubElement(axis, "xyz").text = "0 0 1"
        limit = ET.SubElement(axis, "limit")
        ET.SubElement(limit, "lower").text = "-1e+16"
        ET.SubElement(limit, "upper").text = "1e+16"

        plug = ET.SubElement(
            model,
            "plugin",
            filename="gz-sim-multicopter-motor-model-system",
            name="gz::sim::systems::MulticopterMotorModel",
        )
        ET.SubElement(plug, "robotNamespace").text = name
        ET.SubElement(plug, "jointName").text = f"rotor_{idx}_joint"
        ET.SubElement(plug, "linkName").text = f"rotor_{idx}"
        ET.SubElement(plug, "turningDirection").text = turning_dir
        ET.SubElement(plug, "timeConstantUp").text = "0.005"
        ET.SubElement(plug, "timeConstantDown").text = "0.010"
        ET.SubElement(plug, "maxRotVelocity").text = _fmt(max_rot_velocity)
        ET.SubElement(plug, "motorConstant").text = _fmt(motor_constant)
        ET.SubElement(plug, "momentConstant").text = _fmt(k_yaw)
        ET.SubElement(plug, "commandSubTopic").text = "command/motor_speed"
        ET.SubElement(plug, "actuator_number").text = str(idx)
        ET.SubElement(plug, "rotorDragCoefficient").text = "1e-05"
        ET.SubElement(plug, "rollingMomentCoefficient").text = "0.0"
        ET.SubElement(plug, "rotorVelocitySlowdownSim").text = "10"
        ET.SubElement(plug, "motorType").text = "velocity"

    odom = ET.SubElement(
        model,
        "plugin",
        filename="gz-sim-odometry-publisher-system",
        name="gz::sim::systems::OdometryPublisher",
    )
    ET.SubElement(odom, "dimensions").text = "3"
    ET.SubElement(odom, "odom_publish_frequency").text = "250"
    ET.SubElement(odom, "odom_topic").text = f"/{name}/odometry"

    return model


def quadrotor_to_sdf(
    params: QuadrotorParams | None = None,
    *,
    name: str = "kalma_quad",
    pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.12, 0.0, 0.0, 0.0),
    arm_length: float = 0.25,
    k_yaw: float = 0.02,
    motor_constant: float = 8.54858e-06,
    max_rot_velocity: float = 1200.0,
    onboard_camera: bool = True,
) -> str:
    """export a gazebo harmonic (sdformat 1.9) quadrotor model with motor, imu, and fpv camera plugins."""
    p = params if params is not None else QuadrotorParams()
    sdf = ET.Element("sdf", version="1.9")
    sdf.append(
        _build_quadrotor_model_element(
            p,
            name=name,
            pose=pose,
            arm_length=arm_length,
            k_yaw=k_yaw,
            motor_constant=motor_constant,
            max_rot_velocity=max_rot_velocity,
            onboard_camera=onboard_camera,
        )
    )
    return _indent_xml(sdf)


def build_gazebo_world_sdf(
    params: QuadrotorParams | None = None,
    *,
    world_name: str = "kalma_arena",
    quad_name: str = "kalma_quad",
    quad_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.10, 0.0, 0.0, 0.0),
    arm_length: float = 0.25,
    k_yaw: float = 0.02,
    motor_constant: float = 8.54858e-06,
    max_rot_velocity: float = 1200.0,
    gates: list[GateSpec] | None = None,
    obstacles: list[ObstacleCylinder] | None = None,
    chase_camera_pose: tuple[float, float, float, float, float, float] | None = None,
    step_dt: float = 0.002,
    real_time_factor: float = 1.0,
    render_engine: str = "ogre2",
    shadows: bool = True,
    onboard_camera: bool = True,
) -> str:
    """build a self-contained offline gazebo harmonic arena world sdf with zero external uri dependencies."""
    p = params if params is not None else QuadrotorParams()
    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name=world_name)

    physics = ET.SubElement(world, "physics", name="kalma_physics", type="ignored")
    ET.SubElement(physics, "max_step_size").text = _fmt(step_dt)
    ET.SubElement(physics, "real_time_factor").text = _fmt(real_time_factor)

    for filename, sys_name in (
        ("gz-sim-physics-system", "gz::sim::systems::Physics"),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
        ("gz-sim-imu-system", "gz::sim::systems::Imu"),
    ):
        ET.SubElement(world, "plugin", filename=filename, name=sys_name)

    sensors_plug = ET.SubElement(
        world,
        "plugin",
        filename="gz-sim-sensors-system",
        name="gz::sim::systems::Sensors",
    )
    ET.SubElement(sensors_plug, "render_engine").text = render_engine

    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.65 0.68 0.72 1"
    ET.SubElement(scene, "background").text = "0.14 0.18 0.25 1"
    ET.SubElement(scene, "shadows").text = "true" if shadows else "false"

    sun = ET.SubElement(world, "light", type="directional", name="sun")
    ET.SubElement(sun, "cast_shadows").text = "true" if shadows else "false"
    ET.SubElement(sun, "pose").text = "0 0 12 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.95 0.96 0.98 1"
    ET.SubElement(sun, "specular").text = "0.35 0.35 0.35 1"
    ET.SubElement(sun, "direction").text = "-0.45 0.22 -0.86"

    # ground plane with subtle grid strips and helipad marker for strong visual depth cues
    ground = ET.SubElement(world, "model", name="ground_plane")
    ET.SubElement(ground, "static").text = "true"
    glink = ET.SubElement(ground, "link", name="link")
    gcol = ET.SubElement(glink, "collision", name="collision")
    gplane = ET.SubElement(ET.SubElement(gcol, "geometry"), "plane")
    ET.SubElement(gplane, "normal").text = "0 0 1"
    ET.SubElement(gplane, "size").text = "60 60"
    gvis = ET.SubElement(glink, "visual", name="asphalt")
    vplane = ET.SubElement(ET.SubElement(gvis, "geometry"), "plane")
    ET.SubElement(vplane, "normal").text = "0 0 1"
    ET.SubElement(vplane, "size").text = "60 60"
    _add_sdf_material(gvis, (0.17, 0.20, 0.25, 1.0))

    grid_rgba = (0.31, 0.36, 0.44, 1.0)
    for gx in range(-2, 11):
        _add_sdf_box_visual(glink, f"grid_x_{gx + 2}", (float(gx), 0.0, 0.002, 0.0, 0.0, 0.0), (0.025, 10.0, 0.003), grid_rgba)
    for gy in range(-4, 5):
        _add_sdf_box_visual(glink, f"grid_y_{gy + 4}", (4.0, float(gy), 0.002, 0.0, 0.0, 0.0), (14.0, 0.025, 0.003), grid_rgba)

    _add_sdf_cylinder_visual(glink, "helipad_outer", (0.0, 0.0, 0.003, 0.0, 0.0, 0.0), 0.55, 0.004, (0.94, 0.44, 0.12, 1.0))
    _add_sdf_cylinder_visual(glink, "helipad_inner", (0.0, 0.0, 0.005, 0.0, 0.0, 0.0), 0.42, 0.004, (0.20, 0.23, 0.28, 1.0))
    _add_sdf_box_visual(glink, "helipad_h_l", (0.0, 0.11, 0.007, 0.0, 0.0, 0.0), (0.36, 0.055, 0.004), (0.94, 0.96, 0.98, 1.0))
    _add_sdf_box_visual(glink, "helipad_h_r", (0.0, -0.11, 0.007, 0.0, 0.0, 0.0), (0.36, 0.055, 0.004), (0.94, 0.96, 0.98, 1.0))
    _add_sdf_box_visual(glink, "helipad_h_c", (0.0, 0.0, 0.007, 0.0, 0.0, 0.0), (0.055, 0.22, 0.004), (0.94, 0.96, 0.98, 1.0))

    # 3d racing gates (4 static beams each, with white corner accents and support legs)
    gate_orange = (0.95, 0.42, 0.10, 1.0)
    gate_white = (0.94, 0.96, 0.98, 1.0)
    leg_gray = (0.32, 0.36, 0.42, 1.0)
    for gi, gate in enumerate(gates or []):
        gm = ET.SubElement(world, "model", name=f"gate_{gi}")
        ET.SubElement(gm, "static").text = "true"
        ET.SubElement(gm, "pose").text = f"{_fmt_vec(gate.center)} 0 0 {_fmt(gate.yaw)}"
        gl = ET.SubElement(gm, "link", name="link")
        t = gate.thickness
        hw = 0.5 * gate.width
        hh = 0.5 * gate.height
        _add_sdf_box_visual(gl, "left_post", (0.0, hw, 0.0, 0.0, 0.0, 0.0), (t, t, gate.height + t), gate_orange, with_collision=True)
        _add_sdf_box_visual(gl, "right_post", (0.0, -hw, 0.0, 0.0, 0.0, 0.0), (t, t, gate.height + t), gate_orange, with_collision=True)
        _add_sdf_box_visual(gl, "top_bar", (0.0, 0.0, hh, 0.0, 0.0, 0.0), (t, gate.width + t, t), gate_orange, with_collision=True)
        _add_sdf_box_visual(gl, "bottom_bar", (0.0, 0.0, -hh, 0.0, 0.0, 0.0), (t, gate.width + t, t), gate_orange, with_collision=True)
        for sy in (-hw, hw):
            for sz in (-hh, hh):
                _add_sdf_box_visual(gl, f"corner_{int(sy > 0)}_{int(sz > 0)}", (0.0, sy, sz, 0.0, 0.0, 0.0), (t * 1.15, t * 1.15, t * 1.15), gate_white)
        bottom_z = float(gate.center[2]) - hh
        if bottom_z > 0.05:
            leg_len = bottom_z
            for side_idx, sy in enumerate((-hw, hw)):
                _add_sdf_box_visual(gl, f"leg_{side_idx}", (0.0, sy, -hh - 0.5 * leg_len, 0.0, 0.0, 0.0), (t * 0.7, t * 0.7, leg_len), leg_gray)

    # vertical cylindrical obstacles
    for oi, obs in enumerate(obstacles or []):
        om = ET.SubElement(world, "model", name=f"obstacle_{oi}")
        ET.SubElement(om, "static").text = "true"
        ET.SubElement(om, "pose").text = f"{_fmt(obs.center_xy[0])} {_fmt(obs.center_xy[1])} {_fmt(0.5 * obs.height)} 0 0 0"
        ol = ET.SubElement(om, "link", name="link")
        _add_sdf_cylinder_visual(ol, "pillar", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), obs.radius, obs.height, (0.18, 0.56, 0.68, 1.0), with_collision=True)
        _add_sdf_cylinder_visual(ol, "cap", (0.0, 0.0, 0.5 * obs.height + 0.02, 0.0, 0.0, 0.0), obs.radius * 1.04, 0.04, (0.85, 0.90, 0.95, 1.0))

    # quadrotor vehicle
    world.append(
        _build_quadrotor_model_element(
            p,
            name=quad_name,
            pose=quad_pose,
            arm_length=arm_length,
            k_yaw=k_yaw,
            motor_constant=motor_constant,
            max_rot_velocity=max_rot_velocity,
            onboard_camera=onboard_camera,
        )
    )

    # static external chase camera for headless arena captures
    cam_pose = chase_camera_pose if chase_camera_pose is not None else (-2.3, -3.5, 2.6, 0.0, 0.24, 0.64)
    cm = ET.SubElement(world, "model", name="chase_camera")
    ET.SubElement(cm, "static").text = "true"
    ET.SubElement(cm, "pose").text = _fmt_vec(cam_pose)
    cl = ET.SubElement(cm, "link", name="link")
    csens = ET.SubElement(cl, "sensor", name="chase_camera", type="camera")
    cam = ET.SubElement(csens, "camera")
    ET.SubElement(cam, "horizontal_fov").text = "1.18"
    img = ET.SubElement(cam, "image")
    ET.SubElement(img, "width").text = "520"
    ET.SubElement(img, "height").text = "340"
    ET.SubElement(img, "format").text = "R8G8B8"
    clip = ET.SubElement(cam, "clip")
    ET.SubElement(clip, "near").text = "0.1"
    ET.SubElement(clip, "far").text = "100"
    ET.SubElement(csens, "always_on").text = "1"
    ET.SubElement(csens, "update_rate").text = "15"
    ET.SubElement(csens, "topic").text = f"/{world_name}/chase_camera"

    return _indent_xml(sdf)
