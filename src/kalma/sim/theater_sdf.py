"""multi-domain gazebo harmonic (sdformat 1.9) theater generator and cross-platform launcher."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from kalma.core.exceptions import KalmaError
from kalma.lie.so3 import SO3
from kalma.sim.urdf_sdf import (
    GateSpec,
    ObstacleCylinder,
    _add_sdf_box_visual,
    _add_sdf_cylinder_visual,
    _add_sdf_material,
    _fmt,
    _fmt_vec,
    _indent_xml,
)


def _pose_str(pos: Any, rot: SO3) -> str:
    roll, pitch, yaw = rot.to_euler_zyx()
    return f"{_fmt(pos[0])} {_fmt(pos[1])} {_fmt(pos[2])} {_fmt(roll)} {_fmt(pitch)} {_fmt(yaw)}"


def _add_trajectory_actor(
    world: ET.Element,
    actor_name: str,
    times: np.ndarray,
    positions: np.ndarray,
    rotations: list[SO3],
    visual_builder: Any,
    *,
    max_waypoints: int = 180,
) -> None:
    actor = ET.SubElement(world, "actor", name=actor_name)
    link = ET.SubElement(actor, "link", name="body")
    visual_builder(link)

    script = ET.SubElement(actor, "script")
    ET.SubElement(script, "loop").text = "true"
    ET.SubElement(script, "auto_start").text = "true"
    traj = ET.SubElement(script, "trajectory", id="0", type="mission")

    n = int(times.shape[0])
    idxs = np.linspace(0, n - 1, min(n, max_waypoints), dtype=int)
    last_t = -1.0
    for k in idxs:
        ki = int(k)
        t_val = float(times[ki])
        if t_val <= last_t + 1e-4:
            t_val = last_t + 1e-3
        last_t = t_val
        wp = ET.SubElement(traj, "waypoint")
        ET.SubElement(wp, "time").text = _fmt(t_val)
        ET.SubElement(wp, "pose").text = _pose_str(positions[ki], rotations[ki])


def _build_fixed_wing_visuals(link: ET.Element) -> None:
    fus_rgba = (0.88, 0.91, 0.95, 1.0)
    wing_rgba = (0.15, 0.48, 0.86, 1.0)
    accent_rgba = (0.96, 0.42, 0.10, 1.0)
    dark_rgba = (0.14, 0.17, 0.22, 1.0)
    _add_sdf_box_visual(link, "fuselage", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (1.35, 0.16, 0.16), fus_rgba)
    _add_sdf_box_visual(link, "canopy", (0.26, 0.0, 0.10, 0.0, 0.08, 0.0), (0.38, 0.12, 0.08), dark_rgba)
    _add_sdf_box_visual(link, "main_wing", (0.06, 0.0, 0.04, 0.0, 0.0, 0.0), (0.28, 2.25, 0.03), wing_rgba)
    _add_sdf_box_visual(link, "wingtip_l", (0.02, 1.13, 0.12, 0.25, 0.0, 0.0), (0.22, 0.03, 0.18), accent_rgba)
    _add_sdf_box_visual(link, "wingtip_r", (0.02, -1.13, 0.12, -0.25, 0.0, 0.0), (0.22, 0.03, 0.18), accent_rgba)
    _add_sdf_box_visual(link, "h_tail", (-0.58, 0.0, 0.05, 0.0, 0.0, 0.0), (0.18, 0.72, 0.025), accent_rgba)
    _add_sdf_box_visual(link, "v_tail", (-0.58, 0.0, 0.20, 0.0, -0.15, 0.0), (0.22, 0.028, 0.28), wing_rgba)
    _add_sdf_cylinder_visual(link, "prop_disc", (0.70, 0.0, 0.0, 0.0, 1.5708, 0.0), 0.18, 0.012, (0.75, 0.82, 0.90, 0.7))


def _build_quad_visuals(link: ET.Element) -> None:
    d = 0.28 / float(np.sqrt(2.0))
    _add_sdf_box_visual(link, "fuselage", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.22, 0.15, 0.06), (0.14, 0.17, 0.22, 1.0))
    _add_sdf_box_visual(link, "battery", (0.02, 0.0, 0.04, 0.0, 0.0, 0.0), (0.14, 0.09, 0.03), (0.96, 0.42, 0.10, 1.0))
    for idx, (rx, ry, yaw_a) in enumerate(
        ((d, -d, -0.7854), (-d, d, 2.3562), (d, d, 0.7854), (-d, -d, -2.3562))
    ):
        col = (0.96, 0.42, 0.10, 1.0) if rx > 0 else (0.16, 0.72, 0.90, 1.0)
        _add_sdf_box_visual(link, f"arm_{idx}", (0.5 * rx, 0.5 * ry, 0.0, 0.0, 0.0, yaw_a), (0.28, 0.026, 0.016), col)
        _add_sdf_cylinder_visual(link, f"rotor_{idx}", (rx, ry, 0.03, 0.0, 0.0, 0.0), 0.11, 0.010, col)


def _build_rover_visuals(link: ET.Element) -> None:
    _add_sdf_box_visual(link, "chassis", (0.0, 0.0, 0.18, 0.0, 0.0, 0.0), (0.95, 0.58, 0.18), (0.20, 0.26, 0.34, 1.0))
    _add_sdf_cylinder_visual(link, "helipad_deck", (-0.10, 0.0, 0.28, 0.0, 0.0, 0.0), 0.34, 0.02, (0.95, 0.45, 0.12, 1.0))
    _add_sdf_cylinder_visual(link, "helipad_inner", (-0.10, 0.0, 0.295, 0.0, 0.0, 0.0), 0.26, 0.01, (0.16, 0.20, 0.26, 1.0))
    _add_sdf_cylinder_visual(link, "lidar_mast", (0.34, 0.0, 0.36, 0.0, 0.0, 0.0), 0.045, 0.18, (0.14, 0.72, 0.88, 1.0))
    for wi, (wx, wy) in enumerate(((0.32, 0.33), (0.32, -0.33), (-0.32, 0.33), (-0.32, -0.33))):
        _add_sdf_cylinder_visual(link, f"wheel_{wi}", (wx, wy, 0.13, 1.5708, 0.0, 0.0), 0.13, 0.08, (0.10, 0.11, 0.13, 1.0))


def build_multidomain_theater_sdf(
    *,
    fw_t: np.ndarray,
    fw_p: np.ndarray,
    fw_rot: list[SO3],
    quad_t: np.ndarray,
    quad_p: np.ndarray,
    quad_rot: list[SO3],
    rover_t: np.ndarray,
    rover_xy_yaw: np.ndarray,
    gates: list[GateSpec] | None = None,
    obstacles: list[ObstacleCylinder] | None = None,
    arm_base_pos: Any = (24.5, 4.2, 0.0),
    crate_pos: Any = (25.1, 4.5, 0.22),
    world_name: str = "operation_aegis_theater",
) -> str:
    """generate a self-contained offline gazebo harmonic sdf 1.9 theater with all 4 autonomous systems."""
    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name=world_name)

    physics = ET.SubElement(world, "physics", name="aegis_physics", type="ignored")
    ET.SubElement(physics, "max_step_size").text = "0.004"
    ET.SubElement(physics, "real_time_factor").text = "1.0"

    for filename, sys_name in (
        ("gz-sim-physics-system", "gz::sim::systems::Physics"),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
    ):
        ET.SubElement(world, "plugin", filename=filename, name=sys_name)

    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.62 0.66 0.72 1"
    ET.SubElement(scene, "background").text = "0.11 0.15 0.22 1"
    ET.SubElement(scene, "shadows").text = "true"

    sun = ET.SubElement(world, "light", type="directional", name="sun")
    ET.SubElement(sun, "cast_shadows").text = "true"
    ET.SubElement(sun, "pose").text = "12 0 40 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.95 0.96 0.98 1"
    ET.SubElement(sun, "specular").text = "0.35 0.35 0.35 1"
    ET.SubElement(sun, "direction").text = "-0.42 0.25 -0.87"

    ground = ET.SubElement(world, "model", name="theater_ground")
    ET.SubElement(ground, "static").text = "true"
    glink = ET.SubElement(ground, "link", name="link")
    gcol = ET.SubElement(glink, "collision", name="collision")
    gp = ET.SubElement(ET.SubElement(gcol, "geometry"), "plane")
    ET.SubElement(gp, "normal").text = "0 0 1"
    ET.SubElement(gp, "size").text = "120 120"
    gvis = ET.SubElement(glink, "visual", name="surface")
    vp = ET.SubElement(ET.SubElement(gvis, "geometry"), "plane")
    ET.SubElement(vp, "normal").text = "0 0 1"
    ET.SubElement(vp, "size").text = "120 120"
    _add_sdf_material(gvis, (0.15, 0.18, 0.23, 1.0))

    grid_rgba = (0.28, 0.33, 0.41, 1.0)
    for gx in range(-10, 36, 5):
        _add_sdf_box_visual(glink, f"grid_x_{gx + 20}", (float(gx), 0.0, 0.003, 0.0, 0.0, 0.0), (0.06, 50.0, 0.004), grid_rgba)
    for gy in range(-20, 25, 5):
        _add_sdf_box_visual(glink, f"grid_y_{gy + 25}", (12.0, float(gy), 0.003, 0.0, 0.0, 0.0), (50.0, 0.06, 0.004), grid_rgba)

    # gps-denied canyon corridor walls (x in [9, 20])
    canyon = ET.SubElement(world, "model", name="gps_denied_canyon")
    ET.SubElement(canyon, "static").text = "true"
    clink = ET.SubElement(canyon, "link", name="walls")
    _add_sdf_box_visual(clink, "north_wall", (14.5, 3.6, 2.4, 0.0, 0.0, 0.0), (11.0, 0.45, 4.8), (0.26, 0.30, 0.38, 1.0), with_collision=True)
    _add_sdf_box_visual(clink, "south_wall", (14.5, -3.6, 2.4, 0.0, 0.0, 0.0), (11.0, 0.45, 4.8), (0.26, 0.30, 0.38, 1.0), with_collision=True)

    gate_orange = (0.95, 0.42, 0.10, 1.0)
    for gi, gate in enumerate(gates or []):
        gm = ET.SubElement(world, "model", name=f"gate_{gi}")
        ET.SubElement(gm, "static").text = "true"
        ET.SubElement(gm, "pose").text = f"{_fmt_vec(gate.center)} 0 0 {_fmt(gate.yaw)}"
        gl = ET.SubElement(gm, "link", name="link")
        t = gate.thickness
        hw, hh = 0.5 * gate.width, 0.5 * gate.height
        _add_sdf_box_visual(gl, "left_post", (0.0, hw, 0.0, 0.0, 0.0, 0.0), (t, t, gate.height + t), gate_orange)
        _add_sdf_box_visual(gl, "right_post", (0.0, -hw, 0.0, 0.0, 0.0, 0.0), (t, t, gate.height + t), gate_orange)
        _add_sdf_box_visual(gl, "top_bar", (0.0, 0.0, hh, 0.0, 0.0, 0.0), (t, gate.width + t, t), gate_orange)
        _add_sdf_box_visual(gl, "bottom_bar", (0.0, 0.0, -hh, 0.0, 0.0, 0.0), (t, gate.width + t, t), gate_orange)

    for oi, obs in enumerate(obstacles or []):
        om = ET.SubElement(world, "model", name=f"obstacle_{oi}")
        ET.SubElement(om, "static").text = "true"
        ET.SubElement(om, "pose").text = f"{_fmt(obs.center_xy[0])} {_fmt(obs.center_xy[1])} {_fmt(0.5 * obs.height)} 0 0 0"
        ol = ET.SubElement(om, "link", name="link")
        _add_sdf_cylinder_visual(ol, "pillar", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), obs.radius, obs.height, (0.18, 0.56, 0.68, 1.0))

    # extraction station: 6-dof manipulator pedestal + payload crate
    station = ET.SubElement(world, "model", name="extraction_manipulator")
    ET.SubElement(station, "static").text = "true"
    slink = ET.SubElement(station, "link", name="link")
    ab = np.asarray(arm_base_pos, dtype=np.float64)
    cp = np.asarray(crate_pos, dtype=np.float64)
    _add_sdf_cylinder_visual(slink, "pedestal", (ab[0], ab[1], 0.25, 0.0, 0.0, 0.0), 0.22, 0.50, (0.28, 0.34, 0.44, 1.0))
    _add_sdf_box_visual(slink, "upper_arm", (ab[0] + 0.18, ab[1] + 0.08, 0.68, 0.0, -0.55, 0.35), (0.52, 0.08, 0.08), (0.20, 0.62, 0.90, 1.0))
    _add_sdf_box_visual(slink, "fore_arm", (ab[0] + 0.42, ab[1] + 0.20, 0.56, 0.0, 0.62, 0.35), (0.44, 0.065, 0.065), (0.95, 0.44, 0.12, 1.0))
    _add_sdf_box_visual(slink, "payload_crate", (cp[0], cp[1], cp[2], 0.0, 0.0, 0.25), (0.36, 0.28, 0.24), (0.92, 0.76, 0.18, 1.0))

    # animated trajectories for all 3 mobile vehicles
    _add_trajectory_actor(world, "recon_fixed_wing", fw_t, fw_p, fw_rot, _build_fixed_wing_visuals)
    _add_trajectory_actor(world, "strike_quadrotor", quad_t, quad_p, quad_rot, _build_quad_visuals)

    rover_p = np.column_stack([rover_xy_yaw[:, 0], rover_xy_yaw[:, 1], np.zeros(rover_xy_yaw.shape[0])])
    rover_rots = [SO3.from_euler_zyx(0.0, 0.0, float(th)) for th in rover_xy_yaw[:, 2]]
    _add_trajectory_actor(world, "ground_rover", rover_t, rover_p, rover_rots, _build_rover_visuals)

    return _indent_xml(sdf)


def _win_to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    tail = resolved.as_posix().split(":/", 1)[-1]
    return f"/mnt/{drive}/{tail}"


def launch_gazebo_world(
    sdf_path: str | Path,
    *,
    headless: bool = False,
    iterations: int | None = None,
    wsl_distro: str = "Ubuntu-22.04",
) -> subprocess.Popen[bytes] | subprocess.CompletedProcess[str]:
    """launch gazebo harmonic (`gz sim`) natively or via wsl2 on windows."""
    path = Path(sdf_path).resolve()
    if not path.is_file():
        raise KalmaError(f"sdf file does not exist: {path}")

    args: list[str] = ["gz", "sim", "-r"]
    if headless:
        args.append("-s")
    if iterations is not None:
        args.extend(["--iterations", str(int(iterations))])

    if shutil.which("gz") is not None:
        cmd = [*args, str(path)]
        if iterations is not None:
            return subprocess.run(cmd, capture_output=True, text=True, check=True)
        return subprocess.Popen(cmd)

    if sys.platform == "win32" and shutil.which("wsl") is not None:
        wsl_file = _win_to_wsl_path(path)
        env_prefix = ["env", f"DISPLAY={os.environ.get('DISPLAY', ':0')}"]
        cmd = ["wsl", "-d", wsl_distro, "--", *env_prefix, *args, wsl_file]
        if iterations is not None:
            return subprocess.run(cmd, capture_output=True, text=True, check=True)
        return subprocess.Popen(cmd)

    raise KalmaError("neither native `gz` nor windows `wsl` with gazebo harmonic was found")
