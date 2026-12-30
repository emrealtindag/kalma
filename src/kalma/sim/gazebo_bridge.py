"""live closed-loop gazebo harmonic (gz sim 8) sitl bridge via gz-transport13."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

import numpy as np

from kalma.control.geometric import LeeGeometricSE3
from kalma.core.exceptions import KalmaError
from kalma.core.types import ArrayF64
from kalma.embedded.mixer import QuadXMixer
from kalma.estimation.eskf import ESKF
from kalma.flight.quadrotor import QuadrotorParams
from kalma.lie.quaternion import UnitQuaternion
from kalma.lie.so3 import SO3
from kalma.sim.renderer import _draw_fpv_hud, _require_pil
from kalma.sim.urdf_sdf import (
    GateSpec,
    ObstacleCylinder,
    build_gazebo_world_sdf,
    motor_thrusts_to_speeds,
)


@dataclass(frozen=True)
class GazeboSITLLog:
    """recorded state, eskf estimate, motor commands, and camera captures from gz sim."""

    t: ArrayF64
    p: ArrayF64
    v: ArrayF64
    rot: list[SO3]
    omega: ArrayF64
    est_p: ArrayF64
    motor_thrusts: ArrayF64
    motor_speeds: ArrayF64
    chase_frames: list[np.ndarray]
    fpv_frames: list[np.ndarray]
    frame_times: ArrayF64
    frame_rots: list[SO3]
    frame_pos: ArrayF64
    frame_vel: ArrayF64
    frame_motors: ArrayF64


def is_gazebo_available() -> bool:
    """return true if the `gz` cli binary is installed on path."""
    return shutil.which("gz") is not None


def _import_gz_python() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import gz.transport13 as gzt
        from gz.msgs10 import actuators_pb2, image_pb2, imu_pb2, odometry_pb2
    except ImportError as exc:
        raise KalmaError(
            "gz.transport13 and gz.msgs10 python bindings are required for live gazebo sitl"
        ) from exc
    return gzt, actuators_pb2, image_pb2, imu_pb2, odometry_pb2


def _stamp_to_sec(stamp: Any) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nsec)


def _decode_gz_image(msg: Any) -> np.ndarray | None:
    if msg.width <= 0 or msg.height <= 0:
        return None
    expected = msg.width * msg.height * 3
    if len(msg.data) != expected:
        return None
    return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()


def run_gazebo_sitl(
    params: QuadrotorParams,
    controller: LeeGeometricSE3,
    mixer: QuadXMixer,
    reference_fn: Callable[[float], dict[str, Any]],
    *,
    eskf: ESKF | None = None,
    gates: list[GateSpec] | None = None,
    obstacles: list[ObstacleCylinder] | None = None,
    initial_hover_pos: tuple[float, float, float] = (0.0, 0.0, 1.2),
    warmup_duration: float = 1.6,
    duration: float = 7.0,
    arm_length: float = 0.25,
    k_yaw: float = 0.02,
    motor_constant: float = 8.54858e-06,
    max_rot_velocity: float = 1200.0,
    world_name: str = "kalma_arena",
    quad_name: str = "kalma_quad",
    chase_camera_pose: tuple[float, float, float, float, float, float] | None = None,
    render_engine: str = "ogre",
    shadows: bool = False,
    real_time_factor: float = 0.5,
    capture_cameras: bool = True,
    capture_fps: float = 10.0,
    wall_timeout: float = 120.0,
    validate_sdf: bool = True,
    gps_std: float = 0.0,
    use_eskf_feedback: bool = False,
) -> GazeboSITLLog:
    """run closed-loop quadrotor control inside gazebo harmonic (`gz sim`) physics."""
    if not is_gazebo_available():
        raise KalmaError("gazebo harmonic (`gz`) binary not found on path")
    gzt, actuators_pb2, image_pb2, imu_pb2, odometry_pb2 = _import_gz_python()

    sdf_xml = build_gazebo_world_sdf(
        params,
        world_name=world_name,
        quad_name=quad_name,
        quad_pose=(initial_hover_pos[0], initial_hover_pos[1], 0.10, 0.0, 0.0, 0.0),
        arm_length=arm_length,
        k_yaw=k_yaw,
        motor_constant=motor_constant,
        max_rot_velocity=max_rot_velocity,
        gates=gates,
        obstacles=obstacles,
        chase_camera_pose=chase_camera_pose,
        step_dt=0.002,
        real_time_factor=real_time_factor,
        render_engine=render_engine,
        shadows=shadows,
        onboard_camera=capture_cameras,
    )

    with tempfile.NamedTemporaryFile("w", suffix=".sdf", delete=False, encoding="utf-8") as tmp:
        tmp.write(sdf_xml)
        sdf_path = Path(tmp.name)

    proc: subprocess.Popen[bytes] | None = None
    try:
        if validate_sdf:
            chk = subprocess.run(["gz", "sdf", "-k", str(sdf_path)], capture_output=True, text=True)
            if chk.returncode != 0:
                raise KalmaError(f"generated sdf failed validation: {chk.stdout} {chk.stderr}")

        node = gzt.Node()
        cmd_topic = f"/{quad_name}/command/motor_speed"
        odom_topic = f"/{quad_name}/odometry"
        imu_topic = f"/{quad_name}/imu"
        chase_topic = f"/{world_name}/chase_camera"
        fpv_topic = f"/{quad_name}/fpv_camera"
        pub = node.advertise(cmd_topic, actuators_pb2.Actuators)

        lock = threading.Lock()
        shared: dict[str, Any] = {
            "odom": None,
            "imu": None,
            "chase": None,
            "fpv": None,
        }

        def on_odom(msg: Any) -> None:
            t_s = _stamp_to_sec(msg.header.stamp)
            p = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=np.float64)
            q = UnitQuaternion(
                [msg.pose.orientation.w, msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z],
                normalize=True,
            )
            r = q.to_so3()
            v_body = np.array([msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z], dtype=np.float64)
            w_body = np.array([msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z], dtype=np.float64)
            # gazebo OdometryPublisher outputs world pose and body-frame twist
            v_world = r.act(v_body)
            with lock:
                shared["odom"] = (t_s, p, v_world, r, w_body)

        def on_imu(msg: Any) -> None:
            t_s = _stamp_to_sec(msg.header.stamp)
            acc = np.array(
                [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                dtype=np.float64,
            )
            gyr = np.array(
                [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
                dtype=np.float64,
            )
            with lock:
                shared["imu"] = (t_s, acc, gyr)

        def on_chase(msg: Any) -> None:
            arr = _decode_gz_image(msg)
            if arr is not None:
                with lock:
                    shared["chase"] = arr

        def on_fpv(msg: Any) -> None:
            arr = _decode_gz_image(msg)
            if arr is not None:
                with lock:
                    shared["fpv"] = arr

        node.subscribe(odometry_pb2.Odometry, odom_topic, on_odom)
        node.subscribe(imu_pb2.IMU, imu_topic, on_imu)
        if capture_cameras:
            node.subscribe(image_pb2.Image, chase_topic, on_chase)
            node.subscribe(image_pb2.Image, fpv_topic, on_fpv)

        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        if render_engine == "ogre":
            env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

        cmd = ["gz", "sim", "-s", "-r", "--render-engine", render_engine, str(sdf_path)]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ts: list[float] = []
        ps: list[np.ndarray] = []
        vs: list[np.ndarray] = []
        rots: list[SO3] = []
        ws: list[np.ndarray] = []
        est_ps: list[np.ndarray] = []
        m_thrusts_log: list[np.ndarray] = []
        m_speeds_log: list[np.ndarray] = []

        chase_frames: list[np.ndarray] = []
        fpv_frames: list[np.ndarray] = []
        f_times: list[float] = []
        f_rots: list[SO3] = []
        f_pos: list[np.ndarray] = []
        f_vel: list[np.ndarray] = []
        f_mot: list[np.ndarray] = []

        rng = np.random.default_rng(7)
        r_gps = (max(gps_std, 0.02) ** 2) * np.eye(3, dtype=np.float64)
        last_odom_t = -1.0
        last_imu_t = -1.0
        last_gps_t = -1.0
        last_cap_t = -1.0
        t_start: float | None = None
        t_traj_start: float | None = None
        cap_period = 1.0 / max(1.0, capture_fps)
        hover_p = np.asarray(initial_hover_pos, dtype=np.float64)
        t_wall0 = time.monotonic()

        while time.monotonic() - t_wall0 < wall_timeout:
            with lock:
                odom = shared["odom"]
                imu = shared["imu"]
                chase_img = shared["chase"]
                fpv_img = shared["fpv"]

            if odom is None:
                time.sleep(0.01)
                continue

            t_sim, p, v, r, w = odom
            if t_sim <= last_odom_t + 1e-9:
                time.sleep(0.002)
                continue

            if t_start is None:
                t_start = t_sim
            elapsed = t_sim - t_start
            last_odom_t = t_sim

            # update eskf from gazebo imu + odometry position measurements
            if eskf is not None and imu is not None:
                imu_t, acc, gyr = imu
                if imu_t > last_imu_t + 1e-9:
                    dt_imu = 0.004 if last_imu_t < 0.0 else float(np.clip(imu_t - last_imu_t, 0.001, 0.05))
                    last_imu_t = imu_t
                    eskf.predict(acc, gyr, dt_imu)
                if t_sim - last_gps_t >= 0.05:
                    last_gps_t = t_sim
                    z_pos = p if gps_std <= 0.0 else p + rng.normal(0.0, gps_std, size=3)
                    eskf.update_position(z_pos, r_gps)

            if elapsed < warmup_duration:
                ref: dict[str, Any] = {"p_d": hover_p}
                t_traj = -1.0
            else:
                if t_traj_start is None:
                    t_traj_start = t_sim
                t_traj = t_sim - t_traj_start
                if t_traj > duration:
                    break
                ref = reference_fn(t_traj)

            if use_eskf_feedback and eskf is not None and elapsed >= 0.4:
                s_est = eskf.state
                ctrl_p, ctrl_v, ctrl_r = s_est.p, s_est.v, s_est.q.to_so3()
                ctrl_w = w
            else:
                ctrl_p, ctrl_v, ctrl_r, ctrl_w = p, v, r, w

            thrust, moment = controller.compute(
                ctrl_p,
                ctrl_v,
                ctrl_r,
                ctrl_w,
                ref["p_d"],
                v_d=ref.get("v_d", (0.0, 0.0, 0.0)),
                a_d=ref.get("a_d", (0.0, 0.0, 0.0)),
                yaw_d=float(ref.get("yaw_d", 0.0)),
            )
            m_thrusts = mixer.allocate(thrust, moment)
            m_speeds = motor_thrusts_to_speeds(
                m_thrusts, motor_constant=motor_constant, max_rot_velocity=max_rot_velocity
            )
            msg = actuators_pb2.Actuators()
            msg.velocity.extend(m_speeds.tolist())
            pub.publish(msg)

            if t_traj >= 0.0:
                ts.append(t_traj)
                ps.append(p)
                vs.append(v)
                rots.append(r)
                ws.append(w)
                est_ps.append(eskf.state.p.copy() if eskf is not None else p.copy())
                m_thrusts_log.append(m_thrusts)
                m_speeds_log.append(m_speeds)

                if capture_cameras and chase_img is not None and fpv_img is not None:
                    if last_cap_t < 0.0 or t_traj - last_cap_t >= cap_period - 1e-6:
                        last_cap_t = t_traj
                        chase_frames.append(chase_img.copy())
                        fpv_frames.append(fpv_img.copy())
                        f_times.append(t_traj)
                        f_rots.append(r)
                        f_pos.append(p.copy())
                        f_vel.append(v.copy())
                        f_mot.append(m_thrusts.copy())

        if not ts:
            raise KalmaError("gazebo sitl exited without recording flight samples")

        return GazeboSITLLog(
            t=np.asarray(ts, dtype=np.float64),
            p=np.vstack(ps),
            v=np.vstack(vs),
            rot=rots,
            omega=np.vstack(ws),
            est_p=np.vstack(est_ps),
            motor_thrusts=np.vstack(m_thrusts_log),
            motor_speeds=np.vstack(m_speeds_log),
            chase_frames=chase_frames,
            fpv_frames=fpv_frames,
            frame_times=np.asarray(f_times, dtype=np.float64),
            frame_rots=f_rots,
            frame_pos=np.vstack(f_pos) if f_pos else np.zeros((0, 3), dtype=np.float64),
            frame_vel=np.vstack(f_vel) if f_vel else np.zeros((0, 3), dtype=np.float64),
            frame_motors=np.vstack(f_mot) if f_mot else np.zeros((0, 4), dtype=np.float64),
        )
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        sdf_path.unlink(missing_ok=True)


def compose_gazebo_sitl_gif(
    sitl_log: GazeboSITLLog,
    path: str | Path,
    *,
    fps: int = 12,
    header_left: str = "gazebo harmonic 8.15 sitl | dart physics + ogre 3d chase cam",
    header_right: str = "gazebo onboard fpv cam | kalma hud",
) -> Path:
    """compose captured gazebo chase + fpv camera frames with tactical hud into an animated gif."""
    Image, ImageDraw, ImageFont = _require_pil()
    n = min(len(sitl_log.chase_frames), len(sitl_log.fpv_frames))
    if n == 0:
        raise KalmaError("sitl_log contains no captured camera frames")

    font = ImageFont.load_default()
    resample = getattr(Image, "Resampling", Image).BILINEAR
    out_frames = []
    for i in range(n):
        img_l = Image.fromarray(sitl_log.chase_frames[i], mode="RGB")
        img_r = Image.fromarray(sitl_log.fpv_frames[i], mode="RGB")
        if img_r.height != img_l.height:
            new_w = int(round(img_r.width * (img_l.height / img_r.height)))
            img_r = img_r.resize((new_w, img_l.height), resample)

        dl = ImageDraw.Draw(img_l)
        dl.rectangle([(0, 0), (img_l.width, 26)], fill=(14, 18, 26))
        dl.text((10, 7), header_left, fill=(224, 232, 242), font=font)
        p = sitl_log.frame_pos[i]
        dl.rectangle([(6, img_l.height - 24), (178, img_l.height - 5)], fill=(14, 18, 26))
        dl.text((10, img_l.height - 20), f"pos [{p[0]:4.2f}, {p[1]:4.2f}, {p[2]:4.2f}] m", fill=(208, 222, 236), font=font)

        dr = ImageDraw.Draw(img_r)
        _draw_fpv_hud(
            dr,
            img_r.width,
            img_r.height,
            sitl_log.frame_rots[i],
            sitl_log.frame_pos[i],
            sitl_log.frame_vel[i],
            sitl_log.frame_motors[i],
            float(sitl_log.frame_times[i]),
            None,
            font,
            font,
            header_right,
        )

        canvas = Image.new("RGB", (img_l.width + img_r.width, img_l.height), (14, 18, 26))
        canvas.paste(img_l, (0, 0))
        canvas.paste(img_r, (img_l.width, 0))
        ImageDraw.Draw(canvas).line([(img_l.width, 0), (img_l.width, img_l.height)], fill=(58, 72, 92), width=2)
        out_frames.append(canvas.quantize(colors=256))

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(1, fps)))
    out_frames[0].save(
        out,
        save_all=True,
        append_images=out_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return out
