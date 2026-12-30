"""px4 ulog, qgroundcontrol mavlink v2 tlog, ply point-cloud, and obj mesh exporters."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import as_matrix
from kalma.embedded.mavlink import MAVLINK_V2_STX, decode_mavlink_v2, encode_mavlink_v2
from kalma.embedded.ulog import write_ulog
from kalma.flight.autonomy import AutonomyLog
from kalma.flight.quadrotor import QuadrotorParams
from kalma.flight.simulator import FlightLog
from kalma.frames.conventions import R_FRD_FLU, R_NED_ENU, enu_to_ned, flu_to_frd
from kalma.lie.quaternion import UnitQuaternion
from kalma.lie.se3 import SE3
from kalma.sim.urdf_sdf import GateSpec

# official mavlink v2 crc_extra seeds for exported message types
MAVLINK_CRC_EXTRA: dict[int, int] = {
    0: 50,   # heartbeat
    30: 39,  # attitude
    32: 185, # local_position_ned
}

_MAV_TYPE_QUADROTOR = 2
_MAV_AUTOPILOT_PX4 = 12
_MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
_MAV_MODE_FLAG_SAFETY_ARMED = 128
_MAV_STATE_ACTIVE = 4


def _unwrap_flight_log(log: FlightLog | AutonomyLog) -> FlightLog:
    return log.flight_log if isinstance(log, AutonomyLog) else log


def _enu_flu_to_ned_frd_rot(rot_enu_flu: Any) -> Any:
    return R_NED_ENU @ rot_enu_flu @ R_FRD_FLU.inverse()


def export_flight_ulog(
    log: FlightLog | AutonomyLog,
    path: str | Path,
    *,
    params: QuadrotorParams | None = None,
) -> Path:
    """export a kalma flight or autonomy log to a binary px4 .ulg file (ned/frd)."""
    fl = _unwrap_flight_log(log)
    n = fl.t.shape[0]
    ts_us = np.round(fl.t * 1e6).astype(np.uint64)

    p_ned = np.array([enu_to_ned(fl.p[k]) for k in range(n)], dtype=np.float32)
    v_ned = np.array([enu_to_ned(fl.v[k]) for k in range(n)], dtype=np.float32)
    w_frd = np.array([flu_to_frd(fl.omega[k]) for k in range(n)], dtype=np.float32)
    m_frd = np.array([flu_to_frd(fl.moment[k]) for k in range(n)], dtype=np.float32)
    quats = np.array(
        [UnitQuaternion.from_so3(_enu_flu_to_ned_frd_rot(r)).wxyz for r in fl.rot],
        dtype=np.float32,
    )

    topics: dict[str, dict[str, Any]] = {
        "vehicle_local_position": {
            "timestamp": ts_us,
            "x": p_ned[:, 0],
            "y": p_ned[:, 1],
            "z": p_ned[:, 2],
            "vx": v_ned[:, 0],
            "vy": v_ned[:, 1],
            "vz": v_ned[:, 2],
        },
        "vehicle_attitude": {
            "timestamp": ts_us,
            "q_0": quats[:, 0],
            "q_1": quats[:, 1],
            "q_2": quats[:, 2],
            "q_3": quats[:, 3],
        },
        "vehicle_angular_velocity": {
            "timestamp": ts_us,
            "xyz_0": w_frd[:, 0],
            "xyz_1": w_frd[:, 1],
            "xyz_2": w_frd[:, 2],
        },
        "actuator_controls": {
            "timestamp": ts_us,
            "thrust": fl.thrust.astype(np.float32),
            "mx": m_frd[:, 0],
            "my": m_frd[:, 1],
            "mz": m_frd[:, 2],
        },
    }

    if isinstance(log, AutonomyLog):
        est_p_ned = np.array([enu_to_ned(log.est_p[k]) for k in range(n)], dtype=np.float32)
        est_v_ned = np.array([enu_to_ned(log.est_v[k]) for k in range(n)], dtype=np.float32)
        topics["estimator_local_position"] = {
            "timestamp": ts_us,
            "x": est_p_ned[:, 0],
            "y": est_p_ned[:, 1],
            "z": est_p_ned[:, 2],
            "vx": est_v_ned[:, 0],
            "vy": est_v_ned[:, 1],
            "vz": est_v_ned[:, 2],
        }
        motors = np.asarray(log.motor_thrusts, dtype=np.float32)
        topics["actuator_motors"] = {
            "timestamp": ts_us,
            "motor_0": motors[:, 0],
            "motor_1": motors[:, 1],
            "motor_2": motors[:, 2],
            "motor_3": motors[:, 3],
        }

    ulog_params: dict[str, float] | None = None
    if params is not None:
        ulog_params = {
            "MPC_MASS": float(params.mass),
            "MPC_THR_MAX": float(params.max_thrust),
            "SYS_GRAVITY": float(params.gravity),
        }

    blob = write_ulog(topics, params=ulog_params, start_timestamp_us=int(ts_us[0]) if n > 0 else 0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    return out


def export_mavlink_tlog(
    log: FlightLog | AutonomyLog,
    path: str | Path,
    *,
    sys_id: int = 1,
    comp_id: int = 1,
    stride: int = 1,
) -> Path:
    """export flight telemetry to a qgroundcontrol-compatible mavlink v2 .tlog file."""
    if stride < 1:
        raise NumericalError("stride must be >= 1")
    fl = _unwrap_flight_log(log)
    chunks: list[bytes] = []
    seq = 0
    last_hb_t = -1e9

    def emit(ts_us: int, msg_id: int, payload: bytes) -> None:
        nonlocal seq
        frame = encode_mavlink_v2(
            msg_id,
            payload,
            sys_id=sys_id,
            comp_id=comp_id,
            seq=seq,
            crc_extra=MAVLINK_CRC_EXTRA[msg_id],
        )
        seq = (seq + 1) & 0xFF
        chunks.append(struct.pack(">Q", ts_us) + frame)

    for k in range(0, fl.t.shape[0], stride):
        t_s = float(fl.t[k])
        ts_us = int(round(t_s * 1e6))
        t_boot_ms = int(round(t_s * 1e3)) & 0xFFFFFFFF

        if t_s - last_hb_t >= 1.0 - 1e-9:
            hb_payload = struct.pack(
                "<IBBBBB",
                0,  # custom_mode
                _MAV_TYPE_QUADROTOR,
                _MAV_AUTOPILOT_PX4,
                _MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | _MAV_MODE_FLAG_SAFETY_ARMED,
                _MAV_STATE_ACTIVE,
                3,  # mavlink_version
            )
            emit(ts_us, 0, hb_payload)
            last_hb_t = t_s

        r_ned = _enu_flu_to_ned_frd_rot(fl.rot[k])
        roll, pitch, yaw = r_ned.to_euler_zyx()
        w_frd = flu_to_frd(fl.omega[k])
        att_payload = struct.pack(
            "<Iffffff",
            t_boot_ms,
            float(roll),
            float(pitch),
            float(yaw),
            float(w_frd[0]),
            float(w_frd[1]),
            float(w_frd[2]),
        )
        emit(ts_us, 30, att_payload)

        p_ned = enu_to_ned(fl.p[k])
        v_ned = enu_to_ned(fl.v[k])
        pos_payload = struct.pack(
            "<Iffffff",
            t_boot_ms,
            float(p_ned[0]),
            float(p_ned[1]),
            float(p_ned[2]),
            float(v_ned[0]),
            float(v_ned[1]),
            float(v_ned[2]),
        )
        emit(ts_us, 32, pos_payload)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"".join(chunks))
    return out


def parse_mavlink_tlog(path: str | Path) -> list[dict[str, Any]]:
    """parse and crc-verify a mavlink v2 .tlog telemetry file."""
    data = Path(path).read_bytes()
    records: list[dict[str, Any]] = []
    offset = 0
    total = len(data)

    while offset < total:
        if offset + 18 > total:
            raise NumericalError("truncated mavlink tlog record header")
        (ts_us,) = struct.unpack_from(">Q", data, offset)
        offset += 8
        if data[offset] != MAVLINK_V2_STX:
            raise NumericalError(f"invalid mavlink v2 start byte at offset {offset}: {data[offset]:#x}")
        payload_len = data[offset + 1]
        frame_len = 1 + 9 + payload_len + 2
        if offset + frame_len > total:
            raise NumericalError("truncated mavlink tlog frame payload")
        frame = data[offset : offset + frame_len]
        offset += frame_len

        msg_id = frame[7] | (frame[8] << 8) | (frame[9] << 16)
        pkt = decode_mavlink_v2(frame, crc_extra=MAVLINK_CRC_EXTRA.get(msg_id, 0))
        rec: dict[str, Any] = {
            "timestamp_us": int(ts_us),
            "msg_id": msg_id,
            "seq": pkt["seq"],
            "sys_id": pkt["sys_id"],
            "comp_id": pkt["comp_id"],
        }
        payload = pkt["payload"]
        if msg_id == 0 and len(payload) == 9:
            custom_mode, mav_type, autopilot, base_mode, sys_status, mav_ver = struct.unpack("<IBBBBB", payload)
            rec["name"] = "HEARTBEAT"
            rec["fields"] = {
                "custom_mode": custom_mode,
                "type": mav_type,
                "autopilot": autopilot,
                "base_mode": base_mode,
                "system_status": sys_status,
                "mavlink_version": mav_ver,
            }
        elif msg_id == 30 and len(payload) == 28:
            t_ms, roll, pitch, yaw, rs, ps, ys = struct.unpack("<Iffffff", payload)
            rec["name"] = "ATTITUDE"
            rec["fields"] = {
                "time_boot_ms": t_ms,
                "roll": roll,
                "pitch": pitch,
                "yaw": yaw,
                "rollspeed": rs,
                "pitchspeed": ps,
                "yawspeed": ys,
            }
        elif msg_id == 32 and len(payload) == 28:
            t_ms, x, y, z, vx, vy, vz = struct.unpack("<Iffffff", payload)
            rec["name"] = "LOCAL_POSITION_NED"
            rec["fields"] = {
                "time_boot_ms": t_ms,
                "x": x,
                "y": y,
                "z": z,
                "vx": vx,
                "vy": vy,
                "vz": vz,
            }
        else:
            rec["name"] = f"MSG_{msg_id}"
            rec["payload"] = payload
        records.append(rec)

    return records


def export_point_cloud_ply(
    points: Any,
    path: str | Path,
    *,
    colors: Any | None = None,
    normals: Any | None = None,
) -> Path:
    """export (n, 3) points (with optional rgb colors and normals) to ascii .ply."""
    pts = as_matrix(points, cols=3, name="points")
    n = pts.shape[0]
    cols_u8: np.ndarray | None = None
    if colors is not None:
        c_arr = as_matrix(colors, rows=n, cols=3, name="colors")
        if float(np.max(c_arr)) <= 1.0 + 1e-9 and float(np.min(c_arr)) >= 0.0:
            cols_u8 = np.clip(np.round(c_arr * 255.0), 0, 255).astype(np.uint8)
        else:
            cols_u8 = np.clip(np.round(c_arr), 0, 255).astype(np.uint8)

    norms: np.ndarray | None = None
    if normals is not None:
        norms = as_matrix(normals, rows=n, cols=3, name="normals")

    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if norms is not None:
        lines.extend(["property float nx", "property float ny", "property float nz"])
    if cols_u8 is not None:
        lines.extend(["property uchar red", "property uchar green", "property uchar blue"])
    lines.append("end_header")

    for i in range(n):
        parts = [f"{pts[i, 0]:.6f}", f"{pts[i, 1]:.6f}", f"{pts[i, 2]:.6f}"]
        if norms is not None:
            parts.extend([f"{norms[i, 0]:.6f}", f"{norms[i, 1]:.6f}", f"{norms[i, 2]:.6f}"])
        if cols_u8 is not None:
            parts.extend([str(int(cols_u8[i, 0])), str(int(cols_u8[i, 1])), str(int(cols_u8[i, 2]))])
        lines.append(" ".join(parts))

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    return out


def _box_vertices_and_faces(
    center: np.ndarray,
    size: tuple[float, float, float],
    rot: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    local = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    world = (rot @ local.T).T + center
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
    ]
    return world, faces


def export_scene_obj(
    path: str | Path,
    *,
    trajectory: Any | None = None,
    poses: list[SE3] | None = None,
    gates: list[GateSpec] | None = None,
    frustum_scale: float = 0.28,
) -> Path:
    """export gates, camera frustums, and trajectory polyline to wavefront .obj."""
    lines = ["# kalma 3d scene export"]
    v_offset = 1

    for gi, gate in enumerate(gates or []):
        cy, sy = float(np.cos(gate.yaw)), float(np.sin(gate.yaw))
        rot = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        hw = 0.5 * gate.width
        hh = 0.5 * gate.height
        t = gate.thickness
        beams = [
            (np.array([0.0, hw, 0.0]), (t, t, gate.height + t)),
            (np.array([0.0, -hw, 0.0]), (t, t, gate.height + t)),
            (np.array([0.0, 0.0, hh]), (t, gate.width + t, t)),
            (np.array([0.0, 0.0, -hh]), (t, gate.width + t, t)),
        ]
        lines.append(f"o gate_{gi}")
        for local_c, sz in beams:
            verts, faces = _box_vertices_and_faces(gate.center + rot @ local_c, sz, rot)
            for v in verts:
                lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
            for f in faces:
                lines.append(f"f {v_offset + f[0]} {v_offset + f[1]} {v_offset + f[2]} {v_offset + f[3]}")
            v_offset += 8

    if poses:
        s = float(frustum_scale)
        local_frustum = np.array(
            [
                [0.0, 0.0, 0.0],
                [-0.6 * s, -0.45 * s, s],
                [0.6 * s, -0.45 * s, s],
                [0.6 * s, 0.45 * s, s],
                [-0.6 * s, 0.45 * s, s],
            ],
            dtype=np.float64,
        )
        for pi, pose in enumerate(poses):
            lines.append(f"o frustum_{pi}")
            world = (pose.rotation.as_matrix() @ local_frustum.T).T + pose.translation
            for v in world:
                lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
            for tri in ((0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)):
                lines.append(f"f {v_offset + tri[0]} {v_offset + tri[1]} {v_offset + tri[2]}")
            lines.append(f"f {v_offset + 1} {v_offset + 2} {v_offset + 3} {v_offset + 4}")
            v_offset += 5

    if trajectory is not None:
        pts = as_matrix(trajectory, cols=3, name="trajectory")
        lines.append("o trajectory")
        for v in pts:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        if pts.shape[0] >= 2:
            idx_str = " ".join(str(v_offset + i) for i in range(pts.shape[0]))
            lines.append(f"l {idx_str}")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    return out
