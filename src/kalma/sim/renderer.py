"""pure-python 3d perspective simulator, onboard pinhole fpv hud, and offline html replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from kalma.core.exceptions import KalmaError
from kalma.flight.autonomy import AutonomyLog
from kalma.flight.simulator import FlightLog
from kalma.lie.quaternion import UnitQuaternion
from kalma.lie.se3 import SE3
from kalma.lie.so3 import SO3
from kalma.sim.urdf_sdf import GateSpec, ObstacleCylinder
from kalma.vision.features import fast_corners
from kalma.vision3d.camera import PinholeCamera

# maps rdf optical camera frame (+x right, +y down, +z forward) -> flu body frame
_R_BODY_CAM = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

_SUN_DIR = np.array([0.45, -0.25, 0.86], dtype=np.float64)
_SUN_DIR /= float(np.linalg.norm(_SUN_DIR))
_Z_NEAR = 0.12


def _require_pil() -> tuple[Any, Any, Any]:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise KalmaError("pillow is required for 3d frame rendering; install with pip install 'kalma[viz]'") from exc
    return Image, ImageDraw, ImageFont


def _look_at_pose(cam_pos: np.ndarray, target: np.ndarray) -> SE3:
    fwd = target - cam_pos
    n = float(np.linalg.norm(fwd))
    z_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64) if n < 1e-9 else fwd / n
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(z_cam, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        right /= rn
    down = np.cross(z_cam, right)
    rot_wc = np.column_stack([right, down, z_cam])
    return SE3.from_rt(SO3.from_matrix(rot_wc, check=False), cam_pos)


def _clip_segment_near(p0: np.ndarray, p1: np.ndarray, z_near: float = _Z_NEAR) -> tuple[np.ndarray, np.ndarray] | None:
    d0 = float(p0[2] - z_near)
    d1 = float(p1[2] - z_near)
    if d0 < 0.0 and d1 < 0.0:
        return None
    if d0 >= 0.0 and d1 >= 0.0:
        return p0, p1
    t = d0 / (d0 - d1)
    hit = p0 + t * (p1 - p0)
    return (hit, p1) if d0 < 0.0 else (p0, hit)


def _clip_polygon_near(pts_cam: np.ndarray, z_near: float = _Z_NEAR) -> np.ndarray:
    if pts_cam.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float64)
    out: list[np.ndarray] = []
    n = pts_cam.shape[0]
    for i in range(n):
        curr = pts_cam[i]
        prev = pts_cam[(i - 1) % n]
        c_in = curr[2] >= z_near
        p_in = prev[2] >= z_near
        if c_in:
            if not p_in:
                t = (z_near - prev[2]) / (curr[2] - prev[2])
                out.append(prev + t * (curr - prev))
            out.append(curr)
        elif p_in:
            t = (z_near - prev[2]) / (curr[2] - prev[2])
            out.append(prev + t * (curr - prev))
    return np.array(out, dtype=np.float64) if len(out) >= 3 else np.zeros((0, 3), dtype=np.float64)


def _shade_color(rgb: tuple[int, int, int], normal_world: np.ndarray, ambient: float = 0.42) -> tuple[int, int, int]:
    nn = float(np.linalg.norm(normal_world))
    if nn < 1e-9:
        lam = 0.5
    else:
        lam = max(0.0, float(np.dot(normal_world / nn, _SUN_DIR)))
    factor = min(1.0, ambient + (1.0 - ambient) * lam)
    return (int(round(rgb[0] * factor)), int(round(rgb[1] * factor)), int(round(rgb[2] * factor)))


def _add_box_faces(
    faces: list[tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int] | None]],
    center: np.ndarray,
    size: tuple[float, float, float],
    rot: np.ndarray,
    base_rgb: tuple[int, int, int],
    edge_rgb: tuple[int, int, int] | None = None,
) -> None:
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
    quads = (
        ((0, 3, 2, 1), np.array([0.0, 0.0, -1.0])),
        ((4, 5, 6, 7), np.array([0.0, 0.0, 1.0])),
        ((0, 1, 5, 4), np.array([0.0, -1.0, 0.0])),
        ((2, 3, 7, 6), np.array([0.0, 1.0, 0.0])),
        ((0, 4, 7, 3), np.array([-1.0, 0.0, 0.0])),
        ((1, 2, 6, 5), np.array([1.0, 0.0, 0.0])),
    )
    for idxs, n_loc in quads:
        pts = world[list(idxs)]
        rgb = _shade_color(base_rgb, rot @ n_loc)
        faces.append((pts, rgb, edge_rgb))


def _add_cylinder_faces(
    faces: list[tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int] | None]],
    center: np.ndarray,
    radius: float,
    height: float,
    base_rgb: tuple[int, int, int],
    cap_rgb: tuple[int, int, int] | None = None,
    segments: int = 12,
    rot: np.ndarray | None = None,
) -> None:
    r = np.eye(3, dtype=np.float64) if rot is None else rot
    hh = 0.5 * height
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    bot_local = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(segments, -hh)])
    top_local = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(segments, hh)])
    bot = (r @ bot_local.T).T + center
    top = (r @ top_local.T).T + center
    for i in range(segments):
        j = (i + 1) % segments
        mid_a = 0.5 * (angles[i] + angles[j])
        n_loc = np.array([np.cos(mid_a), np.sin(mid_a), 0.0])
        quad = np.array([bot[i], bot[j], top[j], top[i]])
        faces.append((quad, _shade_color(base_rgb, r @ n_loc), None))
    c_top = cap_rgb if cap_rgb is not None else base_rgb
    faces.append((top, _shade_color(c_top, r @ np.array([0.0, 0.0, 1.0]), ambient=0.58), None))


def _build_scene_faces(
    gates: list[GateSpec],
    obstacles: list[ObstacleCylinder],
    quad_pos: np.ndarray | None = None,
    quad_rot: SO3 | None = None,
    rotor_phase: float = 0.0,
) -> tuple[list[tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int] | None]], list[np.ndarray]]:
    faces: list[tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int] | None]] = []
    landmarks: list[np.ndarray] = []

    gate_orange = (242, 108, 28)
    gate_white = (238, 242, 248)
    leg_gray = (82, 92, 106)
    for gate in gates:
        cy, sy = float(np.cos(gate.yaw)), float(np.sin(gate.yaw))
        rot = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        hw = 0.5 * gate.width
        hh = 0.5 * gate.height
        t = gate.thickness
        for loc_c, sz in (
            (np.array([0.0, hw, 0.0]), (t, t, gate.height + t)),
            (np.array([0.0, -hw, 0.0]), (t, t, gate.height + t)),
            (np.array([0.0, 0.0, hh]), (t, gate.width + t, t)),
            (np.array([0.0, 0.0, -hh]), (t, gate.width + t, t)),
        ):
            _add_box_faces(faces, gate.center + rot @ loc_c, sz, rot, gate_orange, edge_rgb=(120, 48, 12))
        for sy_s in (-hw, hw):
            for sz_s in (-hh, hh):
                corner_w = gate.center + rot @ np.array([0.0, sy_s, sz_s])
                _add_box_faces(faces, corner_w, (t * 1.18, t * 1.18, t * 1.18), rot, gate_white)
                landmarks.append(corner_w)
        bottom_z = float(gate.center[2]) - hh
        if bottom_z > 0.05:
            for sy_s in (-hw, hw):
                leg_c = gate.center + rot @ np.array([0.0, sy_s, -hh - 0.5 * bottom_z])
                _add_box_faces(faces, leg_c, (t * 0.65, t * 0.65, bottom_z), rot, leg_gray)

    for obs in obstacles:
        c = np.array([obs.center_xy[0], obs.center_xy[1], 0.5 * obs.height], dtype=np.float64)
        _add_cylinder_faces(faces, c, obs.radius, obs.height, (46, 146, 174), cap_rgb=(208, 222, 232), segments=10)
        landmarks.append(np.array([obs.center_xy[0], obs.center_xy[1], obs.height]))

    if quad_pos is not None and quad_rot is not None:
        r = quad_rot.as_matrix()
        arm = 0.28
        d = arm / float(np.sqrt(2.0))
        _add_box_faces(faces, quad_pos, (0.20, 0.14, 0.06), r, (38, 46, 58), edge_rgb=(20, 24, 30))
        _add_box_faces(faces, quad_pos + r @ np.array([0.03, 0.0, 0.042]), (0.12, 0.09, 0.028), r, (245, 110, 28))
        rotors = [
            (d, -d, -np.pi / 4.0, (245, 110, 28), (255, 172, 92)),
            (-d, d, 3.0 * np.pi / 4.0, (44, 184, 226), (112, 224, 250)),
            (d, d, np.pi / 4.0, (245, 110, 28), (255, 172, 92)),
            (-d, -d, -3.0 * np.pi / 4.0, (44, 184, 226), (112, 224, 250)),
        ]
        for idx, (rx, ry, yaw_a, arm_rgb, disc_rgb) in enumerate(rotors):
            cy, sy = float(np.cos(yaw_a)), float(np.sin(yaw_a))
            r_arm = r @ np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            _add_box_faces(faces, quad_pos + r @ np.array([0.5 * rx, 0.5 * ry, 0.0]), (arm, 0.028, 0.018), r_arm, arm_rgb)
            pod_c = quad_pos + r @ np.array([rx, ry, 0.012])
            _add_cylinder_faces(faces, pod_c, 0.028, 0.036, (56, 64, 76), segments=8, rot=r)
            disc_c = quad_pos + r @ np.array([rx, ry, 0.036])
            _add_cylinder_faces(faces, disc_c, 0.115, 0.010, disc_rgb, cap_rgb=disc_rgb, segments=10, rot=r)
            bp = rotor_phase * (1.0 if idx < 2 else -1.0)
            cb, sb = float(np.cos(bp)), float(np.sin(bp))
            r_blade = r @ np.array([[cb, -sb, 0.0], [sb, cb, 0.0], [0.0, 0.0, 1.0]])
            _add_box_faces(faces, disc_c + r @ np.array([0.0, 0.0, 0.008]), (0.22, 0.022, 0.006), r_blade, (24, 28, 36))

    return faces, landmarks


def _render_sky_ground_bg(
    width: int,
    height: int,
    cam: PinholeCamera,
    t_cam_world: SE3,
) -> Any:
    Image, _, _ = _require_pil()
    u = np.arange(width, dtype=np.float64)
    v = np.arange(height, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    dir_cam = np.stack([(uu - cam.cx) / cam.fx, (vv - cam.cy) / cam.fy, np.ones_like(uu)], axis=-1)
    r_wc = t_cam_world.rotation.inverse().as_matrix()
    dir_world = dir_cam @ r_wc.T
    dz = dir_world[..., 2]
    norm = np.linalg.norm(dir_world, axis=-1)
    elev = np.clip(dz / np.maximum(norm, 1e-6), -1.0, 1.0)

    img = np.empty((height, width, 3), dtype=np.uint8)
    sky_mask = elev >= 0.0
    t_sky = np.clip(elev, 0.0, 1.0) ** 0.55
    img[..., 0] = np.where(sky_mask, 56.0 - 32.0 * t_sky, 30.0)
    img[..., 1] = np.where(sky_mask, 78.0 - 44.0 * t_sky, 35.0)
    img[..., 2] = np.where(sky_mask, 112.0 - 52.0 * t_sky, 44.0)

    # ground plane shading with subtle horizon fog
    g_mask = ~sky_mask
    fog = np.clip(1.0 + elev * 4.5, 0.0, 1.0)
    img[..., 0] = np.where(g_mask, 32.0 * (1.0 - fog) + 64.0 * fog, img[..., 0])
    img[..., 1] = np.where(g_mask, 38.0 * (1.0 - fog) + 82.0 * fog, img[..., 1])
    img[..., 2] = np.where(g_mask, 48.0 * (1.0 - fog) + 108.0 * fog, img[..., 2])
    return Image.fromarray(img, mode="RGB")


def _draw_3d_line(
    draw: Any,
    cam: PinholeCamera,
    t_cw: SE3,
    p0: np.ndarray,
    p1: np.ndarray,
    color: tuple[int, int, int],
    width: int = 1,
) -> None:
    c0 = t_cw.act(p0)
    c1 = t_cw.act(p1)
    clipped = _clip_segment_near(c0, c1)
    if clipped is None:
        return
    uv = cam.project(np.vstack([clipped[0], clipped[1]]))
    if np.all(np.isfinite(uv)):
        draw.line([(float(uv[0, 0]), float(uv[0, 1])), (float(uv[1, 0]), float(uv[1, 1]))], fill=color, width=width)


def _draw_ground_grid(draw: Any, cam: PinholeCamera, t_cw: SE3, scale: int) -> None:
    for gx in range(-2, 11):
        col = (74, 86, 102) if gx % 2 == 0 else (50, 58, 70)
        _draw_3d_line(draw, cam, t_cw, np.array([gx, -4.5, 0.0]), np.array([gx, 4.5, 0.0]), col, width=max(1, scale))
    for gy in range(-4, 5):
        col = (74, 86, 102) if gy % 2 == 0 else (50, 58, 70)
        _draw_3d_line(draw, cam, t_cw, np.array([-2.0, gy, 0.0]), np.array([10.0, gy, 0.0]), col, width=max(1, scale))
    # origin helipad ring
    ang = np.linspace(0.0, 2.0 * np.pi, 24)
    ring = np.column_stack([0.55 * np.cos(ang), 0.55 * np.sin(ang), np.full(24, 0.006)])
    for i in range(23):
        _draw_3d_line(draw, cam, t_cw, ring[i], ring[i + 1], (238, 116, 36), width=2 * scale)


def _draw_faces_painter(
    draw: Any,
    cam: PinholeCamera,
    t_cw: SE3,
    faces: list[tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int] | None]],
    scale: int,
) -> None:
    sortable: list[tuple[float, list[tuple[float, float]], tuple[int, int, int], tuple[int, int, int] | None]] = []
    for verts_w, rgb, edge_rgb in faces:
        verts_c = (t_cw.rotation.as_matrix() @ verts_w.T).T + t_cw.translation
        clipped = _clip_polygon_near(verts_c)
        if clipped.shape[0] < 3:
            continue
        depth = float(np.mean(clipped[:, 2]))
        uv = cam.project(clipped)
        if not np.all(np.isfinite(uv)):
            continue
        poly = [(float(pt[0]), float(pt[1])) for pt in uv]
        sortable.append((depth, poly, rgb, edge_rgb))

    sortable.sort(key=lambda item: item[0], reverse=True)
    for _, poly, rgb, edge_rgb in sortable:
        draw.polygon(poly, fill=rgb, outline=edge_rgb)
        if edge_rgb is not None and scale > 1:
            draw.line(poly + [poly[0]], fill=edge_rgb, width=scale)


def _draw_fpv_hud(
    draw: Any,
    w: int,
    h: int,
    rot: SO3,
    pos: np.ndarray,
    vel: np.ndarray,
    motors: np.ndarray | None,
    t_s: float,
    track_err: float | None,
    font: Any,
    font_sm: Any,
    label: str,
) -> None:
    hud = (92, 245, 168)
    hud_dim = (56, 170, 120)
    warn = (255, 178, 66)
    cx, cy = w // 2, h // 2

    # top banner bar
    draw.rectangle([(0, 0), (w, 26)], fill=(14, 18, 26))
    draw.text((10, 7), label, fill=(224, 232, 242), font=font)
    err_str = f"err {track_err:.2f}m" if track_err is not None else "sitl"
    draw.text((w - 152, 7), f"t {t_s:4.1f}s | {err_str}", fill=hud, font=font)

    # artificial horizon & pitch ladder from vehicle roll/pitch
    roll, pitch, yaw = rot.to_euler_zyx()
    cr, sr = float(np.cos(-roll)), float(np.sin(-roll))
    ppd = 4.2
    horizon_dy = pitch * (180.0 / np.pi) * ppd

    def rot_pt(dx: float, dy: float) -> tuple[float, float]:
        return (cx + dx * cr - dy * sr, cy + dx * sr + dy * cr)

    draw.line([rot_pt(-90, horizon_dy), rot_pt(-26, horizon_dy)], fill=hud, width=2)
    draw.line([rot_pt(26, horizon_dy), rot_pt(90, horizon_dy)], fill=hud, width=2)
    for deg in (-20, -10, 10, 20):
        dy = horizon_dy - deg * ppd
        if abs(dy) < 110:
            p_l = rot_pt(-38, dy)
            p_r = rot_pt(-18, dy)
            p_l2 = rot_pt(18, dy)
            p_r2 = rot_pt(38, dy)
            draw.line([p_l, p_r], fill=hud_dim, width=1)
            draw.line([p_l2, p_r2], fill=hud_dim, width=1)

    # center boresight reticle
    draw.line([(cx - 16, cy), (cx - 6, cy)], fill=warn, width=2)
    draw.line([(cx + 6, cy), (cx + 16, cy)], fill=warn, width=2)
    draw.line([(cx, cy - 10), (cx, cy - 4)], fill=warn, width=2)
    draw.ellipse([(cx - 2, cy - 2), (cx + 2, cy + 2)], fill=warn)

    # left speed tape & right altitude tape
    spd = float(np.linalg.norm(vel))
    alt = float(pos[2])
    draw.rectangle([(10, cy - 48), (64, cy + 48)], outline=hud_dim, width=1)
    draw.text((16, cy - 62), "spd", fill=hud_dim, font=font_sm)
    draw.text((16, cy - 7), f"{spd:4.1f}", fill=hud, font=font)
    draw.text((16, cy + 8), "m/s", fill=hud_dim, font=font_sm)

    draw.rectangle([(w - 64, cy - 48), (w - 10, cy + 48)], outline=hud_dim, width=1)
    draw.text((w - 56, cy - 62), "alt", fill=hud_dim, font=font_sm)
    draw.text((w - 56, cy - 7), f"{alt:4.2f}", fill=hud, font=font)
    draw.text((w - 56, cy + 8), "m", fill=hud_dim, font=font_sm)

    # yaw badge
    hdg = (np.rad2deg(yaw) + 360.0) % 360.0
    draw.text((cx - 32, 34), f"hdg {hdg:05.1f}", fill=hud, font=font_sm)

    # bottom motor thrust bar graph
    if motors is not None:
        m_arr = np.asarray(motors, dtype=np.float64)
        m_norm = np.clip(m_arr / max(float(np.max(m_arr)), 7.5), 0.0, 1.0)
        bx0 = 14
        by_bot = h - 18
        bar_h = 34
        for mi in range(min(4, m_norm.size)):
            x0 = bx0 + mi * 28
            draw.rectangle([(x0, by_bot - bar_h), (x0 + 18, by_bot)], outline=hud_dim, width=1)
            fh = int(round(bar_h * m_norm[mi]))
            col = (245, 130, 48) if mi in (0, 2) else (56, 198, 240)
            draw.rectangle([(x0 + 1, by_bot - fh), (x0 + 17, by_bot)], fill=col)
            draw.text((x0 + 2, by_bot + 3), f"m{mi}", fill=hud_dim, font=font_sm)


def render_fpv_simulator_frame(
    pos: Any,
    rot: SO3,
    vel: Any,
    *,
    gates: list[GateSpec] | None = None,
    obstacles: list[ObstacleCylinder] | None = None,
    trail_true: np.ndarray | None = None,
    trail_est: np.ndarray | None = None,
    ref_path: np.ndarray | None = None,
    motors: np.ndarray | None = None,
    t_s: float = 0.0,
    track_err: float | None = None,
    chase_pos: np.ndarray | None = None,
    chase_target: np.ndarray | None = None,
    width: int = 960,
    height: int = 440,
    supersample: int = 1,
) -> np.ndarray:
    """render a split-screen (3d chase cam | onboard pinhole fpv + hud) rgb uint8 frame."""
    Image, ImageDraw, ImageFont = _require_pil()
    s = max(1, int(supersample))
    w_left = width // 2 + 20
    w_right = width - w_left
    p = np.asarray(pos, dtype=np.float64)
    v = np.asarray(vel, dtype=np.float64)
    g_list = gates or []
    o_list = obstacles or []

    font = ImageFont.load_default()
    font_sm = font

    # left pane: external shaded 3d chase camera
    wl, hl = w_left * s, height * s
    c_pos = np.array([-2.2, -5.2, 3.5], dtype=np.float64) if chase_pos is None else np.asarray(chase_pos, dtype=np.float64)
    c_tgt = np.array([3.4, 0.0, 1.2], dtype=np.float64) if chase_target is None else np.asarray(chase_target, dtype=np.float64)
    t_wc_chase = _look_at_pose(c_pos, c_tgt)
    t_cw_chase = t_wc_chase.inverse()
    cam_chase = PinholeCamera(fx=0.92 * wl, fy=0.92 * wl, cx=0.5 * wl, cy=0.5 * hl)

    img_l = _render_sky_ground_bg(wl, hl, cam_chase, t_cw_chase)
    draw_l = ImageDraw.Draw(img_l)
    _draw_ground_grid(draw_l, cam_chase, t_cw_chase, s)

    # ground drop shadow of drone and trajectory
    if trail_true is not None and trail_true.shape[0] >= 2:
        for i in range(trail_true.shape[0] - 1):
            a = np.array([trail_true[i, 0], trail_true[i, 1], 0.01])
            b = np.array([trail_true[i + 1, 0], trail_true[i + 1, 1], 0.01])
            _draw_3d_line(draw_l, cam_chase, t_cw_chase, a, b, (22, 26, 34), width=2 * s)
    shadow_c = np.array([p[0], p[1], 0.015], dtype=np.float64)
    ang = np.linspace(0.0, 2.0 * np.pi, 14)
    sh_pts = np.column_stack([shadow_c[0] + 0.28 * np.cos(ang), shadow_c[1] + 0.28 * np.sin(ang), np.full(14, 0.015)])
    sh_cam = (t_cw_chase.rotation.as_matrix() @ sh_pts.T).T + t_cw_chase.translation
    sh_clip = _clip_polygon_near(sh_cam)
    if sh_clip.shape[0] >= 3:
        uv = cam_chase.project(sh_clip)
        if np.all(np.isfinite(uv)):
            draw_l.polygon([(float(q[0]), float(q[1])) for q in uv], fill=(16, 20, 26))

    if ref_path is not None and ref_path.shape[0] >= 2:
        step = max(1, ref_path.shape[0] // 80)
        sub = ref_path[::step]
        for i in range(sub.shape[0] - 1):
            if i % 2 == 0:
                _draw_3d_line(draw_l, cam_chase, t_cw_chase, sub[i], sub[i + 1], (152, 166, 184), width=s)

    if trail_est is not None and trail_est.shape[0] >= 2:
        for i in range(trail_est.shape[0] - 1):
            _draw_3d_line(draw_l, cam_chase, t_cw_chase, trail_est[i], trail_est[i + 1], (74, 212, 126), width=s)

    if trail_true is not None and trail_true.shape[0] >= 2:
        for i in range(trail_true.shape[0] - 1):
            _draw_3d_line(draw_l, cam_chase, t_cw_chase, trail_true[i], trail_true[i + 1], (72, 182, 255), width=2 * s)

    faces_l, _ = _build_scene_faces(g_list, o_list, quad_pos=p, quad_rot=rot, rotor_phase=t_s * 38.0)
    _draw_faces_painter(draw_l, cam_chase, t_cw_chase, faces_l, s)

    # body triad at quadrotor
    rm = rot.as_matrix()
    for axis_i, col in enumerate(((240, 72, 72), (68, 224, 112), (72, 152, 255))):
        _draw_3d_line(draw_l, cam_chase, t_cw_chase, p, p + 0.42 * rm[:, axis_i], col, width=2 * s)

    if s > 1:
        resample = getattr(Image, "Resampling", Image).BILINEAR
        img_l = img_l.resize((w_left, height), resample)
        draw_l = ImageDraw.Draw(img_l)
    draw_l.rectangle([(0, 0), (w_left, 26)], fill=(14, 18, 26))
    draw_l.text((10, 7), "kalma 3d sim | chase camera (eskf + lee se3)", fill=(224, 232, 242), font=font)
    # bottom-left subtle dark pill prevents overlap with orange helipad
    pos_txt = f"pos [{p[0]:4.2f}, {p[1]:4.2f}, {p[2]:4.2f}] m"
    draw_l.rectangle([(6, height - 24), (178, height - 5)], fill=(14, 18, 26))
    draw_l.text((10, height - 20), pos_txt, fill=(176, 194, 214), font=font_sm)

    # right pane: live onboard pinhole fpv camera + fast features + hud
    wr, hr = w_right * s, height * s
    r_wc_fpv = rm @ _R_BODY_CAM
    p_wc_fpv = p + rm @ np.array([0.12, 0.0, 0.03], dtype=np.float64)
    t_cw_fpv = SE3.from_rt(SO3.from_matrix(r_wc_fpv, check=False), p_wc_fpv).inverse()
    cam_fpv = PinholeCamera(fx=0.64 * wr, fy=0.64 * wr, cx=0.5 * wr, cy=0.5 * hr)

    img_r = _render_sky_ground_bg(wr, hr, cam_fpv, t_cw_fpv)
    draw_r = ImageDraw.Draw(img_r)
    _draw_ground_grid(draw_r, cam_fpv, t_cw_fpv, s)
    faces_r, landmarks = _build_scene_faces(g_list, o_list)
    _draw_faces_painter(draw_r, cam_fpv, t_cw_fpv, faces_r, s)

    if s > 1:
        resample = getattr(Image, "Resampling", Image).BILINEAR
        img_r = img_r.resize((w_right, height), resample)
    draw_r = ImageDraw.Draw(img_r)

    # run kalma.vision.fast_corners on a downsampled fpv frame and draw detected keypoints
    resample_sm = getattr(Image, "Resampling", Image).BILINEAR
    small = img_r.convert("L").resize((160, 146), resample_sm)
    kps = fast_corners(np.asarray(small, dtype=np.float64), threshold=28.0, nms_radius=4)
    sx = w_right / 160.0
    sy = height / 146.0
    for r_k, c_k in kps[:24]:
        px, py = float(c_k * sx), float(r_k * sy)
        if 30.0 < py < height - 48.0:
            draw_r.rectangle([(px - 3, py - 3), (px + 3, py + 3)], outline=(92, 245, 168), width=1)

    # mark projected gate corners in view
    cam_fpv_out = PinholeCamera(fx=0.64 * w_right, fy=0.64 * w_right, cx=0.5 * w_right, cy=0.5 * height)
    for lm in landmarks:
        pc = t_cw_fpv.act(lm)
        if pc[2] > 0.4:
            uv = cam_fpv_out.project(pc[None, :])[0]
            ux, uy = float(uv[0]), float(uv[1])
            if 6.0 < ux < w_right - 6.0 and 30.0 < uy < height - 48.0:
                draw_r.ellipse([(ux - 3, uy - 3), (ux + 3, uy + 3)], outline=(255, 224, 96), width=1)

    _draw_fpv_hud(
        draw_r,
        w_right,
        height,
        rot,
        p,
        v,
        motors,
        t_s,
        track_err,
        font,
        font_sm,
        "onboard pinhole fpv | fast + hud",
    )

    canvas = Image.new("RGB", (width, height), (14, 18, 26))
    canvas.paste(img_l, (0, 0))
    canvas.paste(img_r, (w_left, 0))
    sep = ImageDraw.Draw(canvas)
    sep.line([(w_left, 0), (w_left, height)], fill=(58, 72, 92), width=2)
    return np.asarray(canvas, dtype=np.uint8)


def save_fpv_simulator_gif(
    log: FlightLog | AutonomyLog,
    path: str | Path,
    *,
    gates: list[GateSpec] | None = None,
    obstacles: list[ObstacleCylinder] | None = None,
    ref_positions: np.ndarray | None = None,
    n_frames: int = 56,
    fps: int = 15,
    width: int = 960,
    height: int = 440,
    supersample: int = 1,
) -> Path:
    """render a split-screen 3d + onboard fpv hud animated gif from a flight or autonomy log."""
    Image, _, _ = _require_pil()
    fl = log.flight_log if isinstance(log, AutonomyLog) else log
    est_p = log.est_p if isinstance(log, AutonomyLog) else None
    motors_arr = log.motor_thrusts if isinstance(log, AutonomyLog) else None
    idxs = np.linspace(0, fl.t.shape[0] - 1, max(1, n_frames), dtype=int)

    frames = []
    # slight dynamic chase offset keeps drone centered and clear of foreground pillars
    for k in idxs:
        ki = int(k)
        trail_t = fl.p[: ki + 1 : max(1, ki // 60 + 1)]
        trail_e = None if est_p is None else est_p[: ki + 1 : max(1, ki // 60 + 1)]
        err = None if ref_positions is None else float(np.linalg.norm(fl.p[ki] - ref_positions[ki]))
        mot = None if motors_arr is None else motors_arr[ki]
        c_pos = np.array([0.45 * float(fl.p[ki, 0]) - 2.3, -4.7, 3.15], dtype=np.float64)
        c_tgt = np.array([0.55 * float(fl.p[ki, 0]) + 1.4, 0.0, 1.25], dtype=np.float64)
        arr = render_fpv_simulator_frame(
            fl.p[ki],
            fl.rot[ki],
            fl.v[ki],
            gates=gates,
            obstacles=obstacles,
            trail_true=trail_t,
            trail_est=trail_e,
            ref_path=ref_positions,
            motors=mot,
            t_s=float(fl.t[ki]),
            track_err=err,
            chase_pos=c_pos,
            chase_target=c_tgt,
            width=width,
            height=height,
            supersample=supersample,
        )
        frames.append(Image.fromarray(arr, mode="RGB").quantize(colors=256))

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(1, fps)))
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return out


def export_interactive_html(
    log: FlightLog | AutonomyLog,
    path: str | Path,
    *,
    gates: list[GateSpec] | None = None,
    obstacles: list[ObstacleCylinder] | None = None,
    title: str = "kalma 3d flight replay",
    max_frames: int = 240,
) -> Path:
    """export a standalone offline html5 canvas 3d flight & fpv replay (zero cdn dependencies)."""
    fl = log.flight_log if isinstance(log, AutonomyLog) else log
    est_p = log.est_p if isinstance(log, AutonomyLog) else None
    motors_arr = log.motor_thrusts if isinstance(log, AutonomyLog) else None
    n = fl.t.shape[0]
    idxs = np.linspace(0, n - 1, min(n, max_frames), dtype=int)

    frames_json = []
    for k in idxs:
        ki = int(k)
        q = UnitQuaternion.from_so3(fl.rot[ki]).wxyz
        entry: dict[str, Any] = {
            "t": round(float(fl.t[ki]), 3),
            "p": [round(float(x), 3) for x in fl.p[ki]],
            "v": [round(float(x), 3) for x in fl.v[ki]],
            "q": [round(float(x), 5) for x in q],
        }
        if est_p is not None:
            entry["e"] = [round(float(x), 3) for x in est_p[ki]]
        if motors_arr is not None:
            entry["m"] = [round(float(x), 2) for x in motors_arr[ki]]
        frames_json.append(entry)

    gates_json = [
        {
            "c": [round(float(x), 3) for x in g.center],
            "yaw": round(float(g.yaw), 4),
            "w": round(float(g.width), 3),
            "h": round(float(g.height), 3),
        }
        for g in (gates or [])
    ]
    obs_json = [
        {
            "xy": [round(float(o.center_xy[0]), 3), round(float(o.center_xy[1]), 3)],
            "r": round(float(o.radius), 3),
            "h": round(float(o.height), 3),
        }
        for o in (obstacles or [])
    ]

    payload = json.dumps({"frames": frames_json, "gates": gates_json, "obstacles": obs_json}, separators=(",", ":"))
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ margin:0; background:#0e131c; color:#dce4f0; font-family:ui-monospace,Consolas,monospace; display:flex; flex-direction:column; height:100vh; }}
  header {{ padding:10px 16px; background:#141b26; border-bottom:1px solid #263244; display:flex; justify-content:space-between; align-items:center; font-size:13px; }}
  canvas {{ flex:1; width:100%; display:block; cursor:grab; }}
  footer {{ padding:10px 16px; background:#141b26; border-top:1px solid #263244; display:flex; gap:12px; align-items:center; font-size:12px; }}
  button {{ background:#1f2a3a; color:#dce4f0; border:1px solid #354760; padding:5px 12px; cursor:pointer; font-family:inherit; }}
  button.active {{ background:#e86a1f; border-color:#ff944d; color:#fff; }}
  input[type=range] {{ flex:1; accent-color:#4ab8ff; }}
</style>
</head>
<body>
<header>
  <span>{title}</span>
  <span id="hud">t=0.00s</span>
</header>
<canvas id="c"></canvas>
<footer>
  <button id="play" class="active">pause</button>
  <button id="m_orbit" class="active">orbit cam</button>
  <button id="m_chase">chase cam</button>
  <button id="m_fpv">onboard fpv</button>
  <input id="scrub" type="range" min="0" max="{max(0, len(frames_json) - 1)}" value="0">
</footer>
<script>
const DATA = {payload};
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const hud = document.getElementById("hud");
const scrub = document.getElementById("scrub");
let mode = "orbit", playing = true, idx = 0, yaw = -0.85, pitch = 0.42, dist = 8.5, drag = false, lx = 0, ly = 0;
function resize() {{ canvas.width = canvas.clientWidth; canvas.height = canvas.clientHeight; }}
window.addEventListener("resize", resize); resize();
canvas.addEventListener("mousedown", e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener("mouseup", () => drag = false);
window.addEventListener("mousemove", e => {{ if (!drag || mode !== "orbit") return; yaw -= (e.clientX - lx) * 0.008; pitch = Math.max(-0.2, Math.min(1.4, pitch + (e.clientY - ly) * 0.008)); lx = e.clientX; ly = e.clientY; }});
canvas.addEventListener("wheel", e => {{ dist = Math.max(2.5, Math.min(22, dist + e.deltaY * 0.008)); }});
document.getElementById("play").onclick = e => {{ playing = !playing; e.target.textContent = playing ? "pause" : "play"; e.target.classList.toggle("active", playing); }};
for (const m of ["orbit","chase","fpv"]) document.getElementById("m_" + m).onclick = () => {{ mode = m; for (const k of ["orbit","chase","fpv"]) document.getElementById("m_" + k).classList.toggle("active", k === m); }};
scrub.oninput = e => {{ idx = parseInt(e.target.value, 10); }};
function q2r(q) {{ const [w,x,y,z] = q; return [[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]; }}
function mv(m, v) {{ return [m[0][0]*v[0]+m[0][1]*v[1]+m[0][2]*v[2], m[1][0]*v[0]+m[1][1]*v[1]+m[1][2]*v[2], m[2][0]*v[0]+m[2][1]*v[1]+m[2][2]*v[2]]; }}
function norm(v) {{ const n = Math.hypot(v[0],v[1],v[2]) || 1; return [v[0]/n,v[1]/n,v[2]/n]; }}
function cross(a,b) {{ return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }}
function sub(a,b) {{ return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }}
function add(a,b) {{ return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }}
function drawLine(p0, p1, cam, col, w) {{
  const toC = p => {{ const d = sub(p, cam.p); return [d[0]*cam.r[0]+d[1]*cam.r[1]+d[2]*cam.r[2], d[0]*cam.d[0]+d[1]*cam.d[1]+d[2]*cam.d[2], d[0]*cam.f[0]+d[1]*cam.f[1]+d[2]*cam.f[2]]; }};
  let a = toC(p0), b = toC(p1); const zn = 0.15;
  if (a[2] < zn && b[2] < zn) return;
  if (a[2] < zn) {{ const t = (zn - a[2]) / (b[2] - a[2]); a = [a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), zn]; }}
  if (b[2] < zn) {{ const t = (zn - b[2]) / (a[2] - b[2]); b = [b[0]+t*(a[0]-b[0]), b[1]+t*(a[1]-b[1]), zn]; }}
  ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
  ctx.moveTo(cam.cx + cam.fx*a[0]/a[2], cam.cy + cam.fx*a[1]/a[2]);
  ctx.lineTo(cam.cx + cam.fx*b[0]/b[2], cam.cy + cam.fx*b[1]/b[2]); ctx.stroke();
}}
function frame() {{
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#101722"; ctx.fillRect(0, 0, W, H);
  const f = DATA.frames[idx] || {{t:0,p:[0,0,1],v:[0,0,0],q:[1,0,0,0]}};
  const R = q2r(f.q);
  let cp, fwd, right, down;
  if (mode === "orbit") {{
    const tgt = [3.2, 0, 1.2];
    cp = [tgt[0] + dist*Math.cos(pitch)*Math.cos(yaw), tgt[1] + dist*Math.cos(pitch)*Math.sin(yaw), tgt[2] + dist*Math.sin(pitch)];
    fwd = norm(sub(tgt, cp)); right = norm(cross(fwd, [0,0,1])); down = cross(fwd, right);
  }} else if (mode === "chase") {{
    cp = add(f.p, [-1.9, -2.0, 1.2]);
    fwd = norm(sub(f.p, cp)); right = norm(cross(fwd, [0,0,1])); down = cross(fwd, right);
  }} else {{
    cp = add(f.p, mv(R, [0.12, 0, 0.03]));
    fwd = [R[0][0], R[1][0], R[2][0]]; right = [-R[0][1], -R[1][1], -R[2][1]]; down = [-R[0][2], -R[1][2], -R[2][2]];
  }}
  const cam = {{p:cp, f:fwd, r:right, d:down, fx:Math.min(W,H)*0.95, cx:W/2, cy:H/2}};
  for (let gx=-2; gx<=10; gx++) drawLine([gx,-4,0],[gx,4,0],cam,"#283446",1);
  for (let gy=-4; gy<=4; gy++) drawLine([-2,gy,0],[10,gy,0],cam,"#283446",1);
  for (const g of DATA.gates) {{
    const c=g.c, hw=g.w/2, hh=g.h/2, cy=Math.cos(g.yaw), sy=Math.sin(g.yaw);
    const pt=(y,z)=>[c[0]-sy*y, c[1]+cy*y, c[2]+z];
    const p0=pt(-hw,-hh), p1=pt(hw,-hh), p2=pt(hw,hh), p3=pt(-hw,hh);
    drawLine(p0,p1,cam,"#f26c1c",3); drawLine(p1,p2,cam,"#f26c1c",3); drawLine(p2,p3,cam,"#f26c1c",3); drawLine(p3,p0,cam,"#f26c1c",3);
  }}
  for (const o of DATA.obstacles) {{
    drawLine([o.xy[0],o.xy[1],0],[o.xy[0],o.xy[1],o.h],cam,"#2e92ae",8);
  }}
  for (let i=1; i<=idx; i++) {{
    drawLine(DATA.frames[i-1].p, DATA.frames[i].p, cam, "#4ab8ff", 2.5);
    if (DATA.frames[i].e) drawLine(DATA.frames[i-1].e, DATA.frames[i].e, cam, "#4ad47e", 1.5);
  }}
  if (mode !== "fpv") {{
    const arms = [[0.2,-0.2,0],[-0.2,0.2,0],[0.2,0.2,0],[-0.2,-0.2,0]];
    arms.forEach((a,i) => drawLine(f.p, add(f.p, mv(R, a)), cam, (i===0||i===2)?"#f56e1c":"#2cb8e2", 4));
  }}
  const spd = Math.hypot(f.v[0], f.v[1], f.v[2]);
  hud.textContent = `t=${{f.t.toFixed(2)}}s | pos=[${{f.p[0].toFixed(2)}}, ${{f.p[1].toFixed(2)}}, ${{f.p[2].toFixed(2)}}]m | spd=${{spd.toFixed(2)}}m/s`;
  if (playing && DATA.frames.length > 1) {{ idx = (idx + 1) % DATA.frames.length; scrub.value = idx; }}
  requestAnimationFrame(frame);
}}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
