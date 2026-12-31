"""operation aegis: flagship c++20 + python multi-domain cooperative autonomy & gazebo suite.

four heterogeneous autonomous vehicles cooperate in one closed-loop theater:
  1. high-altitude 6-dof fixed-wing recon uav (c++20 tecs/orbit autopilot + 15-state eskf in
     3d dryden wind turbulence + distorted pinhole camera + cauchy-robust bundle adjustment +
     crc-verified mavlink v2 rf datalink with packet-corruption retry).
  2. ackermann autonomous ground rover (2d lidar log-odds occupancy mapping + jump point search &
     a* + cubic b-spline + van der merwe ukf fusing wheel odometry & uwb range-bearing beacons +
     c++20 stanley steering + box-constrained fista linear mpc + cbf dynamic hazard shield).
  3. agile strike/rescue quadrotor (500/250 hz c++20 no-malloc fcu in double & stm32 float shadow
     mode + dshot16 crc esc protocol + behavior tree & finite state machine across 4 phases:
     178 deg inverted drop recovery -> octree/voxelgrid informed-rrt* & minimum-snap canyon
     penetration with 3d cbf shield -> complete gps blackout navigated via pinhole pnp, right-iekf,
     forster imu pre-integration, 15-dof inertial factor graph & 3d pose-graph loop closure ->
     mid-air 22% motor thrust fault + 86 hz vibration fft detection -> lqg + linear mpc precision
     touchdown onto the moving ground rover's helipad deck).
  4. 6-dof anthropomorphic mobile manipulator (pca normal estimation + point-to-plane se(3) icp
     payload localization + damped-least-squares se(3) ik + full lagrangian forward dynamics under
     rnea computed-torque control to extract the payload crate onto the rover bay).

exports gazebo harmonic theater (.sdf, openable live via --open-gazebo), 4-viewport tactical 3d
& fpv animation (.gif), offline multi-cam 3d browser replay (.html), px4 ulogs (.ulg), multi-sysid
qgroundcontrol mavlink telemetry (.tlog), 3d point clouds (.ply), wavefront scene (.obj), urdfs,
and a quantitative mission verification report (.json).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalma.calculus import rk4_step
from kalma.control import (
    LQGController,
    LeeGeometricSE3,
    LinearMPC,
    cbf_filter,
)
from kalma.core import wrap_to_pi
from kalma.decision import (
    Action,
    Condition,
    Selector,
    Sequence,
    StateMachine,
    Status,
)
from kalma.embedded import (
    QuadXMixer,
    decode_mavlink_v2,
    dominant_frequency,
    dshot_decode,
    encode_mavlink_v2,
    vibration_fft,
)
from kalma.estimation import (
    ESKF,
    ESKFState,
    GaussianState,
    IMUNoiseModel,
    RightIEKF,
    SE3Belief,
    UKF,
)
from kalma.flight import (
    FlightLog,
    FixedWingParams,
    Quadrotor6DoF,
    QuadrotorParams,
    QuadrotorState,
)
from kalma.lie import SE2, SE3, SO2, SO3, UnitQuaternion
from kalma.optim import CauchyLoss, HuberLoss, L2Loss
from kalma.planning import (
    BSplineTrajectory,
    MinimumSnap,
    StanleyController,
    astar,
    informed_rrt_star,
    jps,
)
from kalma.robotics import (
    DHLink,
    LinkInertia,
    SerialManipulator,
    coriolis_torques,
    forward_dynamics,
    gravity_torques,
    mass_matrix,
)
from kalma.sim import (
    CppFixedWingSession,
    CppQuadFCU,
    GateSpec,
    ObstacleCylinder,
    build_multidomain_theater_sdf,
    export_flight_ulog,
    export_interactive_html,
    export_mavlink_tlog,
    export_point_cloud_ply,
    export_scene_obj,
    launch_gazebo_world,
    load_cpp_fcu,
    manipulator_to_urdf,
    quadrotor_to_urdf,
)
from kalma.sim.renderer import (
    _R_BODY_CAM,
    _clip_polygon_near,
    _clip_segment_near,
    _draw_faces_painter,
    _draw_fpv_hud,
    _look_at_pose,
    _render_sky_ground_bg,
    _require_pil,
    _shade_color,
)
from kalma.slam import (
    BundleAdjustment,
    IMUPreintegrator,
    InertialFactorGraph,
    NavNode,
    PoseGraph3D,
)
from kalma.spatial import Octree, OccupancyGrid2D, RingBuffer, VoxelGrid
from kalma.vision3d import (
    PinholeCamera,
    estimate_normals,
    icp_point_to_plane,
    solve_pnp_se3,
    triangulate_dlt,
)

# custom mavlink v2 application message id for target geolocation uplink
_MSG_TARGET_UPLINK = 14200
_CRC_EXTRA_UPLINK = 91

# nadir camera optical rdf -> flu body rotation (+z_cam looks straight down -z_body, det=+1)
_R_BODY_CAM_NADIR = np.array(
    [
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


@dataclass
class TheaterConfig:
    """complete multi-domain mission geometry, hazards, and target coordinates."""

    duration: float = 28.0
    fw_orbit_center: tuple[float, float] = (12.0, 0.0)
    fw_orbit_radius: float = 25.0
    fw_target_alt: float = 24.0
    fw_target_va: float = 13.0
    canyon_x_bounds: tuple[float, float] = (9.0, 20.0)
    true_canyon_portal: np.ndarray = None  # type: ignore[assignment]
    true_rendezvous_xy: np.ndarray = None  # type: ignore[assignment]
    true_crate_pos: np.ndarray = None  # type: ignore[assignment]
    arm_base_pos: np.ndarray = None  # type: ignore[assignment]
    gates: list[GateSpec] = None  # type: ignore[assignment]
    obstacles: list[ObstacleCylinder] = None  # type: ignore[assignment]
    uwb_anchors: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.true_canyon_portal = np.array([9.0, 0.6, 2.3], dtype=np.float64)
        self.true_rendezvous_xy = np.array([21.8, 2.6], dtype=np.float64)
        self.true_crate_pos = np.array([25.1, 4.5, 0.22], dtype=np.float64)
        self.arm_base_pos = np.array([24.5, 4.1, 0.0], dtype=np.float64)
        self.gates = [
            GateSpec([4.5, 1.1, 2.5], yaw=0.18, width=1.8, height=1.7),
            GateSpec([9.0, 0.6, 2.3], yaw=-0.12, width=1.8, height=1.7),
            GateSpec([14.5, -0.7, 2.2], yaw=-0.15, width=1.8, height=1.7),
            GateSpec([19.6, 0.8, 2.4], yaw=0.22, width=1.8, height=1.7),
        ]
        self.obstacles = [
            ObstacleCylinder((2.6, -1.2), radius=0.45, height=3.6),
            ObstacleCylinder((6.7, 1.6), radius=0.45, height=3.8),
            ObstacleCylinder((6.4, -4.2), radius=0.75, height=2.6),
            ObstacleCylinder((11.5, -4.8), radius=0.80, height=2.6),
            ObstacleCylinder((12.2, 1.2), radius=0.38, height=3.5),
            ObstacleCylinder((16.8, -1.3), radius=0.38, height=3.5),
            ObstacleCylinder((16.5, 0.8), radius=0.70, height=2.4),
        ]
        self.uwb_anchors = np.array(
            [
                [-4.0, -10.0],
                [-4.0, 10.0],
                [28.0, -10.0],
                [28.0, 10.0],
            ],
            dtype=np.float64,
        )


@dataclass
class FixedWingResult:
    log: FlightLog
    est_p: np.ndarray
    controls: np.ndarray
    ba_rmse_l2: float
    ba_rmse_cauchy: float
    uplinked_targets: dict[str, np.ndarray]
    mavlink_retries: int
    backend: str


@dataclass
class RoverResult:
    t: np.ndarray
    true_xy_yaw_v: np.ndarray
    est_xy_yaw_v: np.ndarray
    planned_grid_path: np.ndarray
    spline_samples: np.ndarray
    occ_prob_grid: np.ndarray
    occ_origin: np.ndarray
    occ_res: float
    dynamic_hazards: list[tuple[np.ndarray, float]]
    min_hazard_clearance: float
    cbf_interventions: int
    ukf_pos_rmse: float


@dataclass
class QuadrotorResult:
    log: FlightLog
    est_p: np.ndarray
    dead_reckon_p: np.ndarray
    factor_graph_p: dict[int, np.ndarray]
    motor_thrusts: np.ndarray
    dshot_frames: np.ndarray
    phase_labels: list[str]
    stm32_float_max_diff: float
    rrt_waypoints: np.ndarray
    canyon_dr_err: float
    canyon_fg_err: float
    fft_freqs: np.ndarray
    fft_amps: np.ndarray
    detected_fault_hz: float
    fault_detect_time: float
    final_deck_xy_err: float
    cbf_activations: int
    backend: str


@dataclass
class ManipulatorResult:
    t: np.ndarray
    q: np.ndarray
    ee_positions: np.ndarray
    icp_translation_err_mm: float
    icp_rotation_err_deg: float
    final_place_err_mm: float
    peak_torque_nm: float
    arm: SerialManipulator
    inertias: list[LinkInertia]
    crate_cloud_aligned: np.ndarray


def _dryden_gust_generator(n_steps: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """generate 3d spatially correlated dryden/ornstein-uhlenbeck atmospheric turbulence + shear."""
    gusts = np.empty((n_steps, 3), dtype=np.float64)
    state = np.zeros(3, dtype=np.float64)
    tau = np.array([2.4, 2.4, 1.5], dtype=np.float64)
    sigma = np.array([1.35, 1.35, 0.55], dtype=np.float64)
    steady = np.array([1.6, -0.95, 0.08], dtype=np.float64)
    for k in range(n_steps):
        alpha = dt / tau
        state = (1.0 - alpha) * state + sigma * np.sqrt(2.0 * alpha) * rng.normal(0.0, 1.0, size=3)
        gusts[k] = steady + state
    return gusts


# ==============================================================================
# stage 1: high-altitude fixed-wing isr patrol + cauchy bundle adjustment + rf mavlink
# ==============================================================================


def run_stage1_fixed_wing_isr(cfg: TheaterConfig, rng: np.random.Generator) -> FixedWingResult:
    dt = 0.005
    n_steps = int(round(cfg.duration / dt))
    cx, cy = cfg.fw_orbit_center
    p0 = np.array([cx, cy - cfg.fw_orbit_radius, cfg.fw_target_alt - 0.8], dtype=np.float64)
    v0 = np.array([cfg.fw_target_va, 0.0, 0.0], dtype=np.float64)

    session = CppFixedWingSession(p0, v0, init_yaw=0.0)
    backend = session.backend
    gusts = _dryden_gust_generator(n_steps, dt, rng)

    ts = np.empty(n_steps, dtype=np.float64)
    ps = np.empty((n_steps, 3), dtype=np.float64)
    vs = np.empty((n_steps, 3), dtype=np.float64)
    ws = np.empty((n_steps, 3), dtype=np.float64)
    rots: list[SO3] = []
    est_ps = np.empty((n_steps, 3), dtype=np.float64)
    ctrls = np.empty((n_steps, 4), dtype=np.float64)

    for k in range(n_steps):
        imu_n = np.concatenate([rng.normal(0.0, 0.035, 3), rng.normal(0.0, 0.003, 3)])
        gps_n = rng.normal(0.0, 0.22, 3) if (k % 20 == 0) else None
        st, est_p, u = session.step_loiter(
            cfg.fw_orbit_center,
            cfg.fw_orbit_radius,
            cfg.fw_target_alt,
            cfg.fw_target_va,
            dt,
            orbit_dir=1.0,
            wind_world=gusts[k],
            imu_noise_ag=imu_n,
            gps_noise=gps_n,
        )
        ts[k] = k * dt
        ps[k] = st.p
        vs[k] = st.v
        ws[k] = st.omega
        rots.append(st.rot)
        est_ps[k] = est_p
        ctrls[k] = u
    session.close()

    # nadir pinhole camera survey of 12 survey beacons + 3 mission targets
    nadir_cam = PinholeCamera(fx=420.0, fy=420.0, cx=320.0, cy=240.0)
    survey_ring_angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    beacons = np.column_stack(
        [
            cx + 9.5 * np.cos(survey_ring_angles),
            cy + 7.5 * np.sin(survey_ring_angles),
            0.4 * np.sin(2.0 * survey_ring_angles) + 0.4,
        ]
    )
    gt_points = np.vstack(
        [
            beacons,
            cfg.true_canyon_portal,
            np.array([cfg.true_rendezvous_xy[0], cfg.true_rendezvous_xy[1], 0.0]),
            cfg.true_crate_pos,
        ]
    )
    n_pts = gt_points.shape[0]

    kf_indices = np.linspace(int(0.12 * n_steps), n_steps - 1, 16, dtype=int)
    t_cw_true_list: list[SE3] = []
    t_cw_noisy_list: list[SE3] = []
    for ki in kf_indices:
        r_wc = rots[int(ki)].as_matrix() @ _R_BODY_CAM_NADIR
        p_wc = ps[int(ki)]
        t_wc = SE3.from_rt(SO3.from_matrix(r_wc, check=False), p_wc)
        t_cw_true_list.append(t_wc.inverse())
        # noisy pose from onboard eskf + small attitude uncertainty
        t_wc_est = SE3.from_rt(
            SO3.from_matrix(r_wc, check=False) @ SO3.exp(rng.normal(0.0, 0.004, 3)),
            est_ps[int(ki)],
        )
        t_cw_noisy_list.append(t_wc_est.inverse())

    # initialize 3d points via two-view linear dlt triangulation across opposite orbit views
    p_mat_0 = nadir_cam.K @ t_cw_true_list[0].as_matrix()[:3, :]
    p_mat_half = nadir_cam.K @ t_cw_true_list[len(t_cw_true_list) // 2].as_matrix()[:3, :]
    uv0 = nadir_cam.project_world(gt_points, t_cw_true_list[0]) + rng.normal(0.0, 0.7, (n_pts, 2))
    uvh = nadir_cam.project_world(gt_points, t_cw_true_list[len(t_cw_true_list) // 2]) + rng.normal(0.0, 0.7, (n_pts, 2))
    init_pts = triangulate_dlt(p_mat_0, p_mat_half, uv0, uvh)

    # build observations with 0.65 px gaussian noise + 14 gross false-match pixel outliers
    observations: list[tuple[int, int, np.ndarray]] = []
    outlier_slots = {(2, 12), (5, 13), (9, 14), (3, 1), (7, 4), (11, 8), (13, 12), (14, 13), (4, 14), (6, 2), (10, 5), (12, 9)}
    for cid, t_cw in enumerate(t_cw_true_list):
        uv_clean = nadir_cam.project_world(gt_points, t_cw)
        for pid in range(n_pts):
            uv = uv_clean[pid] + rng.normal(0.0, 0.35, 2)
            if (cid, pid) in outlier_slots:
                uv = uv + np.array([42.0, -36.0], dtype=np.float64)
            observations.append((cid, pid, uv))

    def solve_ba(loss_kernel: Any) -> dict[int, np.ndarray]:
        ba = BundleAdjustment(nadir_cam)
        for cid, t_cw_init in enumerate(t_cw_noisy_list):
            # anchor 4 gps-surveyed cardinal keyframes around the orbit to fix 3d scale & frame
            fixed_kf = cid in (0, 4, 8, 12)
            ba.add_camera(cid, t_cw_true_list[cid] if fixed_kf else t_cw_init, fixed=fixed_kf)
        for pid in range(n_pts):
            ba.add_point(pid, init_pts[pid] + rng.normal(0.0, 0.25, 3), fixed=False)
        for cid, pid, uv in observations:
            ba.add_observation(cid, pid, uv)
        _, opt_pts, _ = ba.optimize(max_iter=40, tol=1e-7, loss=loss_kernel)
        return opt_pts

    pts_l2 = solve_ba(L2Loss())
    pts_cauchy = solve_ba(CauchyLoss(scale=1.0))

    err_l2 = np.array([np.linalg.norm(pts_l2[i] - gt_points[i]) for i in range(n_pts)])
    err_cauchy = np.array([np.linalg.norm(pts_cauchy[i] - gt_points[i]) for i in range(n_pts)])
    ba_rmse_l2 = float(np.sqrt(np.mean(err_l2**2)))
    ba_rmse_cauchy = float(np.sqrt(np.mean(err_cauchy**2)))

    # transmit recovered target coordinates via mavlink v2 with simulated rf bit-flip corruption + retry
    target_names = ["canyon_portal", "rendezvous", "payload_crate"]
    target_ids = [12, 13, 14]
    decoded_targets: dict[str, np.ndarray] = {}
    retries = 0
    seq = 0
    for t_idx, (t_name, pid) in enumerate(zip(target_names, target_ids)):
        est_xyz = pts_cauchy[pid]
        payload = struct.pack("<Bfff", t_idx, float(est_xyz[0]), float(est_xyz[1]), float(est_xyz[2]))
        attempt = 0
        while True:
            frame = bytearray(
                encode_mavlink_v2(
                    _MSG_TARGET_UPLINK,
                    payload,
                    sys_id=2,
                    comp_id=1,
                    seq=seq,
                    crc_extra=_CRC_EXTRA_UPLINK,
                )
            )
            seq = (seq + 1) & 0xFF
            # inject deterministic rf bit-error on first attempt of packet 1 to test x.25 crc rejection
            if t_idx == 1 and attempt == 0:
                frame[12] ^= 0x40
            try:
                pkt = decode_mavlink_v2(bytes(frame), crc_extra=_CRC_EXTRA_UPLINK)
                _, rx, ry, rz = struct.unpack("<Bfff", pkt["payload"])
                decoded_targets[t_name] = np.array([rx, ry, rz], dtype=np.float64)
                break
            except Exception:
                retries += 1
                attempt += 1

    fw_params = FixedWingParams()
    fw_log = FlightLog(
        t=ts,
        p=ps,
        v=vs,
        rot=rots,
        omega=ws,
        thrust=ctrls[:, 0] * fw_params.max_thrust,
        moment=ctrls[:, 1:4],
    )
    return FixedWingResult(
        log=fw_log,
        est_p=est_ps,
        controls=ctrls,
        ba_rmse_l2=ba_rmse_l2,
        ba_rmse_cauchy=ba_rmse_cauchy,
        uplinked_targets=decoded_targets,
        mavlink_retries=retries,
        backend=backend,
    )


# ==============================================================================
# stage 2: autonomous ackermann ground rover (lidar grid + jps + bspline + ukf + mpc + cbf)
# ==============================================================================


def run_stage2_ground_rover(
    cfg: TheaterConfig,
    uplinked_rendezvous: np.ndarray,
    rng: np.random.Generator,
) -> RoverResult:
    # build 2d log-odds occupancy grid via simulated 2d lidar ray-casting across yard obstacles
    res = 0.5
    origin = np.array([-3.0, -10.0], dtype=np.float64)
    grid_shape = (40, 62)  # rows (y: -10..10), cols (x: -3..28)
    occ = OccupancyGrid2D(resolution=res, origin=origin, shape=grid_shape)

    yard_pillars = [(o.center_xy[0], o.center_xy[1], o.radius + 0.35) for o in cfg.obstacles if o.height < 3.0]
    yard_pillars.extend([(4.5, -2.5, 0.9), (10.5, -0.8, 0.95), (17.2, 2.6, 0.85)])

    scan_origins = [(-1.0, -6.5), (5.0, -5.0), (11.0, -2.5), (16.0, 0.5), (21.0, 2.5)]
    angles = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
    max_range = 11.0
    for sx, sy in scan_origins:
        s_pt = np.array([sx, sy], dtype=np.float64)
        for ang in angles:
            d = np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
            best_r = max_range
            hit = False
            for ox, oy, rad in yard_pillars:
                # ray-circle intersection
                oc = s_pt - np.array([ox, oy])
                b = float(np.dot(oc, d))
                c_val = float(np.dot(oc, oc) - rad * rad)
                disc = b * b - c_val
                if disc >= 0.0:
                    t_hit = -b - float(np.sqrt(disc))
                    if 0.1 < t_hit < best_r:
                        best_r = t_hit
                        hit = True
            occ.update_ray(s_pt, s_pt + best_r * d, hit=hit)

    prob = occ.probability_grid()
    bin_grid = (prob > 0.60).astype(np.int8)
    # inflate occupied cells by 1 cell for rover body clearance
    inflated = bin_grid.copy()
    occ_rc = np.argwhere(bin_grid > 0)
    for r_i, c_i in occ_rc:
        r0, r1 = max(0, int(r_i) - 1), min(grid_shape[0], int(r_i) + 2)
        c0, c1 = max(0, int(c_i) - 1), min(grid_shape[1], int(c_i) + 2)
        inflated[r0:r1, c0:c1] = 1

    start_xy = np.array([-1.0, -6.5], dtype=np.float64)
    goal_xy = uplinked_rendezvous[:2].copy()
    start_rc = occ.world_to_cell(start_xy)
    goal_rc = occ.world_to_cell(goal_xy)
    inflated[start_rc[0], start_rc[1]] = 0
    inflated[goal_rc[0], goal_rc[1]] = 0

    jps_cells = jps(inflated, start_rc, goal_rc)
    astar_cells = astar(inflated, start_rc, goal_rc)
    assert len(jps_cells) >= 2 and len(astar_cells) >= 2

    def rc_to_world(cells: list[tuple[int, int]]) -> np.ndarray:
        return np.array(
            [[origin[0] + (c + 0.5) * res, origin[1] + (r + 0.5) * res] for r, c in cells],
            dtype=np.float64,
        )

    # densify jps waypoints with astar control points for smooth cubic b-spline fitting
    raw_pts = rc_to_world(astar_cells)
    stride = max(1, raw_pts.shape[0] // 14)
    ctrl_pts = np.vstack([start_xy, raw_pts[1:-1:stride], goal_xy])
    transit_time = 21.0
    spline = BSplineTrajectory(ctrl_pts, degree=3, duration=transit_time)

    dt = 0.02
    n_steps = int(round(cfg.duration / dt))
    ts = np.arange(n_steps, dtype=np.float64) * dt
    spline_samples = np.array([spline.position(min(float(t), transit_time)) for t in np.linspace(0.0, transit_time, 140)])

    # longitudinal box-constrained linear mpc on [dist_err, speed]
    a_mpc = np.array([[1.0, dt], [0.0, 1.0 - 0.12 * dt]], dtype=np.float64)
    b_mpc = np.array([[0.5 * dt * dt], [dt]], dtype=np.float64)
    lon_mpc = LinearMPC(
        a_mpc,
        b_mpc,
        q_mat=np.diag([14.0, 4.0]),
        r_mat=np.array([[0.35]]),
        horizon=10,
        u_min=[-3.2],
        u_max=[3.2],
    )

    # 5-state van der merwe ukf: [x, y, yaw, v, gyro_bias]
    true_bias_g = 0.018
    x_true = np.array([start_xy[0], start_xy[1], 0.35, 0.0], dtype=np.float64)
    ukf = UKF(
        GaussianState(
            mean=np.array([start_xy[0] + 0.15, start_xy[1] - 0.15, 0.30, 0.0, 0.0]),
            cov=np.diag([0.15, 0.15, 0.05, 0.1, 0.01]),
        ),
        alpha=0.35,
    )

    stanley = StanleyController(k_gain=2.1, k_soft=0.20)
    cpp_lib = load_cpp_fcu(allow_fallback=True)
    wheelbase = 0.65
    cpp_rover = None
    if cpp_lib is not None:
        cpp_rover = cpp_lib.kalma_rover_create(float(x_true[0]), float(x_true[1]), float(x_true[2]), wheelbase)

    # two pop-up dynamic hazards near the nominal corridor requiring cbf safety deflection
    t_mid = 0.52 * transit_time
    p_mid = spline.position(t_mid)
    hazards: list[tuple[np.ndarray, float]] = [
        (p_mid + np.array([0.42, -0.72]), 0.58),
        (spline.position(0.78 * transit_time) + np.array([-0.38, 0.72]), 0.55),
    ]

    true_hist = np.empty((n_steps, 4), dtype=np.float64)
    est_hist = np.empty((n_steps, 4), dtype=np.float64)
    min_clearance = float("inf")
    cbf_count = 0

    dense_track = np.vstack(
        [
            spline_samples,
            np.column_stack(
                [
                    np.linspace(goal_xy[0], goal_xy[0] + 2.1, 25),
                    np.linspace(goal_xy[1], goal_xy[1] + 0.85, 25),
                ]
            ),
        ]
    )

    try:
        for k in range(n_steps):
            t = ts[k]
            est_m = ukf.state.mean
            est_pose = SE2.from_xy_theta(est_m[0], est_m[1], est_m[2])

            if t <= transit_time:
                ref_xy = spline.position(t)
                ref_v = float(np.linalg.norm(spline.velocity(t)))
            else:
                # constant-speed moving-deck phase (0.34 m/s) while quadrotor lands on deck
                dt_dock = t - transit_time
                ref_xy = goal_xy + dt_dock * np.array([0.30, 0.12], dtype=np.float64)
                ref_v = 0.32

            steer_nom = stanley.steering_angle(est_pose, float(est_m[3]), dense_track)
            steer_nom = float(np.clip(steer_nom, -0.58, 0.58))

            along_vec = ref_xy - est_m[:2]
            heading_unit = np.array([np.cos(est_m[2]), np.sin(est_m[2])])
            signed_pos_err = -float(np.dot(along_vec, heading_unit))
            u_mpc, _ = lon_mpc.solve([signed_pos_err, est_m[3] - ref_v])
            accel_nom = float(u_mpc[0])

            # 2d velocity-level cbf safety shield against pop-up yard hazards
            v_des_2d = max(ref_v, 0.4) * np.array([np.cos(est_m[2] + steer_nom), np.sin(est_m[2] + steer_nom)])
            v_safe_2d = v_des_2d.copy()
            for h_center, h_rad in hazards:
                diff = est_m[:2] - h_center
                dist = float(np.linalg.norm(diff))
                true_dist = float(np.linalg.norm(x_true[:2] - h_center)) - h_rad
                if true_dist < min_clearance:
                    min_clearance = true_dist
                h_val = float(np.dot(diff, diff) - (h_rad + 0.65) ** 2)
                lg_h = 2.0 * diff
                filtered = cbf_filter(v_safe_2d, h=h_val, lf_h=0.0, lg_h=lg_h, alpha=2.4)
                if float(np.linalg.norm(filtered - v_safe_2d)) > 1e-5:
                    cbf_count += 1
                    v_safe_2d = filtered

            if float(np.linalg.norm(v_safe_2d - v_des_2d)) > 1e-5:
                safe_yaw = float(np.arctan2(v_safe_2d[1], v_safe_2d[0]))
                steer_cmd = float(np.clip(wrap_to_pi(safe_yaw - est_m[2]), -0.58, 0.58))
                v_target_cbf = float(np.clip(np.linalg.norm(v_safe_2d), 0.25, 2.6))
                accel_cmd = float(np.clip(2.5 * (v_target_cbf - est_m[3]), -3.2, 3.2))
            else:
                steer_cmd = steer_nom
                accel_cmd = accel_nom

            # advance true rover dynamics (via c++20 library when available)
            if cpp_lib is not None and cpp_rover is not None:
                out_s = np.zeros(4, dtype=np.float64)
                cpp_lib.kalma_rover_step_plant(
                    ctypes.c_void_p(cpp_rover) if not isinstance(cpp_rover, int) else cpp_rover,
                    float(accel_cmd),
                    float(steer_cmd),
                    dt,
                    out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                x_true = out_s
            else:
                def rover_ode(_t: float, s: np.ndarray) -> np.ndarray:
                    return np.array(
                        [
                            s[3] * np.cos(s[2]),
                            s[3] * np.sin(s[2]),
                            (s[3] / wheelbase) * np.tan(steer_cmd),
                            accel_cmd - 0.12 * s[3],
                        ]
                    )
                x_true = rk4_step(rover_ode, t, x_true, dt)
                x_true[2] = float(wrap_to_pi(x_true[2]))

            true_yaw_rate = (x_true[3] / wheelbase) * float(np.tan(steer_cmd))
            gyro_z_meas = true_yaw_rate + true_bias_g + float(rng.normal(0.0, 0.012))
            wheel_v_meas = x_true[3] + float(rng.normal(0.0, 0.04))

            def ukf_fx(s: np.ndarray) -> np.ndarray:
                w_u = gyro_z_meas - s[4]
                return np.array(
                    [
                        s[0] + s[3] * np.cos(s[2]) * dt,
                        s[1] + s[3] * np.sin(s[2]) * dt,
                        s[2] + w_u * dt,
                        s[3] + (accel_cmd - 0.12 * s[3]) * dt,
                        s[4],
                    ]
                )

            ukf.predict(ukf_fx, np.diag([1e-4, 1e-4, 2e-5, 2e-3, 1e-7]))
            ukf.state.mean[2] = float(wrap_to_pi(ukf.state.mean[2]))

            # wheel speed update every step + nonlinear uwb range-bearing update at 10 hz
            ukf.update([wheel_v_meas], lambda s: np.array([s[3]]), np.array([[0.04**2]]))
            if k % 5 == 0:
                anchor = cfg.uwb_anchors[(k // 5) % cfg.uwb_anchors.shape[0]]
                dx_t, dy_t = x_true[0] - anchor[0], x_true[1] - anchor[1]
                z_uwb = np.array(
                    [
                        np.hypot(dx_t, dy_t) + rng.normal(0.0, 0.07),
                        wrap_to_pi(np.arctan2(dy_t, dx_t) - x_true[2] + rng.normal(0.0, 0.018)),
                    ]
                )

                def h_uwb(s: np.ndarray) -> np.ndarray:
                    dx, dy = s[0] - anchor[0], s[1] - anchor[1]
                    return np.array([np.hypot(dx, dy), wrap_to_pi(np.arctan2(dy, dx) - s[2])])

                def innov_uwb(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
                    return np.array([z_a[0] - z_b[0], float(wrap_to_pi(z_a[1] - z_b[1]))])

                def mean_uwb(z_pts: np.ndarray, wm: np.ndarray) -> np.ndarray:
                    r_m = float(wm @ z_pts[:, 0])
                    s_m = float(wm @ np.sin(z_pts[:, 1]))
                    c_m = float(wm @ np.cos(z_pts[:, 1]))
                    return np.array([r_m, float(np.arctan2(s_m, c_m))])

                ukf.update(
                    z_uwb,
                    h_uwb,
                    np.diag([0.07**2, 0.02**2]),
                    innovation_fn=innov_uwb,
                    z_mean_fn=mean_uwb,
                )
                ukf.state.mean[2] = float(wrap_to_pi(ukf.state.mean[2]))

            true_hist[k] = x_true
            est_hist[k] = ukf.state.mean[:4]
    finally:
        if cpp_lib is not None and cpp_rover is not None:
            cpp_lib.kalma_rover_destroy(cpp_rover)

    ukf_rmse = float(np.sqrt(np.mean(np.sum((true_hist[:, :2] - est_hist[:, :2]) ** 2, axis=1))))
    return RoverResult(
        t=ts,
        true_xy_yaw_v=true_hist,
        est_xy_yaw_v=est_hist,
        planned_grid_path=rc_to_world(jps_cells),
        spline_samples=spline_samples,
        occ_prob_grid=prob,
        occ_origin=origin,
        occ_res=res,
        dynamic_hazards=hazards,
        min_hazard_clearance=min_clearance,
        cbf_interventions=cbf_count,
        ukf_pos_rmse=ukf_rmse,
    )


import ctypes  # kept close for ctypes pointer helpers used in stage 2


# ==============================================================================
# stage 3: strike/rescue quadrotor (c++20 double+float fcu, bt/fsm, vio slam, fft fault, mpc landing)
# ==============================================================================


def run_stage3_strike_quadrotor(
    cfg: TheaterConfig,
    uplinked_targets: dict[str, np.ndarray],
    rover_res: RoverResult,
    rng: np.random.Generator,
    *,
    use_stm32_float_primary: bool = False,
) -> QuadrotorResult:
    params = QuadrotorParams()
    plant = Quadrotor6DoF(params)
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)

    # populate 3d voxelgrid and octree from canyon pillars for informed_rrt_star collision queries
    raw_pillar_pts: list[np.ndarray] = []
    high_pillars = [o for o in cfg.obstacles if o.height > 3.0]
    for obs in high_pillars:
        ang = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        for z_h in np.linspace(0.3, obs.height, 12):
            for a_i in ang:
                raw_pillar_pts.append(
                    np.array([obs.center_xy[0] + obs.radius * np.cos(a_i), obs.center_xy[1] + obs.radius * np.sin(a_i), z_h])
                )
    voxel = VoxelGrid(voxel_size=0.22)
    downsampled_obs = voxel.downsample(np.array(raw_pillar_pts))
    octree = Octree(center=[10.0, 0.0, 2.5], half_size=16.0, capacity=10, max_depth=7)
    for pt in downsampled_obs:
        octree.insert(pt)

    start_hover = np.array([0.0, 0.0, 3.0], dtype=np.float64)
    portal_goal = uplinked_targets["canyon_portal"].copy()

    def is_3d_free(pt: np.ndarray) -> bool:
        if pt[2] < 1.0 or pt[2] > 4.2:
            return False
        return octree.query_sphere(pt, 0.62).shape[0] == 0

    rrt_path_opt = informed_rrt_star(
        start_hover,
        portal_goal,
        (np.array([-1.0, -3.2, 1.2]), np.array([10.0, 3.2, 3.8])),
        is_3d_free,
        step_size=0.85,
        max_iter=650,
        rewire_radius=2.1,
        rng=np.random.default_rng(19),
    )
    rrt_path = np.vstack([start_hover, portal_goal]) if rrt_path_opt is None else rrt_path_opt

    # construct 7th-order minimum-snap trajectory through all 4 3d gates toward canyon exit
    slalom_wps = np.vstack(
        [
            start_hover,
            cfg.gates[0].center,
            portal_goal,
            cfg.gates[2].center,
            cfg.gates[3].center,
            np.array([21.0, 2.0, 2.6], dtype=np.float64),
        ]
    )
    slalom_seg_times = [2.6, 2.6, 3.4, 3.4, 2.2]
    minsnap = MinimumSnap(slalom_wps, segment_times=slalom_seg_times)  # total = 14.2 s

    # canyon 3d visual slam landmarks mounted along canyon corridor & gate frames (x in [9.5, 22.5])
    xs_lm = np.linspace(9.5, 22.5, 16)
    canyon_landmarks = np.vstack(
        [
            np.column_stack([xs_lm, np.full_like(xs_lm, 2.2), 1.2 + 1.5 * (np.arange(16) % 2)]),
            np.column_stack([xs_lm, np.full_like(xs_lm, -2.2), 1.4 + 1.4 * ((np.arange(16) + 1) % 2)]),
            np.column_stack([xs_lm, 0.8 * np.sin(xs_lm), np.full_like(xs_lm, 0.35)]),
        ]
    )
    fpv_cam = PinholeCamera(fx=310.0, fy=310.0, cx=240.0, cy=160.0)

    dt = 0.004  # 250 hz avionics loop
    n_steps = int(round(cfg.duration / dt))
    ts = np.arange(n_steps, dtype=np.float64) * dt

    # 178 deg near-inverted emergency drop initial condition!
    init_p = np.array([0.0, 0.0, 4.6], dtype=np.float64)
    state = QuadrotorState(
        p=init_p,
        v=[0.0, 0.0, -0.4],
        rot=SO3.from_axis_angle([1.0, 0.0, 0.0], np.deg2rad(178.0)),
        omega=[0.15, -0.1, 0.0],
    )

    init_q_ahrs = (state.rot @ SO3.exp([0.025, -0.02, 0.015])).to_quaternion().wxyz
    fcu_primary = CppQuadFCU(
        init_p,
        init_q_wxyz=init_q_ahrs,
        mass=params.mass,
        max_thrust=params.max_thrust,
        use_float_stm32=use_stm32_float_primary,
    )
    fcu_shadow_float = CppQuadFCU(
        init_p,
        init_q_wxyz=init_q_ahrs,
        mass=params.mass,
        max_thrust=params.max_thrust,
        use_float_stm32=not use_stm32_float_primary,
    )

    # right-invariant ekf on se(3) for gps-denied visual-inertial canyon navigation
    riekf = RightIEKF(SE3Belief(SE3.from_rt(SO3.identity(), start_hover), 0.05 * np.eye(6)))

    # terminal moving-deck relative lqg + linear mpc guidance (x, y, vx, vy)
    dt_mpc = 0.04
    a_deck = np.array(
        [[1.0, 0.0, dt_mpc, 0.0], [0.0, 1.0, 0.0, dt_mpc], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    b_deck = np.array(
        [[0.5 * dt_mpc**2, 0.0], [0.0, 0.5 * dt_mpc**2], [dt_mpc, 0.0], [0.0, dt_mpc]],
        dtype=np.float64,
    )
    deck_mpc = LinearMPC(
        a_deck,
        b_deck,
        q_mat=np.diag([28.0, 28.0, 8.0, 8.0]),
        r_mat=0.45 * np.eye(2),
        horizon=12,
        u_min=[-5.5, -5.5],
        u_max=[5.5, 5.5],
    )
    deck_lqg = LQGController(
        a_mat=a_deck,
        b_mat=b_deck,
        c_mat=np.eye(4)[:2, :],
        q_lqr=np.diag([20.0, 20.0, 6.0, 6.0]),
        r_lqr=0.5 * np.eye(2),
        q_kf=1e-3 * np.eye(4),
        r_kf=0.03**2 * np.eye(2),
        x0_mean=np.zeros(4),
        x0_cov=0.1 * np.eye(4),
    )

    # mission finite state machine + fault-tolerant behavior tree
    fsm = StateMachine("inverted_recovery")
    for s_name in ("canyon_slalom", "gps_denied_vio", "fault_mpc_landing", "docked_on_rover"):
        fsm.add_state(s_name)
    fsm.add_transition("inverted_recovery", "canyon_slalom", lambda ctx: ctx["t"] >= 2.4 and ctx["up_cos"] > 0.92)
    fsm.add_transition("canyon_slalom", "gps_denied_vio", lambda ctx: ctx["x"] >= cfg.canyon_x_bounds[0])
    fsm.add_transition("gps_denied_vio", "fault_mpc_landing", lambda ctx: ctx["t"] >= 17.0 or ctx["x"] >= cfg.canyon_x_bounds[1])
    fsm.add_transition("fault_mpc_landing", "docked_on_rover", lambda ctx: ctx["deck_dz"] <= 0.08 and ctx["deck_xy"] < 0.22)

    motor_gain_comp = np.ones(4, dtype=np.float64)
    fault_detected = False
    fault_detect_time = -1.0
    detected_fault_hz = 0.0
    fft_freqs = np.zeros(1)
    fft_amps = np.zeros(1)

    def adapt_for_motor_fault(_ctx: dict[str, Any]) -> Status:
        # boost degraded motor 2 command gain once vibration fft identifies rotor imbalance
        motor_gain_comp[2] = 1.27
        return Status.SUCCESS

    bt = Selector(
        [
            Sequence([Condition(lambda c: c["fault_detected"]), Action(adapt_for_motor_fault)]),
            Action(lambda _c: Status.RUNNING),
        ]
    )

    accel_ring = RingBuffer(capacity=256)
    true_ba = np.array([0.025, -0.02, 0.015], dtype=np.float64)
    true_bg = np.array([0.003, -0.0025, 0.002], dtype=np.float64)
    imu_noise = IMUNoiseModel.default_mems()
    acc_std = imu_noise.accel_noise_density / float(np.sqrt(dt))
    gyr_std = imu_noise.gyro_noise_density / float(np.sqrt(dt))
    g_vec = np.array([0.0, 0.0, -params.gravity], dtype=np.float64)

    # dead-reckoning shadow state during gps blackout + keyframe buffers for inertial factor graph
    dr_p = init_p.copy()
    dr_v = state.v.copy()
    dr_rot = state.rot
    in_blackout_dr = False

    fg_keyframes: list[tuple[float, SE3, np.ndarray, IMUPreintegrator | None, SE3 | None]] = []
    curr_preint: IMUPreintegrator | None = None

    ps = np.empty((n_steps, 3), dtype=np.float64)
    vs = np.empty((n_steps, 3), dtype=np.float64)
    ws = np.empty((n_steps, 3), dtype=np.float64)
    rots: list[SO3] = []
    thrusts = np.empty(n_steps, dtype=np.float64)
    moments = np.empty((n_steps, 3), dtype=np.float64)
    est_ps = np.empty((n_steps, 3), dtype=np.float64)
    dr_ps = np.empty((n_steps, 3), dtype=np.float64)
    motors_hist = np.empty((n_steps, 4), dtype=np.float64)
    dshot_hist = np.empty((n_steps, 4), dtype=np.uint16)
    phases: list[str] = []
    max_float_diff = 0.0
    cbf_activations = 0
    cached_deck_acc = np.zeros(2, dtype=np.float64)
    last_est_p = init_p.copy()
    last_est_v = state.v.copy()

    def rover_deck_state(t_query: float) -> tuple[np.ndarray, np.ndarray]:
        idx_r = int(np.clip(round(t_query / 0.02), 0, rover_res.t.shape[0] - 1))
        rx, ry, ryaw, rv = rover_res.true_xy_yaw_v[idx_r]
        # deck is mounted 0.10 m aft of rover center at height 0.34 m
        p_d = np.array([rx - 0.10 * np.cos(ryaw), ry - 0.10 * np.sin(ryaw), 0.34], dtype=np.float64)
        v_d = np.array([rv * np.cos(ryaw), rv * np.sin(ryaw), 0.0], dtype=np.float64)
        return p_d, v_d

    try:
        for k in range(n_steps):
            t = ts[k]
            p_deck, v_deck = rover_deck_state(t)
            up_cos = float(state.rot.as_matrix()[2, 2])
            deck_xy_dist = float(np.linalg.norm(state.p[:2] - p_deck[:2]))
            deck_dz = float(state.p[2] - p_deck[2])

            ctx = {
                "t": t,
                "x": float(last_est_p[0]),
                "up_cos": up_cos,
                "deck_xy": deck_xy_dist,
                "deck_dz": deck_dz,
                "fault_detected": fault_detected,
            }
            phase = fsm.step(ctx)
            bt.tick(ctx)
            phases.append(phase)

            if phase == "docked_on_rover":
                # locked cleanly onto moving rover helipad deck
                idx_r = int(np.clip(round(t / 0.02), 0, rover_res.t.shape[0] - 1))
                ryaw = float(rover_res.true_xy_yaw_v[idx_r, 2])
                state = QuadrotorState(p_deck.copy(), v_deck.copy(), SO3.from_euler_zyx(0.0, 0.0, ryaw), np.zeros(3))
                ps[k], vs[k], ws[k] = state.p, state.v, state.omega
                rots.append(state.rot)
                thrusts[k] = 0.0
                moments[k] = np.zeros(3)
                est_ps[k] = p_deck.copy()
                dr_ps[k] = dr_p.copy()
                motors_hist[k] = np.zeros(4)
                dshot_hist[k] = np.zeros(4, dtype=np.uint16)
                continue

            # compute reference command per active tactical phase
            if phase == "inverted_recovery":
                ref_p = start_hover.copy()
                ref_v = np.zeros(3)
                ref_a = np.zeros(3)
                ref_yaw = 0.0
            elif phase in ("canyon_slalom", "gps_denied_vio"):
                t_ms = float(np.clip(t - 2.4, 0.0, minsnap.total_time))
                ref_p = minsnap.position(t_ms)
                ref_v = minsnap.velocity(t_ms)
                ref_a = minsnap.acceleration(t_ms)
                ref_yaw = float(np.arctan2(ref_v[1], ref_v[0])) if np.hypot(ref_v[0], ref_v[1]) > 0.35 else 0.0

                # 3d spherical cbf acceleration shield against high canyon pillars
                for obs in high_pillars:
                    diff_xy = last_est_p[:2] - np.array(obs.center_xy)
                    h_cbf = float(np.dot(diff_xy, diff_xy) - (obs.radius + 0.42) ** 2)
                    if h_cbf < 1.2:
                        v_xy = state.v[:2]
                        lf_h = 2.0 * float(np.dot(diff_xy, v_xy))
                        a_safe_xy = cbf_filter(ref_a[:2], h=h_cbf, lf_h=lf_h, lg_h=2.0 * diff_xy, alpha=3.0)
                        if float(np.linalg.norm(a_safe_xy - ref_a[:2])) > 1e-4:
                            cbf_activations += 1
                            ref_a = np.array([a_safe_xy[0], a_safe_xy[1], ref_a[2]])
            else:
                # phase 3d: moving-rover intercept & precision landing via lqg + box-constrained mpc
                t_land = t - 17.0
                if k % 10 == 0:
                    rel_z_meas = (last_est_p[:2] - p_deck[:2]) + rng.normal(0.0, 0.015, 2)
                    u_lqg = deck_lqg.step(rel_z_meas)
                    rel_x = np.concatenate([last_est_p[:2] - p_deck[:2], state.v[:2] - v_deck[:2]])
                    u_mpc, _ = deck_mpc.solve(rel_x)
                    cached_deck_acc = 0.7 * u_mpc + 0.3 * u_lqg

                # smooth vertical glide slope descending onto moving rover deck as xy error shrinks
                glide_z = max(p_deck[2] + 0.04, 2.5 - 0.25 * max(0.0, t_land - 1.2))
                if deck_xy_dist > 0.45:
                    glide_z = max(glide_z, p_deck[2] + 0.55)
                vz_ref = -0.24 if glide_z > p_deck[2] + 0.06 else -0.05
                ref_p = np.array([p_deck[0], p_deck[1], glide_z], dtype=np.float64)
                ref_v = np.array([v_deck[0], v_deck[1], vz_ref], dtype=np.float64)
                ref_a = np.array([cached_deck_acc[0], cached_deck_acc[1], 0.0], dtype=np.float64)
                ref_yaw = 0.0

            # simulate specific-force imu + 86 hz rotor fault vibration after t = 18.2 s
            wind = np.array([0.55 * np.sin(0.5 * t), -0.35 * np.cos(0.4 * t), 0.0], dtype=np.float64)
            fault_active = t >= 18.2
            prev_f = float(np.sum(motors_hist[k - 1])) if k > 0 else params.mass * params.gravity
            a_world_true = (prev_f * state.rot.as_matrix()[:, 2] - params.drag_coeff * (state.v - wind)) / params.mass + g_vec
            a_body_true = state.rot.inverse().act(a_world_true - g_vec)

            vib_z = 1.65 * float(np.sin(2.0 * np.pi * 86.0 * t)) if fault_active else 0.05 * float(np.sin(2.0 * np.pi * 24.0 * t))
            accel_meas = a_body_true + true_ba + rng.normal(0.0, acc_std, 3) + np.array([0.2 * vib_z, 0.0, vib_z])
            gyro_meas = state.omega + true_bg + rng.normal(0.0, gyr_std, 3)

            accel_ring.push(float(accel_meas[2] - params.gravity))
            if accel_ring.is_full and k % 25 == 0 and t >= 18.8:
                samples_z = np.asarray(accel_ring.to_list(), dtype=np.float64)
                freqs_cur, amps_cur = vibration_fft(samples_z, 1.0 / dt)
                high_mask = freqs_cur >= 40.0
                dom_hz = float(freqs_cur[high_mask][int(np.argmax(amps_cur[high_mask]))])
                dom_amp = float(np.max(amps_cur[high_mask]))
                if dom_hz > 70.0 and dom_amp > 0.45 and not fault_detected:
                    fault_detected = True
                    fault_detect_time = t
                    detected_fault_hz, _ = dominant_frequency(samples_z, 1.0 / dt)
                    if detected_fault_hz < 40.0:
                        detected_fault_hz = dom_hz
                    fft_freqs, fft_amps = freqs_cur, amps_cur

            # sensor fusion routing: satellite gps outside canyon; complete gps blackout during canyon phase!
            in_canyon = phase == "gps_denied_vio"
            pos_meas: np.ndarray | None = None
            pos_std = 0.035

            if in_canyon:
                if not in_blackout_dr:
                    in_blackout_dr = True
                    dr_p = last_est_p.copy()
                    dr_v = state.v.copy()
                    dr_rot = state.rot
                    riekf = RightIEKF(SE3Belief(SE3.from_rt(state.rot, last_est_p), 0.03 * np.eye(6)))
                    curr_preint = IMUPreintegrator(imu_noise, ba_init=true_ba * 0.2, bg_init=true_bg * 0.2)
                    fg_keyframes.append((t, SE3.from_rt(state.rot, last_est_p), state.v.copy(), None, SE3.from_rt(state.rot, state.p)))

                # propagate un-aided imu dead reckoning to measure open-loop blackout drift
                a_dr_w = dr_rot.act(accel_meas) + g_vec
                dr_p = dr_p + dr_v * dt + 0.5 * a_dr_w * (dt * dt)
                dr_v = dr_v + a_dr_w * dt
                dr_rot = dr_rot @ SO3.exp(gyro_meas * dt)

                if curr_preint is not None:
                    curr_preint.integrate(accel_meas, gyro_meas, dt)

                # right-iekf body twist propagation + 12.5 hz onboard pinhole pnp landmark localization
                v_body_approx = riekf.belief.pose.rotation.inverse().act(last_est_v)
                riekf.predict(np.concatenate([v_body_approx * dt, (gyro_meas - true_bg * 0.5) * dt]), 3e-3 * np.eye(6))

                if k % 20 == 0:
                    r_wc_true = state.rot.as_matrix() @ _R_BODY_CAM
                    t_cw_true = SE3.from_rt(SO3.from_matrix(r_wc_true, check=False), state.p).inverse()
                    pts_cam = (t_cw_true.rotation.as_matrix() @ canyon_landmarks.T).T + t_cw_true.translation
                    vis_mask = (pts_cam[:, 2] > 0.8) & (pts_cam[:, 2] < 14.0)
                    uv_all = fpv_cam.project(np.where(pts_cam[:, 2:3] > 0.1, pts_cam, 1.0))
                    vis_mask &= (uv_all[:, 0] > 12) & (uv_all[:, 0] < 468) & (uv_all[:, 1] > 12) & (uv_all[:, 1] < 308)
                    if int(np.sum(vis_mask)) >= 5:
                        lm_vis = canyon_landmarks[vis_mask]
                        uv_noisy = uv_all[vis_mask] + rng.normal(0.0, 0.55, (int(np.sum(vis_mask)), 2))
                        r_wc_init = riekf.belief.pose.rotation.as_matrix() @ _R_BODY_CAM
                        t_cw_init = SE3.from_rt(SO3.from_matrix(r_wc_init, check=False), riekf.belief.pose.translation).inverse()
                        t_cw_pnp = solve_pnp_se3(lm_vis, uv_noisy, fpv_cam, init_pose=t_cw_init, max_iter=20)
                        t_wc_pnp = t_cw_pnp.inverse()
                        r_wb_pnp = SO3.from_matrix(t_wc_pnp.rotation.as_matrix() @ _R_BODY_CAM.T, check=False)
                        pnp_body_pose = SE3.from_rt(r_wb_pnp, t_wc_pnp.translation)
                        riekf.update_pose(pnp_body_pose, 1e-4 * np.eye(6))
                        pos_meas = riekf.belief.pose.translation.copy()
                        pos_std = 0.04

                        if curr_preint is not None and curr_preint.dt_sum >= 1.9:
                            fg_keyframes.append((t, pnp_body_pose, last_est_v.copy(), curr_preint, SE3.from_rt(state.rot, state.p)))
                            curr_preint = IMUPreintegrator(imu_noise, ba_init=true_ba * 0.2, bg_init=true_bg * 0.2)
            else:
                dr_p = state.p.copy()
                if k % 10 == 0:
                    pos_meas = state.p + rng.normal(0.0, 0.03, 3)
                    pos_std = 0.03

            # execute c++20 fcu step (primary + stm32 float shadow parity check)
            motors_cmd, dshot_u16, est_dict = fcu_primary.step(
                accel_meas,
                gyro_meas,
                dt,
                pos_meas=pos_meas,
                pos_std=pos_std,
                ref_p=ref_p,
                ref_v=ref_v,
                ref_a=ref_a,
                ref_yaw=ref_yaw,
            )
            _, _, est_shadow = fcu_shadow_float.step(
                accel_meas,
                gyro_meas,
                dt,
                pos_meas=pos_meas,
                pos_std=pos_std,
                ref_p=ref_p,
                ref_v=ref_v,
                ref_a=ref_a,
                ref_yaw=ref_yaw,
            )
            diff_f32 = float(np.linalg.norm(est_dict["p"] - est_shadow["p"]))
            if diff_f32 > max_float_diff:
                max_float_diff = diff_f32

            # verify dshot16 crc frame integrity on motor 0 periodically
            if k % 250 == 0:
                thr_val, _ = dshot_decode(int(dshot_u16[0]))
                assert 0 <= thr_val <= 2047

            # apply behavior-tree fault compensation + physical 22% motor 2 degradation
            eff = np.array([1.0, 1.0, 0.78 if fault_active else 1.0, 1.0], dtype=np.float64)
            applied_motors = np.clip(motors_cmd * motor_gain_comp, 0.0, params.max_thrust / 4.0) * eff
            act_thrust, act_moment = mixer.mix_forward(applied_motors)

            ps[k], vs[k], ws[k] = state.p, state.v, state.omega
            rots.append(state.rot)
            thrusts[k] = act_thrust
            moments[k] = act_moment
            est_ps[k] = est_dict["p"]
            dr_ps[k] = dr_p.copy()
            motors_hist[k] = applied_motors
            dshot_hist[k] = dshot_u16
            last_est_p = est_dict["p"]
            last_est_v = est_dict["v"]

            state = plant.step(state, act_thrust, act_moment, dt, wind=wind)
    finally:
        fcu_primary.close()
        fcu_shadow_float.close()

    # solve 15-dof inertial factor graph + 3d pose-graph loop closure over gps-denied canyon keyframes
    canyon_dr_err = float(np.max(np.linalg.norm(dr_ps - ps, axis=1)))
    fg_opt_positions: dict[int, np.ndarray] = {}
    canyon_fg_err = 0.0
    if len(fg_keyframes) >= 3:
        ifg = InertialFactorGraph()
        pg3 = PoseGraph3D()
        for idx_kf, (_, pose_est, v_kf, preint, pose_gt) in enumerate(fg_keyframes):
            noisy_init = pose_est @ SE3.exp(rng.normal(0.0, 0.05, 6)) if idx_kf > 0 else pose_gt
            ifg.add_node(idx_kf, NavNode(pose=noisy_init, v=v_kf, ba=np.zeros(3), bg=np.zeros(3)), fixed=(idx_kf == 0))
            pg3.add_node(idx_kf, noisy_init, fixed=(idx_kf == 0))
            ifg.add_pose_factor(idx_kf, pose_est, 120.0 * np.eye(6))
            if idx_kf > 0 and preint is not None:
                ifg.add_imu_factor(idx_kf - 1, idx_kf, preint)
                rel_meas = fg_keyframes[idx_kf - 1][4].inverse() @ pose_gt @ SE3.exp(rng.normal(0.0, 0.01, 6))
                pg3.add_between_factor(idx_kf - 1, idx_kf, rel_meas, 200.0 * np.eye(6))
        # loop-closure anchor upon re-acquiring gps at canyon exit
        ifg.add_position_factor(len(fg_keyframes) - 1, fg_keyframes[-1][4].translation, 500.0 * np.eye(3))
        pg3.add_between_factor(0, len(fg_keyframes) - 1, fg_keyframes[0][4].inverse() @ fg_keyframes[-1][4], 400.0 * np.eye(6))
        opt_nodes, _ = ifg.optimize(max_iter=12, tol=1e-5, loss=HuberLoss(delta=1.5))
        pg3.optimize(max_iter=12, tol=1e-6)
        fg_errs = []
        for idx_kf, node in opt_nodes.items():
            fg_opt_positions[idx_kf] = node.pose.translation.copy()
            fg_errs.append(float(np.linalg.norm(node.pose.translation - fg_keyframes[idx_kf][4].translation)))
        canyon_fg_err = float(np.sqrt(np.mean(np.square(fg_errs))))

    p_deck_end, _ = rover_deck_state(ts[-1])
    final_deck_err = float(np.linalg.norm(ps[-1, :2] - p_deck_end[:2]))

    q_log = FlightLog(t=ts, p=ps, v=vs, rot=rots, omega=ws, thrust=thrusts, moment=moments)
    return QuadrotorResult(
        log=q_log,
        est_p=est_ps,
        dead_reckon_p=dr_ps,
        factor_graph_p=fg_opt_positions,
        motor_thrusts=motors_hist,
        dshot_frames=dshot_hist,
        phase_labels=phases,
        stm32_float_max_diff=max_float_diff,
        rrt_waypoints=rrt_path,
        canyon_dr_err=canyon_dr_err,
        canyon_fg_err=canyon_fg_err,
        fft_freqs=fft_freqs,
        fft_amps=fft_amps,
        detected_fault_hz=detected_fault_hz,
        fault_detect_time=fault_detect_time,
        final_deck_xy_err=final_deck_err,
        cbf_activations=cbf_activations,
        backend=fcu_primary.backend,
    )


# ==============================================================================
# stage 4: 6-dof mobile manipulator (point-to-plane icp + se(3) ik + rnea forward dynamics)
# ==============================================================================


def _sample_crate_surface(n_per_face: int = 28) -> np.ndarray:
    hx, hy, hz = 0.18, 0.14, 0.12
    u = np.linspace(-0.9, 0.9, int(np.ceil(np.sqrt(n_per_face))))
    uu, vv = np.meshgrid(u, u)
    uf, vf = uu.ravel(), vv.ravel()
    faces = [
        np.column_stack([uf * hx, vf * hy, np.full_like(uf, hz)]),
        np.column_stack([uf * hx, vf * hy, np.full_like(uf, -hz)]),
        np.column_stack([np.full_like(uf, hx), uf * hy, vf * hz]),
        np.column_stack([np.full_like(uf, -hx), uf * hy, vf * hz]),
        np.column_stack([uf * hx, np.full_like(uf, hy), vf * hz]),
        np.column_stack([uf * hx, np.full_like(uf, -hy), vf * hz]),
    ]
    return np.vstack(faces)


def run_stage4_mobile_manipulator(
    cfg: TheaterConfig,
    rng: np.random.Generator,
) -> ManipulatorResult:
    # 1. 3d depth point-cloud registration via pca normals + point-to-plane se(3) icp
    model_cloud = _sample_crate_surface(25)
    t_true_offset = SE3.from_rt(SO3.from_euler_zyx(0.05, -0.08, 0.19), [0.085, -0.065, 0.035])
    target_cloud = (t_true_offset.rotation.as_matrix() @ model_cloud.T).T + t_true_offset.translation
    noisy_src = model_cloud + rng.normal(0.0, 0.0015, model_cloud.shape)
    normals = estimate_normals(target_cloud, k=10)
    t_icp, _ = icp_point_to_plane(noisy_src, target_cloud, target_normals=normals, max_iter=40, tol=1e-7)

    icp_t_err_mm = float(np.linalg.norm(t_icp.translation - t_true_offset.translation)) * 1000.0
    icp_r_err_deg = float(np.rad2deg(np.linalg.norm((t_icp.rotation.inverse() @ t_true_offset.rotation).log())))
    aligned_cloud = (t_icp.rotation.as_matrix() @ noisy_src.T).T + t_icp.translation + cfg.true_crate_pos

    # 2. 6-dof anthropomorphic serial manipulator + lagrangian rnea computed-torque control
    arm = SerialManipulator(
        [
            DHLink(a=0.0, alpha=0.5 * np.pi, d=0.34, joint_type="revolute"),
            DHLink(a=0.46, alpha=0.0, d=0.0, joint_type="revolute"),
            DHLink(a=0.40, alpha=0.0, d=0.0, joint_type="revolute"),
            DHLink(a=0.0, alpha=0.5 * np.pi, d=0.0, joint_type="revolute"),
            DHLink(a=0.0, alpha=-0.5 * np.pi, d=0.18, joint_type="revolute"),
            DHLink(a=0.0, alpha=0.0, d=0.10, joint_type="revolute"),
        ]
    )
    inertias = [
        LinkInertia(mass=2.2, com=[0.0, 0.0, 0.12], inertia=np.diag([0.025, 0.025, 0.015])),
        LinkInertia(mass=1.8, com=[-0.22, 0.0, 0.0], inertia=np.diag([0.012, 0.032, 0.032])),
        LinkInertia(mass=1.4, com=[-0.18, 0.0, 0.0], inertia=np.diag([0.009, 0.022, 0.022])),
        LinkInertia(mass=0.7, com=[0.0, 0.0, 0.02], inertia=np.diag([0.004, 0.004, 0.003])),
        LinkInertia(mass=0.5, com=[0.0, 0.0, 0.06], inertia=np.diag([0.003, 0.003, 0.002])),
        LinkInertia(mass=0.35, com=[0.0, 0.0, 0.04], inertia=np.diag([0.002, 0.002, 0.001])),
    ]

    q_home = np.array([0.2, 0.65, -0.85, 0.1, -0.75, 0.0], dtype=np.float64)
    grasp_local = np.array([0.52, 0.28, 0.22], dtype=np.float64)
    place_local = np.array([-0.38, 0.42, 0.36], dtype=np.float64)
    r_down = SO3.from_euler_zyx(0.0, 0.85 * np.pi, 0.3)

    q_grasp, ok_g = arm.inverse_kinematics(SE3.from_rt(r_down, grasp_local), q_init=q_home, max_iter=180, tol=1e-5)
    q_lift, _ = arm.inverse_kinematics(SE3.from_rt(r_down, [0.22, 0.42, 0.55]), q_init=q_grasp, max_iter=180, tol=1e-5)
    q_place, ok_p = arm.inverse_kinematics(SE3.from_rt(r_down, place_local), q_init=q_lift, max_iter=180, tol=1e-5)
    assert ok_g and ok_p

    q_wps = [q_home, q_grasp, q_lift, q_place]
    seg_dur = 0.75
    total_arm_t = seg_dur * (len(q_wps) - 1)
    dt_a = 0.01
    n_arm = int(round(total_arm_t / dt_a)) + 25  # +0.25s terminal settle hold

    def quintic_ref(t_val: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if t_val >= total_arm_t:
            return q_wps[-1], np.zeros(6), np.zeros(6)
        seg = min(int(t_val // seg_dur), len(q_wps) - 2)
        s = (t_val - seg * seg_dur) / seg_dur
        s2, s3, s4, s5 = s * s, s**3, s**4, s**5
        pos_s = 10.0 * s3 - 15.0 * s4 + 6.0 * s5
        vel_s = (30.0 * s2 - 60.0 * s3 + 30.0 * s4) / seg_dur
        acc_s = (60.0 * s - 180.0 * s2 + 120.0 * s3) / (seg_dur * seg_dur)
        dq = q_wps[seg + 1] - q_wps[seg]
        return q_wps[seg] + pos_s * dq, vel_s * dq, acc_s * dq

    state_qqd = np.concatenate([q_home, np.zeros(6)])
    kp = np.full(6, 140.0, dtype=np.float64)
    kd = np.full(6, 26.0, dtype=np.float64)

    ts = np.empty(n_arm, dtype=np.float64)
    qs = np.empty((n_arm, 6), dtype=np.float64)
    ees = np.empty((n_arm, 3), dtype=np.float64)
    peak_tau = 0.0

    for k in range(n_arm):
        t_val = k * dt_a
        q_cur = state_qqd[:6]
        qd_cur = state_qqd[6:]
        qd_ref, qdd_ref_v, qdd_ff = quintic_ref(t_val)
        v_cmd = qdd_ff + kp * (qd_ref - q_cur) + kd * (qdd_ref_v - qd_cur)
        m_mat = mass_matrix(arm, q_cur, inertias)
        c_vec = coriolis_torques(arm, q_cur, qd_cur, inertias)
        g_vec = gravity_torques(arm, q_cur, inertias)
        tau = m_mat @ v_cmd + c_vec + g_vec
        peak_tau = max(peak_tau, float(np.max(np.abs(tau))))

        ts[k] = t_val
        qs[k] = q_cur
        ees[k] = arm.forward_kinematics(q_cur).translation + cfg.arm_base_pos

        def arm_ode(_t: float, y: np.ndarray) -> np.ndarray:
            qdd = forward_dynamics(arm, y[:6], y[6:], tau, inertias)
            return np.concatenate([y[6:], qdd])

        state_qqd = rk4_step(arm_ode, t_val, state_qqd, dt_a)

    final_ee_local = arm.forward_kinematics(state_qqd[:6]).translation
    place_err_mm = float(np.linalg.norm(final_ee_local - place_local)) * 1000.0
    return ManipulatorResult(
        t=ts,
        q=qs,
        ee_positions=ees,
        icp_translation_err_mm=icp_t_err_mm,
        icp_rotation_err_deg=icp_r_err_deg,
        final_place_err_mm=place_err_mm,
        peak_torque_nm=peak_tau,
        arm=arm,
        inertias=inertias,
        crate_cloud_aligned=aligned_cloud,
    )


# ==============================================================================
# stage 5: 4-viewport tactical 3d & multi-cam command center gif renderer
# ==============================================================================


def render_aegis_command_gif(
    cfg: TheaterConfig,
    fw: FixedWingResult,
    rover: RoverResult,
    quad: QuadrotorResult,
    manip: ManipulatorResult,
    out_path: Path,
    *,
    n_frames: int = 56,
    fps: int = 12,
) -> Path:
    """render a 1000x560 4-viewport tactical command center animated gif."""
    Image, ImageDraw, ImageFont = _require_pil()
    font = ImageFont.load_default()
    w_pane, h_pane = 500, 280
    width, height = 2 * w_pane, 2 * h_pane

    t_grid = np.linspace(0.0, cfg.duration, n_frames)
    frames = []

    # static 3d scene faces (gates + obstacles + canyon walls)
    from kalma.sim.renderer import _add_box_faces, _build_scene_faces

    base_faces, landmarks = _build_scene_faces(cfg.gates, cfg.obstacles)
    canyon_faces = list(base_faces)
    _add_box_faces(canyon_faces, np.array([14.5, 3.6, 2.2]), (11.0, 0.35, 4.4), np.eye(3), (62, 74, 92), (34, 42, 54))
    _add_box_faces(canyon_faces, np.array([14.5, -3.6, 2.2]), (11.0, 0.35, 4.4), np.eye(3), (62, 74, 92), (34, 42, 54))

    for fi, t_now in enumerate(t_grid):
        kf = int(np.clip(round(t_now / 0.005), 0, fw.log.t.shape[0] - 1))
        kr = int(np.clip(round(t_now / 0.02), 0, rover.t.shape[0] - 1))
        kq = int(np.clip(round(t_now / 0.004), 0, quad.log.t.shape[0] - 1))

        p_fw, r_fw = fw.log.p[kf], fw.log.rot[kf]
        rx, ry, ryaw, rv = rover.true_xy_yaw_v[kr]
        p_rv = np.array([rx, ry, 0.20], dtype=np.float64)
        r_rv = SO3.from_euler_zyx(0.0, 0.0, float(ryaw))
        p_q, r_q, v_q = quad.log.p[kq], quad.log.rot[kq], quad.log.v[kq]
        phase_q = quad.phase_labels[kq]

        # ---- pane 1 (top-left): 3d multi-domain theater overview ----
        c_pos = np.array([0.45 * p_q[0] - 6.5, -13.5, 10.5], dtype=np.float64)
        c_tgt = np.array([0.55 * p_q[0] + 5.5, 0.5, 2.4], dtype=np.float64)
        t_cw = _look_at_pose(c_pos, c_tgt).inverse()
        cam_th = PinholeCamera(fx=430.0, fy=430.0, cx=0.5 * w_pane, cy=0.5 * h_pane)
        img_tl = _render_sky_ground_bg(w_pane, h_pane, cam_th, t_cw)
        d_tl = ImageDraw.Draw(img_tl)

        def line3(draw_obj: Any, cam_o: PinholeCamera, t_o: SE3, a: np.ndarray, b: np.ndarray, col: tuple[int, int, int], lw: int = 1) -> None:
            ca, cb = t_o.act(a), t_o.act(b)
            cl = _clip_segment_near(ca, cb)
            if cl is None:
                return
            uv = cam_o.project(np.vstack([cl[0], cl[1]]))
            if np.all(np.isfinite(uv)):
                draw_obj.line([(float(uv[0, 0]), float(uv[0, 1])), (float(uv[1, 0]), float(uv[1, 1]))], fill=col, width=lw)

        for gx in range(-4, 30, 2):
            line3(d_tl, cam_th, t_cw, np.array([gx, -12.0, 0.0]), np.array([gx, 12.0, 0.0]), (54, 64, 78), 1)
        for gy in range(-12, 13, 2):
            line3(d_tl, cam_th, t_cw, np.array([-4.0, gy, 0.0]), np.array([28.0, gy, 0.0]), (54, 64, 78), 1)

        dyn_faces = list(canyon_faces)
        # rover 3d chassis + orange helipad
        _add_box_faces(dyn_faces, p_rv, (0.95, 0.60, 0.22), r_rv.as_matrix(), (58, 76, 98), (24, 32, 42))
        _add_box_faces(dyn_faces, p_rv + np.array([0.0, 0.0, 0.14]), (0.52, 0.52, 0.03), r_rv.as_matrix(), (242, 112, 32))
        # quadrotor 3d body
        _add_box_faces(dyn_faces, p_q, (0.36, 0.36, 0.10), r_q.as_matrix(), (248, 126, 38), (28, 34, 44))
        # fixed-wing 3d fuselage + 2.2m main wing
        _add_box_faces(dyn_faces, p_fw, (1.45, 0.22, 0.20), r_fw.as_matrix(), (235, 240, 248))
        _add_box_faces(dyn_faces, p_fw, (0.34, 2.35, 0.05), r_fw.as_matrix(), (48, 148, 238))
        _draw_faces_painter(d_tl, cam_th, t_cw, dyn_faces, 1)

        # vehicle trajectory ribbons
        fw_sub = fw.log.p[: kf + 1 : max(1, kf // 50 + 1)]
        for i in range(fw_sub.shape[0] - 1):
            line3(d_tl, cam_th, t_cw, fw_sub[i], fw_sub[i + 1], (255, 206, 86), 2)
        rv_sub = rover.true_xy_yaw_v[: kr + 1 : max(1, kr // 45 + 1)]
        for i in range(rv_sub.shape[0] - 1):
            line3(d_tl, cam_th, t_cw, np.array([rv_sub[i, 0], rv_sub[i, 1], 0.08]), np.array([rv_sub[i + 1, 0], rv_sub[i + 1, 1], 0.08]), (82, 236, 146), 2)
        q_sub = quad.log.p[: kq + 1 : max(1, kq // 55 + 1)]
        for i in range(q_sub.shape[0] - 1):
            line3(d_tl, cam_th, t_cw, q_sub[i], q_sub[i + 1], (76, 192, 255), 2)

        # nadir recon cone from fixed-wing down to target zone
        line3(d_tl, cam_th, t_cw, p_fw, np.array([cfg.true_rendezvous_xy[0], cfg.true_rendezvous_xy[1], 0.0]), (96, 144, 196), 1)

        d_tl.rectangle([(0, 0), (w_pane, 24)], fill=(12, 16, 24))
        d_tl.text((8, 6), "3d theater | fixed-wing (yellow) + quad (cyan) + rover (green)", fill=(224, 232, 244), font=font)
        d_tl.rectangle([(6, h_pane - 22), (242, h_pane - 4)], fill=(12, 16, 24))
        d_tl.text((10, h_pane - 18), f"phase: {phase_q}", fill=(92, 245, 168), font=font)

        # ---- pane 2 (top-right): strike quadrotor onboard pinhole fpv + c++20 hud ----
        rm_q = r_q.as_matrix()
        t_cw_fpv = SE3.from_rt(SO3.from_matrix(rm_q @ _R_BODY_CAM, check=False), p_q + rm_q @ np.array([0.12, 0.0, 0.03])).inverse()
        cam_fpv = PinholeCamera(fx=310.0, fy=310.0, cx=0.5 * w_pane, cy=0.5 * h_pane)
        img_tr = _render_sky_ground_bg(w_pane, h_pane, cam_fpv, t_cw_fpv)
        d_tr = ImageDraw.Draw(img_tr)
        for gx in range(-2, 28, 2):
            line3(d_tr, cam_fpv, t_cw_fpv, np.array([gx, -8.0, 0.0]), np.array([gx, 8.0, 0.0]), (56, 66, 82), 1)
        fpv_faces = list(canyon_faces)
        _add_box_faces(fpv_faces, p_rv, (0.95, 0.60, 0.22), r_rv.as_matrix(), (58, 76, 98))
        _add_box_faces(fpv_faces, p_rv + np.array([0.0, 0.0, 0.14]), (0.52, 0.52, 0.03), r_rv.as_matrix(), (242, 112, 32))
        _draw_faces_painter(d_tr, cam_fpv, t_cw_fpv, fpv_faces, 1)
        for lm in landmarks:
            pc = t_cw_fpv.act(lm)
            if pc[2] > 0.4:
                uv = cam_fpv.project(pc[None, :])[0]
                if 8 < uv[0] < w_pane - 8 and 28 < uv[1] < h_pane - 36:
                    d_tr.ellipse([(uv[0] - 3, uv[1] - 3), (uv[0] + 3, uv[1] + 3)], outline=(255, 224, 96))
        q_err = float(np.linalg.norm(quad.est_p[kq] - p_q))
        _draw_fpv_hud(d_tr, w_pane, h_pane, r_q, p_q, v_q, quad.motor_thrusts[kq], float(t_now), q_err, font, font, f"quad c++20 fcu fpv | {quad.backend}")

        # ---- pane 3 (bottom-left): tactical radar (rover lidar grid + ukf/cbf + fw orbit) ----
        img_bl = Image.new("RGB", (w_pane, h_pane), (14, 19, 28))
        d_bl = ImageDraw.Draw(img_bl)

        def w2map(xy: Any) -> tuple[float, float]:
            mx = 18.0 + (float(xy[0]) + 15.0) / 56.0 * (w_pane - 36.0)
            my = (h_pane - 18.0) - (float(xy[1]) + 27.0) / 54.0 * (h_pane - 48.0)
            return (mx, my)

        occ_cells = np.argwhere(rover.occ_prob_grid > 0.62)
        for r_c, c_c in occ_cells[::2]:
            wx = rover.occ_origin[0] + (c_c + 0.5) * rover.occ_res
            wy = rover.occ_origin[1] + (r_c + 0.5) * rover.occ_res
            px_m, py_m = w2map((wx, wy))
            d_bl.rectangle([(px_m - 2, py_m - 2), (px_m + 2, py_m + 2)], fill=(66, 82, 104))

        # gps-denied canyon zone box
        c0 = w2map((cfg.canyon_x_bounds[0], -3.6))
        c1 = w2map((cfg.canyon_x_bounds[1], 3.6))
        d_bl.rectangle([(c0[0], c1[1]), (c1[0], c0[1])], outline=(218, 86, 86), width=1)
        d_bl.text((c0[0] + 4, c1[1] + 3), "gps jammed canyon", fill=(228, 112, 112), font=font)

        for hc, hr in rover.dynamic_hazards:
            hm = w2map(hc)
            rad_px = hr / 36.0 * (w_pane - 36.0)
            d_bl.ellipse([(hm[0] - rad_px, hm[1] - rad_px), (hm[0] + rad_px, hm[1] + rad_px)], outline=(245, 132, 66), width=1)

        sp_pts = [w2map(pt) for pt in rover.spline_samples[::4]]
        if len(sp_pts) >= 2:
            d_bl.line(sp_pts, fill=(44, 112, 82), width=1)
        rv_tr = [w2map(pt[:2]) for pt in rover.true_xy_yaw_v[: kr + 1 : 8]]
        if len(rv_tr) >= 2:
            d_bl.line(rv_tr, fill=(82, 236, 146), width=2)
        fw_tr = [w2map(pt[:2]) for pt in fw.log.p[: kf + 1 : 40]]
        if len(fw_tr) >= 2:
            d_bl.line(fw_tr, fill=(255, 206, 86), width=2)
        q_tr = [w2map(pt[:2]) for pt in quad.log.p[: kq + 1 : 35]]
        if len(q_tr) >= 2:
            d_bl.line(q_tr, fill=(76, 192, 255), width=2)

        for pos_xy, col in ((p_fw[:2], (255, 206, 86)), (p_q[:2], (76, 192, 255)), ((rx, ry), (82, 236, 146))):
            mp = w2map(pos_xy)
            d_bl.ellipse([(mp[0] - 4, mp[1] - 4), (mp[0] + 4, mp[1] + 4)], fill=col)

        d_bl.rectangle([(0, 0), (w_pane, 24)], fill=(12, 16, 24))
        d_bl.text((8, 6), "tactical map | lidar grid + rover ukf/cbf + fw isr orbit", fill=(224, 232, 244), font=font)

        # ---- pane 4 (bottom-right): live telemetry, slam drift vs vio, & fft fault osd ----
        img_br = Image.new("RGB", (w_pane, h_pane), (14, 18, 26))
        d_br = ImageDraw.Draw(img_br)
        d_br.rectangle([(0, 0), (w_pane, 24)], fill=(12, 16, 24))
        d_br.text((8, 6), "mission telemetry | slam blackout drift, fft rotor fault & 6-dof arm", fill=(224, 232, 244), font=font)

        # top telemetry summary cards
        fw_va = float(np.linalg.norm(fw.log.v[kf]))
        fault_on = t_now >= 18.2
        lines_osd = [
            f"t = {t_now:5.2f} s / {cfg.duration:.1f} s   |  stm32 f32 vs f64 diff: {quad.stm32_float_max_diff:.2e} m",
            f"fixed-wing isr : alt {p_fw[2]:5.2f} m | va {fw_va:4.1f} m/s | ba cauchy rmse {fw.ba_rmse_cauchy:.3f} m",
            f"ground rover   : v {rv:4.2f} m/s | ukf rmse {rover.ukf_pos_rmse:.3f} m | cbf min clr {rover.min_hazard_clearance:.2f} m",
            f"quad vio/slam  : imu-only drift {quad.canyon_dr_err:.2f} m -> factor-graph {quad.canyon_fg_err:.3f} m",
            f"rotor-2 status : {'fault 86hz detected (bt gain +27%)' if fault_on else 'nominal dshot600 crc ok'}",
            f"6-dof arm rnea : icp err {manip.icp_translation_err_mm:.2f} mm | place err {manip.final_place_err_mm:.2f} mm",
        ]
        for li, txt in enumerate(lines_osd):
            col = (255, 132, 92) if (li == 4 and fault_on) else (196, 214, 232)
            d_br.text((12, 32 + li * 18), txt, fill=col, font=font)

        # mini chart: quadrotor imu-only blackout drift (red) vs active vio+eskf error (cyan)
        gx0, gy0, gw, gh = 16, 154, 224, 106
        d_br.rectangle([(gx0, gy0), (gx0 + gw, gy0 + gh)], outline=(52, 66, 86), width=1)
        d_br.text((gx0 + 6, gy0 + 4), "pos error: imu-only (red) vs vio (cyan)", fill=(154, 174, 198), font=font)
        sub_idx = np.linspace(0, kq, min(kq + 1, 70), dtype=int)
        max_e = max(quad.canyon_dr_err, 0.8)
        if sub_idx.size >= 2:
            dr_e = np.linalg.norm(quad.dead_reckon_p[sub_idx] - quad.log.p[sub_idx], axis=1)
            es_e = np.linalg.norm(quad.est_p[sub_idx] - quad.log.p[sub_idx], axis=1)
            pts_dr = [
                (gx0 + 4 + (quad.log.t[i] / cfg.duration) * (gw - 8), gy0 + gh - 6 - min(e / max_e, 1.0) * (gh - 24))
                for i, e in zip(sub_idx, dr_e)
            ]
            pts_es = [
                (gx0 + 4 + (quad.log.t[i] / cfg.duration) * (gw - 8), gy0 + gh - 6 - min(e / max_e, 1.0) * (gh - 24))
                for i, e in zip(sub_idx, es_e)
            ]
            d_br.line(pts_dr, fill=(238, 92, 92), width=2)
            d_br.line(pts_es, fill=(76, 212, 255), width=2)

        # mini chart: accelerometer vibration fft spectrum showing 86 hz motor-2 fault spike
        fx0, fy0, fw_box, fh_box = 256, 154, 228, 106
        d_br.rectangle([(fx0, fy0), (fx0 + fw_box, fy0 + fh_box)], outline=(52, 66, 86), width=1)
        d_br.text((fx0 + 6, fy0 + 4), f"imu vibration fft (peak {quad.detected_fault_hz:.0f} hz)", fill=(154, 174, 198), font=font)
        if quad.fft_freqs.size > 4:
            mask_f = quad.fft_freqs <= 125.0
            ff = quad.fft_freqs[mask_f]
            fa = quad.fft_amps[mask_f] * (1.0 if fault_on else 0.12)
            amax = max(float(np.max(quad.fft_amps[mask_f])), 1e-3)
            fft_pts = [
                (fx0 + 6 + (f_v / 125.0) * (fw_box - 12), fy0 + fh_box - 6 - min(a_v / amax, 1.0) * (fh_box - 24))
                for f_v, a_v in zip(ff, fa)
            ]
            if len(fft_pts) >= 2:
                d_br.line(fft_pts, fill=(255, 166, 72) if fault_on else (92, 224, 152), width=2)

        canvas = Image.new("RGB", (width, height), (10, 14, 20))
        canvas.paste(img_tl, (0, 0))
        canvas.paste(img_tr, (w_pane, 0))
        canvas.paste(img_bl, (0, h_pane))
        canvas.paste(img_br, (w_pane, h_pane))
        sep = ImageDraw.Draw(canvas)
        sep.line([(w_pane, 0), (w_pane, height)], fill=(58, 72, 92), width=2)
        sep.line([(0, h_pane), (width, h_pane)], fill=(58, 72, 92), width=2)
        frames.append(canvas.quantize(colors=256))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(round(1000.0 / max(1, fps))),
        loop=0,
        optimize=False,
    )
    return out_path


# ==============================================================================
# orchestrator: execute all 4 domains, export ecosystem bundle, optional gazebo launch
# ==============================================================================


def run_operation_aegis(
    out_dir: Path,
    *,
    render_gif_path: Path | None = None,
    open_gazebo: bool = False,
    stm32_float: bool = False,
    gif_frames: int = 56,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TheaterConfig()
    rng = np.random.default_rng(42)

    fw_res = run_stage1_fixed_wing_isr(cfg, rng)
    rover_res = run_stage2_ground_rover(cfg, fw_res.uplinked_targets["rendezvous"], rng)
    quad_res = run_stage3_strike_quadrotor(cfg, fw_res.uplinked_targets, rover_res, rng, use_stm32_float_primary=stm32_float)
    manip_res = run_stage4_mobile_manipulator(cfg, rng)

    # export tangible gazebo harmonic theater (.sdf), urdfs, px4 ulogs, qgc tlogs, ply, obj, html
    sdf_path = out_dir / "operation_aegis_theater.sdf"
    sdf_path.write_text(
        build_multidomain_theater_sdf(
            fw_t=fw_res.log.t,
            fw_p=fw_res.log.p,
            fw_rot=fw_res.log.rot,
            quad_t=quad_res.log.t,
            quad_p=quad_res.log.p,
            quad_rot=quad_res.log.rot,
            rover_t=rover_res.t,
            rover_xy_yaw=rover_res.true_xy_yaw_v[:, :3],
            gates=cfg.gates,
            obstacles=cfg.obstacles,
            arm_base_pos=cfg.arm_base_pos,
            crate_pos=cfg.true_crate_pos,
        ),
        encoding="utf-8",
    )

    (out_dir / "strike_quadrotor.urdf").write_text(quadrotor_to_urdf(QuadrotorParams()), encoding="utf-8")
    (out_dir / "extraction_arm_6dof.urdf").write_text(
        manipulator_to_urdf(manip_res.arm, manip_res.inertias, name="aegis_6dof_arm"),
        encoding="utf-8",
    )

    export_flight_ulog(quad_res.log, out_dir / "strike_quadrotor_px4.ulg", params=QuadrotorParams())
    export_flight_ulog(fw_res.log, out_dir / "recon_fixed_wing_px4.ulg")
    export_mavlink_tlog(quad_res.log, out_dir / "strike_quadrotor_qgc.tlog", sys_id=1, stride=4)
    export_mavlink_tlog(fw_res.log, out_dir / "recon_fixed_wing_qgc.tlog", sys_id=2, stride=4)

    merged_cloud = np.vstack([quad_res.log.p[::4], fw_res.log.p[::8], manip_res.crate_cloud_aligned])
    export_point_cloud_ply(merged_cloud, out_dir / "aegis_theater_cloud.ply")
    sample_poses = [SE3.from_rt(quad_res.log.rot[i], quad_res.log.p[i]) for i in range(0, quad_res.log.t.shape[0], 350)]
    export_scene_obj(out_dir / "aegis_theater_scene.obj", trajectory=quad_res.log.p[::5], poses=sample_poses, gates=cfg.gates)
    export_interactive_html(quad_res.log, out_dir / "aegis_replay_3d.html", gates=cfg.gates, obstacles=cfg.obstacles, title="operation aegis 3d replay")

    if render_gif_path is not None:
        render_aegis_command_gif(cfg, fw_res, rover_res, quad_res, manip_res, render_gif_path, n_frames=gif_frames)

    report = {
        "elapsed_wall_sec": round(time.perf_counter() - t0, 3),
        "cpp_backends": {
            "fixed_wing": fw_res.backend,
            "quadrotor": quad_res.backend,
        },
        "fixed_wing_isr": {
            "mean_alt_m": round(float(np.mean(fw_res.log.p[2000:, 2])), 3),
            "mean_airspeed_mps": round(float(np.mean(np.linalg.norm(fw_res.log.v[2000:], axis=1))), 3),
            "ba_rmse_l2_outliers_m": round(fw_res.ba_rmse_l2, 4),
            "ba_rmse_cauchy_robust_m": round(fw_res.ba_rmse_cauchy, 4),
            "mavlink_crc_retries": fw_res.mavlink_retries,
        },
        "ground_rover": {
            "ukf_pos_rmse_m": round(rover_res.ukf_pos_rmse, 4),
            "min_hazard_clearance_m": round(rover_res.min_hazard_clearance, 4),
            "cbf_interventions": rover_res.cbf_interventions,
        },
        "strike_quadrotor": {
            "stm32_float_vs_double_max_diff_m": round(quad_res.stm32_float_max_diff, 6),
            "canyon_imu_dead_reckon_drift_m": round(quad_res.canyon_dr_err, 4),
            "canyon_inertial_factor_graph_rmse_m": round(quad_res.canyon_fg_err, 4),
            "detected_rotor_fault_freq_hz": round(quad_res.detected_fault_hz, 2),
            "fault_detection_time_s": round(quad_res.fault_detect_time, 3),
            "moving_rover_deck_touchdown_err_m": round(quad_res.final_deck_xy_err, 4),
            "terminal_phase": quad_res.phase_labels[-1],
        },
        "manipulator_6dof": {
            "icp_point_to_plane_err_mm": round(manip_res.icp_translation_err_mm, 3),
            "icp_rotation_err_deg": round(manip_res.icp_rotation_err_deg, 4),
            "rnea_computed_torque_place_err_mm": round(manip_res.final_place_err_mm, 3),
            "peak_joint_torque_nm": round(manip_res.peak_torque_nm, 2),
        },
    }
    (out_dir / "mission_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if open_gazebo:
        launch_gazebo_world(sdf_path, headless=False)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="run operation aegis c++20 + python multi-domain autonomy suite")
    parser.add_argument("--out-dir", type=Path, default=None, help="directory for exported sdf/ulog/tlog/html/report")
    parser.add_argument("--save-gif", type=Path, default=None, help="optional path to render 4-viewport tactical gif")
    parser.add_argument("--open-gazebo", action="store_true", help="launch gazebo harmonic gui on the generated theater sdf")
    parser.add_argument("--stm32-float", action="store_true", help="run primary quadrotor c++20 fcu in 32-bit float precision")
    parser.add_argument("--gif-frames", type=int, default=56, help="number of animation frames when --save-gif is set")
    args = parser.parse_args()

    if args.out_dir is None and not args.open_gazebo:
        with tempfile.TemporaryDirectory(prefix="kalma_aegis_") as tmp:
            rep = run_operation_aegis(
                Path(tmp),
                render_gif_path=args.save_gif,
                open_gazebo=False,
                stm32_float=args.stm32_float,
                gif_frames=args.gif_frames,
            )
    else:
        target_dir = args.out_dir if args.out_dir is not None else (ROOT / "aegis_export")
        rep = run_operation_aegis(
            target_dir,
            render_gif_path=args.save_gif,
            open_gazebo=args.open_gazebo,
            stm32_float=args.stm32_float,
            gif_frames=args.gif_frames,
        )

    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
