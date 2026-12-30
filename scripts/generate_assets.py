"""generate animated gifs and engineering plots for readme and docs."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kalma.control import LeeGeometricSE3
from kalma.embedded import QuadXMixer
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.flight import (
    Quadrotor6DoF,
    QuadrotorParams,
    QuadrotorState,
    simulate_autonomous_quadrotor,
    simulate_quadrotor,
)
from kalma.lie import SE3, SO3, UnitQuaternion
from kalma.planning import BSplineTrajectory, MinimumSnap, astar, informed_rrt_star, jps, rrt
from kalma.sim import GateSpec, ObstacleCylinder, save_fpv_simulator_gif
from kalma.slam import PoseGraph3D
from studies.benchmark_cpp20_vs_python import run_benchmark

ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    }
)


def _draw_triad(ax, origin: np.ndarray, rot: SO3, scale: float) -> list:
    r = rot.as_matrix()
    lines = []
    for i, color in enumerate(("#d62728", "#2ca02c", "#1f77b4")):
        end = origin + scale * r[:, i]
        (ln,) = ax.plot([origin[0], end[0]], [origin[1], end[1]], [origin[2], end[2]], color=color, lw=2.2)
        lines.append(ln)
    return lines


def generate_autonomous_flight_gif() -> Path:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)
    noise = IMUNoiseModel.default_mems()

    wps = np.array(
        [
            [0.0, 0.0, 1.0],
            [2.2, 1.4, 2.2],
            [4.2, 0.0, 1.8],
            [2.0, -1.5, 1.3],
            [0.0, 0.0, 1.0],
        ]
    )
    traj = MinimumSnap(wps, segment_times=[2.5, 2.5, 2.5, 2.5])
    init_true = QuadrotorState(p=wps[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])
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
        init_true,
        duration=traj.total_time + 0.5,
        dt=0.005,
        gps_period_steps=10,
        gps_std=0.03,
        true_ba=[0.03, -0.02, 0.01],
        true_bg=[0.004, -0.003, 0.002],
        wind_fn=lambda t: np.array([0.4, -0.25 * np.sin(0.5 * t), 0.0]),
        rng=np.random.default_rng(11),
    )

    fl = log.flight_log
    t_arr = fl.t
    ref_p = np.array([traj.position(float(t)) for t in t_arr])
    track_err = np.linalg.norm(fl.p - ref_p, axis=1)
    est_err = np.linalg.norm(log.est_p - fl.p, axis=1)
    idxs = np.linspace(0, len(t_arr) - 1, 60, dtype=int)

    fig = plt.figure(figsize=(10.2, 4.3), dpi=92)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor("#fafafa")
    ax3d.plot(ref_p[:, 0], ref_p[:, 1], ref_p[:, 2], color="#7f7f7f", ls="--", lw=1.3, label="minimum-snap ref")
    ax3d.scatter(wps[:, 0], wps[:, 1], wps[:, 2], color="#ff7f0e", s=24, zorder=5, label="waypoints")
    (true_line,) = ax3d.plot([], [], [], color="#1f77b4", lw=2.0, label="true 6-dof path")
    (est_line,) = ax3d.plot([], [], [], color="#2ca02c", lw=1.4, ls=":", label="eskf estimate")
    ax3d.set_xlim(-0.5, 4.6)
    ax3d.set_ylim(-2.0, 2.0)
    ax3d.set_zlim(0.6, 2.6)
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("z (m)")
    ax3d.set_title("sensor-in-the-loop flight (imu + eskf + lee se3)")
    ax3d.legend(loc="upper left", fontsize=7.5)
    ax3d.view_init(elev=24, azim=-55)

    ax2d = fig.add_subplot(1, 2, 2)
    (e_track_ln,) = ax2d.plot([], [], color="#1f77b4", lw=1.8, label="tracking error")
    (e_est_ln,) = ax2d.plot([], [], color="#2ca02c", lw=1.5, label="eskf pos error")
    ax2d.set_xlim(0.0, float(t_arr[-1]))
    ax2d.set_ylim(0.0, max(float(np.max(track_err)) * 1.25, 0.15))
    ax2d.set_xlabel("time (s)")
    ax2d.set_ylabel("error norm (m)")
    ax2d.set_title("live tracking and estimation error")
    ax2d.legend(loc="upper right", fontsize=8)
    time_txt = ax2d.text(0.03, 0.90, "", transform=ax2d.transAxes, fontsize=8.5, color="#333333")
    fig.subplots_adjust(left=0.04, right=0.97, top=0.90, bottom=0.14, wspace=0.28)

    triad_artists: list = []

    def update(frame_idx: int):
        nonlocal triad_artists
        for ln in triad_artists:
            ln.remove()
        k = int(idxs[frame_idx])
        true_line.set_data_3d(fl.p[: k + 1, 0], fl.p[: k + 1, 1], fl.p[: k + 1, 2])
        est_line.set_data_3d(log.est_p[: k + 1, 0], log.est_p[: k + 1, 1], log.est_p[: k + 1, 2])
        triad_artists = _draw_triad(ax3d, fl.p[k], fl.rot[k], scale=0.55)
        e_track_ln.set_data(t_arr[: k + 1], track_err[: k + 1])
        e_est_ln.set_data(t_arr[: k + 1], est_err[: k + 1])
        time_txt.set_text(f"t = {t_arr[k]:.1f} s  |  track = {track_err[k]:.3f} m")
        return [true_line, est_line, e_track_ln, e_est_ln, time_txt, *triad_artists]

    anim = FuncAnimation(fig, update, frames=len(idxs), blit=False, interval=65)
    out = ASSETS / "autonomous_flight.gif"
    anim.save(out, writer=PillowWriter(fps=15))
    plt.close(fig)
    return out


def generate_lee_recovery_gif() -> Path:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    ctrl = LeeGeometricSE3(
        mass=params.mass,
        inertia=params.inertia,
        kp=[6.0, 6.0, 8.0],
        kv=[4.0, 4.0, 5.0],
        k_r=[2.5, 2.5, 1.0],
        k_w=[0.35, 0.35, 0.2],
        max_thrust=params.max_thrust,
    )
    init = QuadrotorState(
        p=[0.0, 0.0, 5.0],
        v=[0.0, 0.0, 0.0],
        rot=SO3.from_axis_angle([1.0, 0.0, 0.0], np.deg2rad(178.0)),
        omega=[0.0, 0.0, 0.0],
    )
    log = simulate_quadrotor(quad, ctrl, lambda _: {"p_d": [0.0, 0.0, 5.0]}, init, duration=6.0, dt=0.004)
    t_arr = log.t
    att_deg = np.array([np.rad2deg(np.linalg.norm(r.log())) for r in log.rot])
    idxs = np.linspace(0, len(t_arr) - 1, 52, dtype=int)

    fig = plt.figure(figsize=(10.2, 4.2), dpi=105)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor("#fafafa")
    ax3d.scatter([0.0], [0.0], [5.0], color="#ff7f0e", s=36, label="hover target")
    (path_ln,) = ax3d.plot([], [], [], color="#1f77b4", lw=1.8, label="trajectory")
    z_min = float(np.min(log.p[:, 2])) - 0.5
    z_max = float(np.max(log.p[:, 2])) + 0.6
    ax3d.set_xlim(-1.0, 1.0)
    ax3d.set_ylim(-1.6, 1.6)
    ax3d.set_zlim(z_min, z_max)
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("z (m)")
    ax3d.set_title("lee se(3) near-inverted recovery (178 deg)")
    ax3d.legend(loc="upper left", fontsize=8)
    ax3d.view_init(elev=18, azim=-40)

    ax2d = fig.add_subplot(1, 2, 2)
    (att_ln,) = ax2d.plot([], [], color="#d62728", lw=2.0, label="attitude error (deg)")
    ax2d.set_xlim(0.0, float(t_arr[-1]))
    ax2d.set_ylim(-5.0, 190.0)
    ax2d.set_xlabel("time (s)")
    ax2d.set_ylabel("attitude error (deg)", color="#d62728")
    ax2d.tick_params(axis="y", labelcolor="#d62728")

    ax2r = ax2d.twinx()
    ax2r.grid(False)
    (alt_ln,) = ax2r.plot([], [], color="#1f77b4", lw=1.8, ls="--", label="altitude z (m)")
    ax2r.set_ylim(z_min, z_max)
    ax2r.set_ylabel("altitude z (m)", color="#1f77b4")
    ax2r.tick_params(axis="y", labelcolor="#1f77b4")
    ax2d.set_title("attitude and altitude convergence")

    lines = [att_ln, alt_ln]
    ax2d.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8)
    fig.subplots_adjust(left=0.04, right=0.92, top=0.90, bottom=0.14, wspace=0.38)

    triad_artists: list = []

    def update(frame_idx: int):
        nonlocal triad_artists
        for ln in triad_artists:
            ln.remove()
        k = int(idxs[frame_idx])
        path_ln.set_data_3d(log.p[: k + 1, 0], log.p[: k + 1, 1], log.p[: k + 1, 2])
        triad_artists = _draw_triad(ax3d, log.p[k], log.rot[k], scale=0.65)
        att_ln.set_data(t_arr[: k + 1], att_deg[: k + 1])
        alt_ln.set_data(t_arr[: k + 1], log.p[: k + 1, 2])
        return [path_ln, att_ln, alt_ln, *triad_artists]

    anim = FuncAnimation(fig, update, frames=len(idxs), blit=False, interval=70)
    out = ASSETS / "lee_178_recovery.gif"
    anim.save(out, writer=PillowWriter(fps=15))
    plt.close(fig)
    return out


def generate_pose_graph_slam_gif() -> Path:
    gt = [
        SE3.identity(),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, 0.0), [2.0, 0.0, 0.2]),
        SE3.from_rt(SO3.from_euler_zyx(0.05, -0.05, 0.5 * np.pi), [4.0, 0.0, 0.5]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.05, 0.5 * np.pi), [4.0, 2.0, 0.7]),
        SE3.from_rt(SO3.from_euler_zyx(-0.05, 0.0, np.pi), [4.0, 4.0, 0.4]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, np.pi), [2.0, 4.0, 0.2]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, -0.5 * np.pi), [0.0, 4.0, 0.1]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, -0.5 * np.pi), [0.0, 2.0, 0.0]),
    ]
    drift = np.array([0.08, -0.06, 0.04, 0.02, -0.01, 0.04])
    info = np.diag([100.0, 100.0, 100.0, 200.0, 200.0, 200.0])

    init_poses = [gt[0]]
    curr = gt[0]
    for i in range(1, len(gt)):
        curr = curr @ (gt[i - 1].inverse() @ gt[i]) @ SE3.exp(drift)
        init_poses.append(curr)

    # collect optimization snapshots by running progressive max_iter steps
    snapshots: list[list[SE3]] = [init_poses]
    costs: list[float] = []
    for it in range(1, 7):
        g = PoseGraph3D()
        for i, p in enumerate(init_poses):
            g.add_node(i, p, fixed=(i == 0))
        for i in range(1, len(gt)):
            g.add_between_factor(i - 1, i, gt[i - 1].inverse() @ gt[i], info)
        g.add_between_factor(len(gt) - 1, 0, gt[-1].inverse() @ gt[0], info * 2.0)
        opt, res = g.optimize(max_iter=it, tol=1e-12)
        snapshots.append([opt[i] for i in range(len(gt))])
        costs.append(max(res.cost, 1e-18))

    # compute initial cost cleanly from snapshot 0
    g0 = PoseGraph3D()
    for i, p in enumerate(init_poses):
        g0.add_node(i, p, fixed=(i == 0))
    for i in range(1, len(gt)):
        g0.add_between_factor(i - 1, i, gt[i - 1].inverse() @ gt[i], info)
    g0.add_between_factor(len(gt) - 1, 0, gt[-1].inverse() @ gt[0], info * 2.0)
    _, res0 = g0.optimize(max_iter=0, tol=1e-12)
    costs = [max(res0.cost, 1e-18), *costs]

    def loop_pts(poses: list[SE3]) -> np.ndarray:
        arr = np.array([p.translation for p in poses])
        return np.vstack([arr, arr[0]])

    gt_pts = loop_pts(gt)
    # interpolate smoothly between consecutive solver iterations with start/end holds
    frames: list[tuple[np.ndarray, float, float]] = []
    for _ in range(5):
        frames.append((loop_pts(snapshots[0]), 0.0, costs[0]))
    for i in range(len(snapshots) - 1):
        p_a = loop_pts(snapshots[i])
        p_b = loop_pts(snapshots[i + 1])
        for alpha in np.linspace(0.0, 1.0, 5, endpoint=False):
            pts = (1.0 - alpha) * p_a + alpha * p_b
            c = 10.0 ** ((1.0 - alpha) * np.log10(costs[i]) + alpha * np.log10(costs[i + 1]))
            frames.append((pts, i + float(alpha), c))
    for _ in range(8):
        frames.append((loop_pts(snapshots[-1]), float(len(snapshots) - 1), costs[-1]))

    fig = plt.figure(figsize=(9.6, 4.1), dpi=105)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor("#fafafa")
    ax3d.plot(gt_pts[:, 0], gt_pts[:, 1], gt_pts[:, 2], color="#222222", ls="--", lw=1.6, label="ground truth")
    (est_ln,) = ax3d.plot([], [], [], "o-", color="#d62728", lw=2.0, ms=4.5, label="optimized poses")
    (closure_ln,) = ax3d.plot([], [], [], color="#2ca02c", lw=1.6, ls=":", label="loop closure edge")
    ax3d.set_xlim(-0.8, 5.2)
    ax3d.set_ylim(-0.8, 5.0)
    ax3d.set_zlim(-0.3, 1.1)
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("z (m)")
    ax3d.set_title("3d pose graph slam (se(3) loop closure)")
    ax3d.legend(loc="upper left", fontsize=8)
    ax3d.view_init(elev=25, azim=-60)

    ax2d = fig.add_subplot(1, 2, 2)
    ax2d.set_yscale("log")
    it_xs = np.arange(len(costs))
    ax2d.plot(it_xs, costs, color="#cccccc", lw=1.4, ls="--")
    (cost_ln,) = ax2d.plot([], [], "o-", color="#1f77b4", lw=2.0, ms=5)
    ax2d.set_xlim(-0.2, len(costs) - 0.8)
    ax2d.set_ylim(1e-18, max(costs[0] * 5.0, 10.0))
    ax2d.set_xlabel("lm iteration")
    ax2d.set_ylabel("residual cost (log scale)")
    ax2d.set_title("manifold levenberg-marquardt convergence")
    lbl = ax2d.text(
        0.96,
        0.92,
        "",
        transform=ax2d.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffff", edgecolor="#dddddd", alpha=0.92),
    )
    fig.subplots_adjust(left=0.04, right=0.97, top=0.90, bottom=0.14, wspace=0.32)

    def update(frame_idx: int):
        pts, it_val, c_val = frames[frame_idx]
        est_ln.set_data_3d(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2])
        closure_ln.set_data_3d([pts[-2, 0], pts[0, 0]], [pts[-2, 1], pts[0, 1]], [pts[-2, 2], pts[0, 2]])
        k_done = int(np.floor(it_val))
        cost_ln.set_data(it_xs[: k_done + 1], costs[: k_done + 1])
        rmse = float(np.sqrt(np.mean(np.sum((pts[:-1] - gt_pts[:-1]) ** 2, axis=1))))
        lbl.set_text(f"iter = {k_done}  |  rmse = {rmse:.2e} m  |  cost = {c_val:.1e}")
        return [est_ln, closure_ln, cost_ln, lbl]

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False, interval=100)
    out = ASSETS / "pose_graph_slam.gif"
    anim.save(out, writer=PillowWriter(fps=10))
    plt.close(fig)
    return out


def generate_eskf_consistency_png() -> Path:
    rng = np.random.default_rng(7)
    dt = 0.01
    n_steps = 600
    gravity = np.array([0.0, 0.0, -9.80665])
    true_ba = np.array([0.08, -0.05, 0.04])
    true_bg = np.array([0.01, -0.015, 0.008])
    noise = IMUNoiseModel(accel_noise_density=5e-3, gyro_noise_density=5e-4, accel_random_walk=1e-4, gyro_random_walk=1e-5)

    p_true = np.zeros(3)
    v_true = np.zeros(3)
    q_true = UnitQuaternion.identity()
    init_cov = np.diag([*(3 * [0.1]), *(3 * [0.1]), *(3 * [0.05]), *(3 * [0.05]), *(3 * [0.01])])
    eskf = ESKF(ESKFState([0.1, -0.1, 0.05], np.zeros(3), UnitQuaternion.identity(), np.zeros(3), np.zeros(3), init_cov), noise)

    ts = np.arange(n_steps) * dt
    ps_true = np.empty((n_steps, 3))
    ps_est = np.empty((n_steps, 3))
    p_err = np.empty((n_steps, 3))
    p_3sig = np.empty((n_steps, 3))
    bas = np.empty((n_steps, 3))
    bgs = np.empty((n_steps, 3))
    gps_pts = []

    r_gps = (0.05**2) * np.eye(3)
    for k in range(n_steps):
        t = ts[k]
        a_world = np.array([1.2 * np.cos(0.8 * t), 1.0 * np.sin(1.1 * t), 0.3 * np.cos(0.6 * t)])
        w_body = np.array([0.25 * np.sin(0.9 * t), 0.2 * np.cos(0.7 * t), 0.3])
        a_meas = q_true.inverse().rotate(a_world - gravity) + true_ba + rng.normal(0.0, noise.accel_noise_density / np.sqrt(dt), 3)
        w_meas = w_body + true_bg + rng.normal(0.0, noise.gyro_noise_density / np.sqrt(dt), 3)

        p_true = p_true + v_true * dt + 0.5 * a_world * (dt * dt)
        v_true = v_true + a_world * dt
        q_true = q_true @ UnitQuaternion.from_rotvec(w_body * dt)

        eskf.predict(a_meas, w_meas, dt)
        if k % 10 == 0:
            z = p_true + rng.normal(0.0, 0.05, 3)
            gps_pts.append(z)
            eskf.update_position(z, r_gps)

        ps_true[k] = p_true
        ps_est[k] = eskf.state.p
        p_err[k] = p_true - eskf.state.p
        p_3sig[k] = 3.0 * np.sqrt(np.diag(eskf.state.cov)[0:3])
        bas[k] = eskf.state.ba
        bgs[k] = eskf.state.bg

    gps_arr = np.array(gps_pts)
    fig = plt.figure(figsize=(11.0, 7.6), dpi=180)

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.set_facecolor("#fafafa")
    ax1.plot(ps_true[:, 0], ps_true[:, 1], ps_true[:, 2], color="#222222", lw=1.8, label="ground truth")
    ax1.scatter(gps_arr[:, 0], gps_arr[:, 1], gps_arr[:, 2], color="#ff7f0e", s=8, alpha=0.5, label="noisy gps")
    ax1.plot(ps_est[:, 0], ps_est[:, 1], ps_est[:, 2], color="#1f77b4", lw=1.6, ls="--", label="eskf estimate")
    ax1.set_title("3d trajectory fusion")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_zlabel("z (m)")
    ax1.legend(fontsize=7.5)

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(ts, p_err[:, 0], color="#1f77b4", lw=1.4, label="x error")
    ax2.fill_between(ts, -p_3sig[:, 0], p_3sig[:, 0], color="#1f77b4", alpha=0.18, label="3-sigma bound")
    ax2.set_title("position x error vs 3-sigma covariance")
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("error (m)")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(2, 2, 3)
    for i, (lbl, col) in enumerate((("ba_x", "#d62728"), ("ba_y", "#2ca02c"), ("ba_z", "#1f77b4"))):
        ax3.plot(ts, bas[:, i], color=col, lw=1.6, label=lbl)
        ax3.axhline(true_ba[i], color=col, ls=":", lw=1.1, alpha=0.8)
    ax3.set_title("accelerometer bias convergence (dotted = truth)")
    ax3.set_xlabel("time (s)")
    ax3.set_ylabel("bias (m/s^2)")
    ax3.legend(fontsize=8, ncol=3)

    ax4 = fig.add_subplot(2, 2, 4)
    for i, (lbl, col) in enumerate((("bg_x", "#d62728"), ("bg_y", "#2ca02c"), ("bg_z", "#1f77b4"))):
        ax4.plot(ts, bgs[:, i], color=col, lw=1.6, label=lbl)
        ax4.axhline(true_bg[i], color=col, ls=":", lw=1.1, alpha=0.8)
    ax4.set_title("gyroscope bias convergence (dotted = truth)")
    ax4.set_xlabel("time (s)")
    ax4.set_ylabel("bias (rad/s)")
    ax4.legend(fontsize=8, ncol=3)

    fig.tight_layout()
    out = ASSETS / "eskf_consistency.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_planning_comparison_png() -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 3.9), dpi=180)

    # panel 1: a* vs jps on 2d obstacle grid
    grid = np.zeros((14, 14), dtype=np.int8)
    grid[2:11, 5] = 1
    grid[6, 5:11] = 1
    p_a = np.array(astar(grid, (0, 0), (12, 12)))
    p_j = np.array(jps(grid, (0, 0), (12, 12)))
    ax1.imshow(grid, cmap="Greys", origin="lower", alpha=0.8)
    ax1.plot(p_a[:, 1], p_a[:, 0], color="#1f77b4", lw=2.6, label="a*")
    ax1.plot(p_j[:, 1], p_j[:, 0], color="#d62728", lw=1.5, ls="--", label="jps")
    ax1.scatter([0, 12], [0, 12], color=["#2ca02c", "#ff7f0e"], s=50, zorder=5)
    ax1.set_title("grid search: a* vs jps")
    ax1.set_xlabel("col")
    ax1.set_ylabel("row")
    ax1.legend(loc="upper left", fontsize=8)

    # panel 2: rrt vs informed rrt*
    center = np.array([5.0, 5.0])
    radius = 1.7
    is_free = lambda pt: bool(np.linalg.norm(pt - center) > radius)
    bounds = (np.array([0.0, 0.0]), np.array([10.0, 10.0]))
    p_rrt = rrt([0.0, 0.0], [10.0, 10.0], bounds, is_free, step_size=0.6, max_iter=1500, rng=np.random.default_rng(1))
    p_inf = informed_rrt_star([0.0, 0.0], [10.0, 10.0], bounds, is_free, step_size=0.6, max_iter=900, rewire_radius=1.6, rng=np.random.default_rng(3))
    circle = plt.Circle(center, radius, color="#555555", alpha=0.45)
    ax2.add_patch(circle)
    ax2.plot(p_rrt[:, 0], p_rrt[:, 1], color="#ff7f0e", lw=1.6, ls="--", label="rrt")
    ax2.plot(p_inf[:, 0], p_inf[:, 1], color="#2ca02c", lw=2.2, label="informed rrt*")
    ax2.scatter([0.0, 10.0], [0.0, 10.0], color=["#2ca02c", "#d62728"], s=45, zorder=5)
    ax2.set_xlim(-0.3, 10.3)
    ax2.set_ylim(-0.3, 10.3)
    ax2.set_aspect("equal", "box")
    ax2.set_title("sampling: rrt vs informed rrt*")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.legend(loc="upper left", fontsize=8)

    # panel 3: minimum-snap vs b-spline
    wps = np.array([[0.0, 0.0], [2.0, 2.5], [4.5, 0.5], [6.5, 2.8]])
    ms = MinimumSnap(wps, segment_times=[2.0, 2.0, 2.0])
    bs = BSplineTrajectory(wps, degree=3, duration=6.0)
    ts = np.linspace(0.0, 6.0, 200)
    ms_pts = np.array([ms.position(float(t)) for t in ts])
    bs_pts = np.array([bs.position(float(t)) for t in ts])
    ax3.plot(wps[:, 0], wps[:, 1], "o:", color="#7f7f7f", lw=1.0, ms=5, label="waypoints")
    ax3.plot(ms_pts[:, 0], ms_pts[:, 1], color="#1f77b4", lw=2.2, label="minimum-snap")
    ax3.plot(bs_pts[:, 0], bs_pts[:, 1], color="#9467bd", lw=2.0, ls="--", label="b-spline (deg 3)")
    ax3.set_title("continuous trajectory generation")
    ax3.set_xlabel("x (m)")
    ax3.set_ylabel("y (m)")
    ax3.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out = ASSETS / "planning_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_benchmark_png() -> Path:
    res = run_benchmark()
    ops = list(res.keys())
    labels = ["so3\nexp+log", "se3\nexp+log", "lee se(3)\ncompute", "15-state eskf\npred+upd"]
    py_vals = [res[k]["python"] for k in ops]
    d_vals = [res[k]["cpp_double"] for k in ops]
    f_vals = [res[k]["cpp_float"] for k in ops]

    x = np.arange(len(ops))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=180)
    b1 = ax.bar(x - w, py_vals, w, color="#ff7f0e", label="python (numpy float64)")
    b2 = ax.bar(x, d_vals, w, color="#1f77b4", label="c++20 header-only (double)")
    b3 = ax.bar(x + w, f_vals, w, color="#2ca02c", label="c++20 header-only (float / stm32)")
    ax.set_yscale("log")
    ax.set_ylim(0.01, max(py_vals) * 6.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("latency per op (us, log scale)")
    ax.set_title("kalma runtime benchmark: python vs no-malloc c++20 (-o3)")
    ax.legend(loc="upper left", fontsize=8.5)

    for i in range(len(ops)):
        spd = py_vals[i] / d_vals[i]
        ax.text(x[i] - w, py_vals[i] * 1.22, f"{py_vals[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i], d_vals[i] * 1.25, f"{spd:.0f}x\nfaster", ha="center", va="bottom", fontsize=7, color="#1f77b4")
        ax.text(x[i] + w, f_vals[i] * 1.22, f"{f_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color="#2ca02c")

    fig.tight_layout()
    out = ASSETS / "cpp20_vs_python_benchmark.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_fpv_hud_sim_gif() -> Path:
    params = QuadrotorParams()
    quad = Quadrotor6DoF(params)
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=params.max_thrust / 4.0)
    ctrl = LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust)
    noise = IMUNoiseModel.default_mems()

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
    init_true = QuadrotorState(p=wps[0], v=[0.0, 0.0, 0.0], rot=SO3.identity(), omega=[0.0, 0.0, 0.0])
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
        init_true,
        duration=traj.total_time + 0.4,
        dt=0.005,
        gps_period_steps=10,
        gps_std=0.03,
        true_ba=[0.03, -0.02, 0.01],
        true_bg=[0.004, -0.003, 0.002],
        wind_fn=lambda t: np.array([0.3, -0.2 * np.sin(0.6 * t), 0.0]),
        rng=np.random.default_rng(11),
    )
    ref_p = np.array([traj.position(float(t)) for t in log.flight_log.t])
    out = ASSETS / "fpv_hud_sim.gif"
    save_fpv_simulator_gif(
        log,
        out,
        gates=gates,
        obstacles=obstacles,
        ref_positions=ref_p,
        n_frames=56,
        fps=14,
        supersample=2,
    )
    return out


def main() -> None:
    generators = [
        generate_fpv_hud_sim_gif,
        generate_autonomous_flight_gif,
        generate_lee_recovery_gif,
        generate_pose_graph_slam_gif,
        generate_eskf_consistency_png,
        generate_planning_comparison_png,
        generate_benchmark_png,
    ]
    for fn in generators:
        out = fn()
        size_kb = out.stat().st_size / 1024.0
        print(f"saved {out.name:34s} {size_kb:7.1f} kb")


if __name__ == "__main__":
    main()
