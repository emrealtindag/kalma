"""unit tests for kalma.slam."""

import numpy as np

from kalma.core import finite_diff_jacobian, is_spd
from kalma.estimation import IMUNoiseModel
from kalma.lie import SE2, SE3, SO3
from kalma.slam import (
    BundleAdjustment,
    IMUPreintegrator,
    InertialFactorGraph,
    NavNode,
    PoseGraph2D,
    PoseGraph3D,
)
from kalma.vision3d import PinholeCamera


def test_imu_preintegration_noiseless_and_bias_jacobians() -> None:
    noise = IMUNoiseModel.default_mems()
    dt = 0.01
    gravity = np.array([0.0, 0.0, -9.80665])

    ba_init = np.array([0.02, -0.01, 0.03])
    bg_init = np.array([0.005, -0.003, 0.004])

    r_i = SO3.from_euler_zyx(0.1, -0.2, 0.5)
    v_i = np.array([1.0, -0.5, 0.2])
    p_i = np.array([0.5, 1.0, -0.3])

    def run_preint(ba: np.ndarray, bg: np.ndarray, n_steps: int = 40) -> IMUPreintegrator:
        pre = IMUPreintegrator(noise, ba_init=ba, bg_init=bg)
        for k in range(n_steps):
            t = k * dt
            a_m = np.array([0.8 * np.cos(2.0 * t), -0.6 * np.sin(1.5 * t), 9.81 + 0.3 * np.sin(t)])
            w_m = np.array([0.2 * np.sin(t), -0.15 * np.cos(1.3 * t), 0.35])
            pre.integrate(a_m, w_m, dt)
        return pre

    # integrate ground-truth trajectory with same discrete rule
    r_gt, v_gt, p_gt = r_i, v_i.copy(), p_i.copy()
    pre = IMUPreintegrator(noise, ba_init=ba_init, bg_init=bg_init)
    for k in range(40):
        t = k * dt
        a_m = np.array([0.8 * np.cos(2.0 * t), -0.6 * np.sin(1.5 * t), 9.81 + 0.3 * np.sin(t)])
        w_m = np.array([0.2 * np.sin(t), -0.15 * np.cos(1.3 * t), 0.35])
        pre.integrate(a_m, w_m, dt)
        a_u = a_m - ba_init
        w_u = w_m - bg_init
        a_w = r_gt.act(a_u) + gravity
        p_gt = p_gt + v_gt * dt + 0.5 * a_w * (dt * dt)
        v_gt = v_gt + a_w * dt
        r_gt = r_gt @ SO3.exp(w_u * dt)

    assert is_spd(pre.cov, atol=1e-15)
    res = pre.residual(r_i, v_i, p_i, r_gt, v_gt, p_gt, ba_init, bg_init, gravity=gravity)
    assert np.linalg.norm(res) < 1e-10

    # verify all 5 analytical bias jacobians against finite differences
    j_r_dbg = finite_diff_jacobian(
        lambda bg: (pre.delta_r.inverse() @ run_preint(ba_init, bg).delta_r).log(),
        bg_init,
        eps=1e-6,
    )
    j_v_dbg = finite_diff_jacobian(lambda bg: run_preint(ba_init, bg).delta_v, bg_init, eps=1e-6)
    j_v_dba = finite_diff_jacobian(lambda ba: run_preint(ba, bg_init).delta_v, ba_init, eps=1e-6)
    j_p_dbg = finite_diff_jacobian(lambda bg: run_preint(ba_init, bg).delta_p, bg_init, eps=1e-6)
    j_p_dba = finite_diff_jacobian(lambda ba: run_preint(ba, bg_init).delta_p, ba_init, eps=1e-6)

    assert np.allclose(pre.dr_dbg, j_r_dbg, atol=1e-5)
    assert np.allclose(pre.dv_dbg, j_v_dbg, atol=1e-5)
    assert np.allclose(pre.dv_dba, j_v_dba, atol=1e-5)
    assert np.allclose(pre.dp_dbg, j_p_dbg, atol=1e-5)
    assert np.allclose(pre.dp_dba, j_p_dba, atol=1e-5)


def test_pose_graph_2d_loop_closure() -> None:
    # square loop with 8 poses returning to origin
    n = 8
    gt = [
        SE2.from_xy_theta(0.0, 0.0, 0.0),
        SE2.from_xy_theta(2.0, 0.0, 0.0),
        SE2.from_xy_theta(4.0, 0.0, 0.5 * np.pi),
        SE2.from_xy_theta(4.0, 2.0, 0.5 * np.pi),
        SE2.from_xy_theta(4.0, 4.0, np.pi),
        SE2.from_xy_theta(2.0, 4.0, np.pi),
        SE2.from_xy_theta(0.0, 4.0, -0.5 * np.pi),
        SE2.from_xy_theta(0.0, 2.0, -0.5 * np.pi),
    ]
    drift = np.array([0.08, -0.05, 0.04])
    info = np.diag([100.0, 100.0, 200.0])

    graph = PoseGraph2D()
    est = gt[0]
    init_poses: list[SE2] = [est]
    graph.add_node(0, est, fixed=True)
    for i in range(1, n):
        rel_true = gt[i - 1].inverse() @ gt[i]
        est = est @ rel_true @ SE2.exp(drift)
        init_poses.append(est)
        graph.add_node(i, est)
        graph.add_between_factor(i - 1, i, rel_true, info)

    # accurate loop-closure edge back to node 0
    graph.add_between_factor(n - 1, 0, gt[n - 1].inverse() @ gt[0], info * 2.0)

    def rmse(poses: list[SE2]) -> float:
        return float(np.sqrt(np.mean([np.sum((p.translation - g.translation) ** 2) for p, g in zip(poses, gt)])))

    rmse_before = rmse(init_poses)
    opt_dict, result = graph.optimize(max_iter=50, tol=1e-8)
    rmse_after = rmse([opt_dict[i] for i in range(n)])

    assert result.converged
    assert rmse_after < 0.05 * rmse_before


def test_pose_graph_3d_loop_closure() -> None:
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
    n = len(gt)
    drift = np.array([0.08, -0.06, 0.04, 0.02, -0.01, 0.04])
    info = np.diag([100.0, 100.0, 100.0, 200.0, 200.0, 200.0])

    graph = PoseGraph3D()
    est = gt[0]
    init_poses: list[SE3] = [est]
    graph.add_node(0, est, fixed=True)
    for i in range(1, n):
        rel_true = gt[i - 1].inverse() @ gt[i]
        est = est @ rel_true @ SE3.exp(drift)
        init_poses.append(est)
        graph.add_node(i, est)
        graph.add_between_factor(i - 1, i, rel_true, info)

    graph.add_between_factor(n - 1, 0, gt[n - 1].inverse() @ gt[0], info * 2.0)

    def rmse(poses: list[SE3]) -> float:
        return float(np.sqrt(np.mean([np.sum((p.translation - g.translation) ** 2) for p, g in zip(poses, gt)])))

    rmse_before = rmse(init_poses)
    opt_dict, result = graph.optimize(max_iter=50, tol=1e-8)
    rmse_after = rmse([opt_dict[i] for i in range(n)])

    assert result.converged
    assert rmse_after < 0.05 * rmse_before
    assert result.cost < 1e-10


def test_bundle_adjustment_recovers_cameras_and_points(rng: np.random.Generator) -> None:
    cam = PinholeCamera(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    gt_cams = [
        SE3.identity(),
        SE3.from_rt(SO3.from_euler_zyx(0.05, -0.1, 0.05), [-0.6, 0.0, 0.1]),
        SE3.from_rt(SO3.from_euler_zyx(-0.04, 0.12, -0.04), [0.6, 0.1, 0.0]),
        SE3.from_rt(SO3.from_euler_zyx(0.06, 0.02, 0.08), [0.0, -0.5, 0.2]),
    ]
    gt_pts = np.column_stack([rng.uniform(-1.5, 1.5, 16), rng.uniform(-1.2, 1.2, 16), rng.uniform(4.0, 7.0, 16)])

    ba = BundleAdjustment(cam)
    for cid, pose in enumerate(gt_cams):
        # fix first camera and second camera scale direction via fixed point below
        init_pose = pose if cid == 0 else pose @ SE3.exp(rng.normal(0.0, 0.04, 6))
        ba.add_camera(cid, init_pose, fixed=(cid == 0))
    for pid, pt in enumerate(gt_pts):
        init_pt = pt if pid == 0 else pt + rng.normal(0.0, 0.08, 3)
        ba.add_point(pid, init_pt, fixed=(pid == 0))
    for cid, pose in enumerate(gt_cams):
        uvs = cam.project_world(gt_pts, pose)
        for pid, uv in enumerate(uvs):
            ba.add_observation(cid, pid, uv)

    _, _, res = ba.optimize(max_iter=40, tol=1e-9)
    n_obs = len(gt_cams) * len(gt_pts)
    reproj_rmse = float(np.sqrt(2.0 * res.cost / n_obs))
    assert reproj_rmse < 1e-4


def test_inertial_factor_graph_reduces_drift() -> None:
    noise = IMUNoiseModel.default_mems()
    dt = 0.02
    gravity = np.array([0.0, 0.0, -9.80665])
    true_ba = np.array([0.05, -0.03, 0.02])
    true_bg = np.array([0.005, -0.004, 0.003])

    r_curr = SO3.identity()
    v_curr = np.zeros(3)
    p_curr = np.zeros(3)
    gt_nodes: list[NavNode] = [NavNode(SE3.from_rt(r_curr, p_curr), v_curr, true_ba, true_bg)]
    preints: list[IMUPreintegrator] = []

    for kf in range(3):
        pre = IMUPreintegrator(noise, ba_init=np.zeros(3), bg_init=np.zeros(3))
        for k in range(25):
            t = (kf * 25 + k) * dt
            a_u = np.array([0.8 * np.cos(t), 0.5 * np.sin(t), 9.80665 + 0.2 * np.cos(t)])
            w_u = np.array([0.1 * np.sin(t), -0.08 * np.cos(t), 0.2])
            a_m = a_u + true_ba
            w_m = w_u + true_bg
            pre.integrate(a_m, w_m, dt)
            a_w = r_curr.act(a_u) + gravity
            p_curr = p_curr + v_curr * dt + 0.5 * a_w * (dt * dt)
            v_curr = v_curr + a_w * dt
            r_curr = r_curr @ SO3.exp(w_u * dt)
        preints.append(pre)
        gt_nodes.append(NavNode(SE3.from_rt(r_curr, p_curr), v_curr, true_ba, true_bg))

    graph = InertialFactorGraph()
    init_nodes: list[NavNode] = []
    for i, gt in enumerate(gt_nodes):
        if i == 0:
            node = NavNode(gt.pose, gt.v, np.zeros(3), np.zeros(3))
            graph.add_node(i, node)
            graph.add_pose_factor(i, gt.pose, np.diag([*(3 * [1e4]), *(3 * [1e4])]))
        else:
            node = NavNode(gt.pose @ SE3.exp([0.2, -0.15, 0.1, 0.02, -0.02, 0.03]), gt.v + [0.15, -0.1, 0.05], np.zeros(3), np.zeros(3))
            graph.add_node(i, node)
        init_nodes.append(node)
        graph.add_position_factor(i, gt.pose.translation, 100.0 * np.eye(3))
    for i, pre in enumerate(preints):
        graph.add_imu_factor(i, i + 1, pre, gravity=gravity)

    def pos_rmse(nodes: list[NavNode]) -> float:
        return float(np.sqrt(np.mean([np.sum((n.pose.translation - g.pose.translation) ** 2) for n, g in zip(nodes, gt_nodes)])))

    rmse_before = pos_rmse(init_nodes)
    opt_dict, _ = graph.optimize(max_iter=30, tol=1e-7)
    rmse_after = pos_rmse([opt_dict[i] for i in range(len(gt_nodes))])
    assert rmse_after < 0.15 * rmse_before
