"""unit tests for kalma.vision3d."""

import numpy as np

from kalma.lie import SE3, SO3
from kalma.vision3d import (
    PinholeCamera,
    calibrate_camera_zhang,
    eight_point_essential,
    estimate_homography_dlt,
    icp_point_to_plane,
    icp_point_to_point,
    recover_pose,
    solve_pnp_se3,
    triangulate_dlt,
)


def test_pinhole_project_unproject_roundtrip(rng: np.random.Generator) -> None:
    cam = PinholeCamera(fx=520.0, fy=515.0, cx=320.0, cy=240.0, k1=-0.12, k2=0.03, p1=0.002, p2=-0.001)
    pts_cam = np.column_stack([rng.uniform(-1.5, 1.5, 25), rng.uniform(-1.0, 1.0, 25), rng.uniform(3.0, 7.0, 25)])
    uv = cam.project(pts_cam)
    rays = cam.unproject(uv, depth=1.0)
    reconstructed = rays * pts_cam[:, 2:3]
    assert np.allclose(reconstructed, pts_cam, atol=1e-7)


def test_epipolar_triangulation_and_pnp(rng: np.random.Generator) -> None:
    cam = PinholeCamera(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    pts3d = np.column_stack([rng.uniform(-2.0, 2.0, 30), rng.uniform(-1.5, 1.5, 30), rng.uniform(4.0, 8.0, 30)])

    t_2_1_true = SE3.from_rt(SO3.from_euler_zyx(0.08, -0.15, 0.12), [0.8, -0.2, 0.3])
    uv1 = cam.project(pts3d)
    uv2 = cam.project_world(pts3d, t_2_1_true)

    e_est = eight_point_essential(uv1, uv2, cam.K)
    t_est = recover_pose(e_est, uv1, uv2, cam.K)

    rot_err = float(np.linalg.norm((t_est.rotation.inverse() @ t_2_1_true.rotation).log()))
    t_dir_true = t_2_1_true.translation / np.linalg.norm(t_2_1_true.translation)
    t_dir_est = t_est.translation / np.linalg.norm(t_est.translation)
    assert rot_err < 1e-5
    assert float(np.linalg.norm(t_dir_est - t_dir_true)) < 1e-5

    p1 = cam.K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    p2 = cam.K @ t_2_1_true.as_matrix()[:3, :]
    pts_tri = triangulate_dlt(p1, p2, uv1, uv2)
    assert np.allclose(pts_tri, pts3d, atol=1e-6)

    pnp_init = t_2_1_true @ SE3.exp([0.15, -0.1, 0.1, 0.05, -0.04, 0.03])
    pnp_est = solve_pnp_se3(pts3d, uv2, cam, init_pose=pnp_init)
    assert np.linalg.norm(pnp_est.boxminus(t_2_1_true)) < 1e-6


def test_icp_point_to_point_and_plane(rng: np.random.Generator) -> None:
    # structured wavy surface so point-to-plane constraints are well conditioned
    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, 10), np.linspace(-1.0, 1.0, 10))
    gz = 0.25 * np.sin(2.5 * gx) * np.cos(2.5 * gy)
    src = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    t_gt = SE3.from_rt(SO3.from_euler_zyx(0.08, -0.06, 0.12), [0.12, -0.08, 0.05])
    dst = (t_gt @ src.T).T

    t_p2p, rmse_p2p = icp_point_to_point(src, dst, max_iter=60, tol=1e-9)
    assert rmse_p2p < 1e-3
    assert np.linalg.norm(t_p2p.boxminus(t_gt)) < 5e-3

    t_p2pl, rmse_p2pl = icp_point_to_plane(src, dst, max_iter=60, tol=1e-9)
    assert rmse_p2pl < 1e-3
    assert np.linalg.norm(t_p2pl.boxminus(t_gt)) < 5e-3


def test_homography_and_zhang_camera_calibration() -> None:
    gx, gy = np.meshgrid(np.linspace(-0.4, 0.4, 6), np.linspace(-0.3, 0.3, 5))
    board_xy = np.column_stack([gx.ravel(), gy.ravel()])
    board_xyz = np.column_stack([board_xy, np.zeros(board_xy.shape[0])])

    cam_true = PinholeCamera(fx=620.0, fy=600.0, cx=325.0, cy=235.0)
    gt_poses = [
        SE3.from_rt(SO3.from_euler_zyx(0.25, -0.2, 0.1), [0.05, -0.02, 1.5]),
        SE3.from_rt(SO3.from_euler_zyx(-0.3, 0.15, -0.2), [-0.1, 0.08, 1.8]),
        SE3.from_rt(SO3.from_euler_zyx(0.1, 0.35, 0.25), [0.12, -0.05, 1.6]),
        SE3.from_rt(SO3.from_euler_zyx(-0.2, -0.32, 0.18), [-0.06, -0.1, 1.9]),
        SE3.from_rt(SO3.from_euler_zyx(0.32, 0.22, -0.3), [0.0, 0.04, 1.4]),
    ]
    views = [cam_true.project_world(board_xyz, pose) for pose in gt_poses]

    # verify planar homography maps board -> image pixels accurately
    h0 = estimate_homography_dlt(board_xy, views[0])
    proj_h = (h0 @ np.hstack([board_xy, np.ones((board_xy.shape[0], 1))]).T).T
    proj_uv = proj_h[:, :2] / proj_h[:, 2:3]
    assert np.allclose(proj_uv, views[0], atol=1e-9)

    cam_est, poses_est = calibrate_camera_zhang(board_xy, views, zero_skew=True)
    assert np.isclose(cam_est.fx, cam_true.fx, atol=1e-4)
    assert np.isclose(cam_est.fy, cam_true.fy, atol=1e-4)
    assert np.isclose(cam_est.cx, cam_true.cx, atol=1e-4)
    assert np.isclose(cam_est.cy, cam_true.cy, atol=1e-4)
    for p_est, p_gt in zip(poses_est, gt_poses):
        assert np.linalg.norm(p_est.boxminus(p_gt)) < 1e-5
