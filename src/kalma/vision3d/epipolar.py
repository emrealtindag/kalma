"""epipolar geometry, dlt triangulation, pose recovery, and on-manifold pnp."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix
from kalma.lie.se3 import SE3
from kalma.lie.so3 import SO3
from kalma.optim import levenberg_marquardt_manifold
from kalma.vision3d.camera import PinholeCamera


def _normalize_points_2d(pts: ArrayF64) -> tuple[ArrayF64, ArrayF64]:
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    avg_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = np.sqrt(2.0) / max(avg_dist, 1e-12)
    t = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    norm_pts = shifted * scale
    return norm_pts, t


def eight_point_fundamental(pts1: Any, pts2: Any) -> ArrayF64:
    """normalized eight-point algorithm returning rank-2 fundamental matrix f."""
    p1 = as_matrix(pts1, cols=2, name="pts1")
    p2 = as_matrix(pts2, rows=p1.shape[0], cols=2, name="pts2")
    if p1.shape[0] < 8:
        raise ValueError("eight-point algorithm requires at least 8 correspondences")

    n1, t1 = _normalize_points_2d(p1)
    n2, t2 = _normalize_points_2d(p2)

    x1, y1 = n1[:, 0], n1[:, 1]
    x2, y2 = n2[:, 0], n2[:, 1]
    a = np.column_stack([x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, np.ones_like(x1)])
    _, _, vt = np.linalg.svd(a)
    f_norm = vt[-1].reshape(3, 3)

    u, s, vt_f = np.linalg.svd(f_norm)
    s[2] = 0.0
    f_rank2 = (u * s) @ vt_f
    f = t2.T @ f_rank2 @ t1
    norm = float(np.linalg.norm(f))
    return f / norm if norm > 0.0 else f


def essential_from_fundamental(f_mat: Any, k1: Any, k2: Any | None = None) -> ArrayF64:
    """compute essential matrix e = k2^T f k1 projected onto the essential manifold."""
    f = as_matrix(f_mat, rows=3, cols=3, name="F")
    km1 = as_matrix(k1, rows=3, cols=3, name="K1")
    km2 = km1 if k2 is None else as_matrix(k2, rows=3, cols=3, name="K2")
    e_raw = km2.T @ f @ km1
    u, s, vt = np.linalg.svd(e_raw)
    s_avg = 0.5 * (s[0] + s[1])
    e = (u * np.array([s_avg, s_avg, 0.0])) @ vt
    return e


def eight_point_essential(pts1: Any, pts2: Any, k_mat: Any) -> ArrayF64:
    """estimate essential matrix directly from pixel correspondences and intrinsics."""
    f = eight_point_fundamental(pts1, pts2)
    return essential_from_fundamental(f, k_mat)


def triangulate_dlt(p1: Any, p2: Any, pts1: Any, pts2: Any) -> ArrayF64:
    """linear dlt triangulation returning (n, 3) world points."""
    proj1 = as_matrix(p1, rows=3, cols=4, name="P1")
    proj2 = as_matrix(p2, rows=3, cols=4, name="P2")
    uv1 = as_matrix(pts1, cols=2, name="pts1")
    uv2 = as_matrix(pts2, rows=uv1.shape[0], cols=2, name="pts2")

    out = np.empty((uv1.shape[0], 3), dtype=np.float64)
    for i in range(uv1.shape[0]):
        u1, v1 = uv1[i]
        u2, v2 = uv2[i]
        a = np.vstack(
            [
                u1 * proj1[2] - proj1[0],
                v1 * proj1[2] - proj1[1],
                u2 * proj2[2] - proj2[0],
                v2 * proj2[2] - proj2[1],
            ]
        )
        _, _, vt = np.linalg.svd(a)
        x_h = vt[-1]
        out[i] = x_h[:3] / x_h[3]
    return out


def recover_pose(e_mat: Any, pts1: Any, pts2: Any, k_mat: Any) -> SE3:
    """decompose essential matrix into relative pose t_cam2_cam1 via cheirality check."""
    e = as_matrix(e_mat, rows=3, cols=3, name="E")
    k = as_matrix(k_mat, rows=3, cols=3, name="K")
    uv1 = as_matrix(pts1, cols=2, name="pts1")
    uv2 = as_matrix(pts2, rows=uv1.shape[0], cols=2, name="pts2")

    u, _, vt = np.linalg.svd(e)
    if np.linalg.det(u) < 0.0:
        u[:, -1] *= -1.0
    if np.linalg.det(vt) < 0.0:
        vt[-1, :] *= -1.0

    w = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r1 = u @ w @ vt
    r2 = u @ w.T @ vt
    t_dir = u[:, 2]

    p1 = k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best_count = -1
    best_pose = SE3.identity()

    for r_cand in (r1, r2):
        for t_cand in (t_dir, -t_dir):
            p2 = k @ np.hstack([r_cand, t_cand.reshape(3, 1)])
            pts3d = triangulate_dlt(p1, p2, uv1, uv2)
            z1 = pts3d[:, 2]
            z2 = (r_cand @ pts3d.T + t_cand.reshape(3, 1))[2, :]
            count = int(np.sum((z1 > 0.0) & (z2 > 0.0)))
            if count > best_count:
                best_count = count
                best_pose = SE3.from_rt(SO3.from_matrix(r_cand), t_cand)

    return best_pose


def solve_pnp_se3(
    pts_world: Any,
    uv: Any,
    cam: PinholeCamera,
    *,
    init_pose: SE3 | None = None,
    max_iter: int = 50,
) -> SE3:
    """refine camera pose t_cam_world on se(3) by minimizing pixel reprojection error."""
    pw = as_matrix(pts_world, cols=3, name="pts_world")
    meas = as_matrix(uv, rows=pw.shape[0], cols=2, name="uv")
    x0 = init_pose if init_pose is not None else SE3.identity()

    def residual(t_cw: SE3) -> ArrayF64:
        proj = cam.project_world(pw, t_cw)
        return (proj - meas).ravel()

    res = levenberg_marquardt_manifold(
        residual,
        x0,
        retract_fn=lambda t, d: t.boxplus(d),
        tangent_dim=6,
        max_iter=max_iter,
        tol=1e-9,
    )
    return res.x
