"""point cloud normal estimation and point-to-point / point-to-plane icp."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix
from kalma.lie.se3 import SE3
from kalma.lie.so3 import SO3
from kalma.spatial.kdtree import KDTree


def estimate_normals(points: Any, *, k: int = 10) -> ArrayF64:
    """estimate unit surface normals via pca over k nearest neighbors."""
    pts = as_matrix(points, cols=3, name="points")
    k_eff = min(max(3, k), pts.shape[0])
    tree = KDTree(pts)
    normals = np.empty_like(pts)
    for i, p in enumerate(pts):
        _, idxs = tree.query(p, k=k_eff)
        neigh = pts[idxs]
        centered = neigh - np.mean(neigh, axis=0)
        cov = centered.T @ centered
        _, eigvecs = np.linalg.eigh(cov)
        n = eigvecs[:, 0]
        norm = float(np.linalg.norm(n))
        normals[i] = n / norm if norm > 0.0 else np.array([0.0, 0.0, 1.0])
    return normals


def _kabsch_se3(src: ArrayF64, dst: ArrayF64) -> SE3:
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    h = (src - mu_s).T @ (dst - mu_d)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = mu_d - r @ mu_s
    return SE3.from_rt(SO3.from_matrix(r), t)


def icp_point_to_point(
    source: Any,
    target: Any,
    *,
    init_pose: SE3 | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> tuple[SE3, float]:
    """align source cloud to target cloud via point-to-point icp (kabsch svd)."""
    src = as_matrix(source, cols=3, name="source")
    dst = as_matrix(target, cols=3, name="target")
    tree = KDTree(dst)
    t_curr = init_pose if init_pose is not None else SE3.identity()
    prev_rmse = float("inf")

    for _ in range(max_iter):
        transformed = (t_curr @ src.T).T
        idxs = np.empty(src.shape[0], dtype=np.int64)
        dists = np.empty(src.shape[0], dtype=np.float64)
        for i, p in enumerate(transformed):
            d, idx = tree.query(p, k=1)
            dists[i] = d[0]
            idxs[i] = idx[0]
        rmse = float(np.sqrt(np.mean(dists * dists)))
        t_delta = _kabsch_se3(transformed, dst[idxs])
        t_curr = t_delta @ t_curr
        if abs(prev_rmse - rmse) < tol:
            return t_curr, rmse
        prev_rmse = rmse

    return t_curr, prev_rmse


def icp_point_to_plane(
    source: Any,
    target: Any,
    *,
    target_normals: Any | None = None,
    init_pose: SE3 | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> tuple[SE3, float]:
    """align source cloud to target cloud via linearized se(3) point-to-plane icp."""
    src = as_matrix(source, cols=3, name="source")
    dst = as_matrix(target, cols=3, name="target")
    normals = (
        estimate_normals(dst)
        if target_normals is None
        else as_matrix(target_normals, rows=dst.shape[0], cols=3, name="target_normals")
    )
    tree = KDTree(dst)
    t_curr = init_pose if init_pose is not None else SE3.identity()
    prev_rmse = float("inf")

    for _ in range(max_iter):
        transformed = (t_curr @ src.T).T
        idxs = np.empty(src.shape[0], dtype=np.int64)
        dists = np.empty(src.shape[0], dtype=np.float64)
        for i, p in enumerate(transformed):
            d, idx = tree.query(p, k=1)
            dists[i] = d[0]
            idxs[i] = idx[0]
        q_corr = dst[idxs]
        n_corr = normals[idxs]

        # linearized point-to-plane system: [n_i^T, (p_i x n_i)^T] [t; w] = (q_i - p_i) . n_i
        a = np.hstack([n_corr, np.cross(transformed, n_corr)])
        b = np.sum((q_corr - transformed) * n_corr, axis=1)
        xi, *_ = np.linalg.lstsq(a, b, rcond=None)
        t_curr = SE3.exp(xi) @ t_curr

        rmse = float(np.sqrt(np.mean(dists * dists)))
        if abs(prev_rmse - rmse) < tol or float(np.linalg.norm(xi)) < tol:
            return t_curr, rmse
        prev_rmse = rmse

    return t_curr, prev_rmse
