"""planar homography (dlt) and zhang camera intrinsic/extrinsic calibration."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.numerics import project_to_so, symmetrize
from kalma.core.types import ArrayF64, as_matrix
from kalma.lie.se3 import SE3
from kalma.lie.so3 import SO3
from kalma.vision3d.camera import PinholeCamera


def _hartley_norm(pts: ArrayF64) -> tuple[ArrayF64, ArrayF64]:
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    avg_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = float(np.sqrt(2.0)) / max(avg_dist, 1e-12)
    t_mat = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return shifted * scale, t_mat


def estimate_homography_dlt(pts_src: Any, pts_dst: Any) -> ArrayF64:
    """estimate 3x3 planar homography mapping src -> dst via normalized dlt."""
    src = as_matrix(pts_src, cols=2, name="pts_src")
    dst = as_matrix(pts_dst, rows=src.shape[0], cols=2, name="pts_dst")
    if src.shape[0] < 4:
        raise ValueError("homography estimation requires at least 4 point pairs")

    ns, ts = _hartley_norm(src)
    nd, td = _hartley_norm(dst)

    rows: list[ArrayF64] = []
    for (x, y), (u, v) in zip(ns, nd):
        rows.append(np.array([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u], dtype=np.float64))
        rows.append(np.array([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v], dtype=np.float64))
    _, _, vt = np.linalg.svd(np.vstack(rows))
    h_norm = vt[-1].reshape(3, 3)
    h = np.linalg.solve(td, h_norm @ ts)
    if abs(h[2, 2]) > 1e-12:
        h = h / h[2, 2]
    return h


def _vij(h: ArrayF64, i: int, j: int) -> ArrayF64:
    return np.array(
        [
            h[0, i] * h[0, j],
            h[0, i] * h[1, j] + h[1, i] * h[0, j],
            h[1, i] * h[1, j],
            h[2, i] * h[0, j] + h[0, i] * h[2, j],
            h[2, i] * h[1, j] + h[1, i] * h[2, j],
            h[2, i] * h[2, j],
        ],
        dtype=np.float64,
    )


def calibrate_camera_zhang(
    object_xy: Any,
    image_uv_views: list[Any],
    *,
    zero_skew: bool = True,
) -> tuple[PinholeCamera, list[SE3]]:
    """calibrate pinhole intrinsics and per-view se(3) poses using zhang's method."""
    if len(image_uv_views) < 3:
        raise ValueError("zhang calibration requires at least 3 planar views")
    obj = as_matrix(object_xy, cols=2, name="object_xy")

    # normalize all image points jointly for well-conditioned iac solve
    all_uv = np.vstack([as_matrix(uv, rows=obj.shape[0], cols=2, name="uv") for uv in image_uv_views])
    _, t_img = _hartley_norm(all_uv)
    t_img_inv = np.linalg.inv(t_img)

    homographies_norm: list[ArrayF64] = []
    v_rows: list[ArrayF64] = []
    for uv in image_uv_views:
        uv_arr = as_matrix(uv, rows=obj.shape[0], cols=2, name="uv")
        uv_h = np.hstack([uv_arr, np.ones((uv_arr.shape[0], 1), dtype=np.float64)])
        uv_norm = (t_img @ uv_h.T).T[:, :2]
        h_n = estimate_homography_dlt(obj, uv_norm)
        homographies_norm.append(h_n)
        v_rows.append(_vij(h_n, 0, 1))
        v_rows.append(_vij(h_n, 0, 0) - _vij(h_n, 1, 1))
    if zero_skew:
        v_rows.append(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64))

    _, _, vt = np.linalg.svd(np.vstack(v_rows))
    b = vt[-1]
    b_mat = symmetrize(
        np.array(
            [
                [b[0], b[1], b[3]],
                [b[1], b[2], b[4]],
                [b[3], b[4], b[5]],
            ],
            dtype=np.float64,
        )
    )
    if b_mat[0, 0] < 0.0:
        b_mat = -b_mat
    try:
        chol = np.linalg.cholesky(b_mat)
    except np.linalg.LinAlgError as exc:
        raise NumericalError("estimated image of absolute conic is not positive definite") from exc

    k_norm = np.linalg.inv(chol.T)
    k_norm /= k_norm[2, 2]
    k_mat = t_img_inv @ k_norm
    k_mat /= k_mat[2, 2]
    k_inv = np.linalg.inv(k_mat)

    cam = PinholeCamera(fx=k_mat[0, 0], fy=k_mat[1, 1], cx=k_mat[0, 2], cy=k_mat[1, 2])
    poses: list[SE3] = []
    for h_n in homographies_norm:
        h = t_img_inv @ h_n
        r1_raw = k_inv @ h[:, 0]
        r2_raw = k_inv @ h[:, 1]
        t_raw = k_inv @ h[:, 2]
        lam = 1.0 / max(0.5 * (float(np.linalg.norm(r1_raw)) + float(np.linalg.norm(r2_raw))), 1e-12)
        if t_raw[2] < 0.0:
            lam = -lam
        r1 = lam * r1_raw
        r2 = lam * r2_raw
        r3 = np.cross(r1, r2)
        rot = SO3.from_matrix(project_to_so(np.column_stack([r1, r2, r3])))
        poses.append(SE3.from_rt(rot, lam * t_raw))

    return cam, poses
