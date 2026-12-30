"""sparse lucas-kanade optical flow and generic ransac."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix
from kalma.vision.filters import sobel_gradients


def lucas_kanade(
    img1: Any,
    img2: Any,
    points_rc: Any,
    *,
    window_size: int = 7,
    min_eig: float = 1e-4,
) -> tuple[ArrayF64, np.ndarray]:
    """compute sparse (dr, dc) optical flow at (row, col) keypoints."""
    i1 = as_matrix(img1, name="img1")
    i2 = as_matrix(img2, rows=i1.shape[0], cols=i1.shape[1], name="img2")
    pts = as_matrix(points_rc, cols=2, name="points_rc")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be odd and >= 3")

    gx, gy, _, _ = sobel_gradients(i1)
    # sobel returns unnormalized kernel sum (factor 8 for central gradient)
    ix = gx / 8.0
    iy = gy / 8.0
    it = i2 - i1

    half = window_size // 2
    h, w = i1.shape
    flows = np.zeros((pts.shape[0], 2), dtype=np.float64)
    valid = np.zeros(pts.shape[0], dtype=bool)

    for idx, pt in enumerate(pts):
        r, c = int(round(pt[0])), int(round(pt[1]))
        if r - half < 0 or r + half >= h or c - half < 0 or c + half >= w:
            continue
        sl = (slice(r - half, r + half + 1), slice(c - half, c + half + 1))
        wx = ix[sl].ravel()
        wy = iy[sl].ravel()
        wt = it[sl].ravel()
        a = np.column_stack([wx, wy])
        ata = a.T @ a
        if float(np.min(np.linalg.eigvalsh(ata))) < min_eig:
            continue
        uv = np.linalg.solve(ata, -(a.T @ wt))  # [dc, dr]
        flows[idx] = np.array([uv[1], uv[0]], dtype=np.float64)
        valid[idx] = True

    return flows, valid


def ransac(
    data: Any,
    fit_fn: Callable[[np.ndarray], Any],
    error_fn: Callable[[Any, np.ndarray], ArrayF64],
    min_samples: int,
    threshold: float,
    *,
    max_iter: int = 200,
    rng: np.random.Generator | None = None,
) -> tuple[Any, np.ndarray]:
    """generic ransac robust model estimator returning (best_model, inlier_mask)."""
    arr = np.asarray(data)
    n = arr.shape[0]
    if n < min_samples:
        raise ValueError(f"need at least {min_samples} samples, got {n}")
    gen = rng if rng is not None else np.random.default_rng()

    best_model: Any = None
    best_mask = np.zeros(n, dtype=bool)
    best_count = -1

    for _ in range(max_iter):
        sample_idx = gen.choice(n, size=min_samples, replace=False)
        model = fit_fn(arr[sample_idx])
        if model is None:
            continue
        errs = np.asarray(error_fn(model, arr), dtype=np.float64)
        mask = errs < threshold
        count = int(np.sum(mask))
        if count > best_count:
            best_count = count
            best_mask = mask
            best_model = model

    if best_model is not None and best_count >= min_samples:
        refined = fit_fn(arr[best_mask])
        if refined is not None:
            best_model = refined
            errs = np.asarray(error_fn(best_model, arr), dtype=np.float64)
            best_mask = errs < threshold
    return best_model, best_mask
