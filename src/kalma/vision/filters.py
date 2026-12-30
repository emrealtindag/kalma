"""2d image filtering, sobel gradients, harris corners, and canny edges."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from kalma.core.types import ArrayF64, as_matrix


def convolve2d(img: Any, kernel: Any, *, padding: str = "edge") -> ArrayF64:
    """2d discrete convolution returning same shape as input image."""
    src = as_matrix(img, name="img")
    ker = as_matrix(kernel, name="kernel")
    kh, kw = ker.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    ph, pw = kh // 2, kw // 2
    mode = "edge" if padding == "edge" else "constant"
    padded = np.pad(src, ((ph, ph), (pw, pw)), mode=mode)
    windows = sliding_window_view(padded, (kh, kw))
    flipped = ker[::-1, ::-1]
    return np.einsum("ijkl,kl->ij", windows, flipped).astype(np.float64)


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> ArrayF64:
    if size < 1 or size % 2 == 0:
        raise ValueError("gaussian kernel size must be odd and >= 1")
    half = size // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    g1d = np.exp(-0.5 * (coords / sigma) ** 2)
    g2d = np.outer(g1d, g1d)
    return g2d / np.sum(g2d)


def gaussian_blur(img: Any, *, size: int = 5, sigma: float = 1.0) -> ArrayF64:
    return convolve2d(img, gaussian_kernel(size, sigma), padding="edge")


def sobel_gradients(img: Any) -> tuple[ArrayF64, ArrayF64, ArrayF64, ArrayF64]:
    """return (gx, gy, magnitude, angle_rad) using 3x3 sobel kernels."""
    kx = np.array([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], dtype=np.float64)
    ky = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], dtype=np.float64)
    gx = convolve2d(img, kx, padding="edge")
    gy = convolve2d(img, ky, padding="edge")
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)
    return gx, gy, mag, angle


def harris_corners(
    img: Any,
    *,
    k: float = 0.04,
    window_size: int = 5,
    threshold_ratio: float = 0.01,
    nms_radius: int = 3,
) -> np.ndarray:
    """detect harris corners returning (m, 2) array of (row, col) coordinates."""
    gx, gy, _, _ = sobel_gradients(img)
    win = gaussian_kernel(window_size, sigma=max(window_size / 3.0, 1.0))
    s_xx = convolve2d(gx * gx, win, padding="edge")
    s_yy = convolve2d(gy * gy, win, padding="edge")
    s_xy = convolve2d(gx * gy, win, padding="edge")

    det = s_xx * s_yy - s_xy * s_xy
    trace = s_xx + s_yy
    response = det - k * trace * trace

    max_resp = float(np.max(response))
    if max_resp <= 0.0:
        return np.zeros((0, 2), dtype=np.int64)
    thresh = threshold_ratio * max_resp
    h, w = response.shape
    corners: list[tuple[int, int]] = []
    for r in range(nms_radius, h - nms_radius):
        for c in range(nms_radius, w - nms_radius):
            val = response[r, c]
            if val <= thresh:
                continue
            patch = response[r - nms_radius : r + nms_radius + 1, c - nms_radius : c + nms_radius + 1]
            if val >= float(np.max(patch)):
                corners.append((r, c))
    return np.array(corners, dtype=np.int64) if corners else np.zeros((0, 2), dtype=np.int64)


def canny_edges(
    img: Any,
    low_thresh: float,
    high_thresh: float,
    *,
    sigma: float = 1.0,
) -> np.ndarray:
    """canny edge detector returning boolean edge map."""
    ksize = max(3, int(2 * np.ceil(3.0 * sigma) + 1))
    smooth = gaussian_blur(img, size=ksize, sigma=sigma)
    _, _, mag, angle = sobel_gradients(smooth)
    h, w = mag.shape

    # non-maximum suppression quantized to 4 directions
    nms = np.zeros_like(mag)
    deg = np.rad2deg(angle) % 180.0
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            a = deg[r, c]
            m = mag[r, c]
            if (0.0 <= a < 22.5) or (157.5 <= a <= 180.0):
                n1, n2 = mag[r, c - 1], mag[r, c + 1]
            elif 22.5 <= a < 67.5:
                n1, n2 = mag[r - 1, c + 1], mag[r + 1, c - 1]
            elif 67.5 <= a < 112.5:
                n1, n2 = mag[r - 1, c], mag[r + 1, c]
            else:
                n1, n2 = mag[r - 1, c - 1], mag[r + 1, c + 1]
            if m >= n1 and m >= n2:
                nms[r, c] = m

    strong = nms >= high_thresh
    weak = (nms >= low_thresh) & (~strong)
    edges = strong.copy()
    queue: deque[tuple[int, int]] = deque(zip(*np.nonzero(strong)))
    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and weak[nr, nc] and not edges[nr, nc]:
                    edges[nr, nc] = True
                    queue.append((nr, nc))
    return edges
