"""fast corner detector, brief binary descriptor, and hamming ratio matcher."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix
from kalma.vision.filters import gaussian_blur

# 16-pixel bresenham circle of radius 3 as (dr, dc)
_FAST_CIRCLE: tuple[tuple[int, int], ...] = (
    (-3, 0), (-3, 1), (-2, 2), (-1, 3),
    (0, 3), (1, 3), (2, 2), (3, 1),
    (3, 0), (3, -1), (2, -2), (1, -3),
    (0, -3), (-1, -3), (-2, -2), (-3, -1),
)


def _max_contiguous_run(mask: np.ndarray) -> int:
    doubled = np.concatenate([mask, mask])
    best = 0
    curr = 0
    for val in doubled:
        if val:
            curr += 1
            if curr > best:
                best = curr
        else:
            curr = 0
    return min(best, mask.size)


def fast_corners(
    img: Any,
    *,
    threshold: float = 20.0,
    n_contiguous: int = 9,
    border: int = 3,
    nms_radius: int = 3,
) -> np.ndarray:
    """detect fast keypoints returning (m, 2) array of (row, col) coordinates."""
    src = as_matrix(img, name="img")
    h, w = src.shape
    pad = max(3, int(border))
    score = np.zeros((h, w), dtype=np.float64)

    for r in range(pad, h - pad):
        for c in range(pad, w - pad):
            center = src[r, c]
            vals = np.array([src[r + dr, c + dc] for dr, dc in _FAST_CIRCLE], dtype=np.float64)
            brighter = vals > center + threshold
            darker = vals < center - threshold
            if _max_contiguous_run(brighter) >= n_contiguous or _max_contiguous_run(darker) >= n_contiguous:
                score[r, c] = float(np.sum(np.abs(vals - center)))

    corners: list[tuple[int, int]] = []
    for r in range(pad, h - pad):
        for c in range(pad, w - pad):
            val = score[r, c]
            if val <= 0.0:
                continue
            r0, r1 = max(0, r - nms_radius), min(h, r + nms_radius + 1)
            c0, c1 = max(0, c - nms_radius), min(w, c + nms_radius + 1)
            if val >= float(np.max(score[r0:r1, c0:c1])):
                corners.append((r, c))
    return np.array(corners, dtype=np.int64) if corners else np.zeros((0, 2), dtype=np.int64)


def brief_descriptors(
    img: Any,
    keypoints_rc: Any,
    *,
    patch_size: int = 31,
    n_bits: int = 256,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """compute packed binary brief descriptors returning (descriptors_uint8, valid_kps)."""
    if patch_size % 2 == 0 or patch_size < 5:
        raise ValueError("patch_size must be odd and >= 5")
    if n_bits % 8 != 0 or n_bits < 8:
        raise ValueError("n_bits must be a positive multiple of 8")

    smooth = gaussian_blur(img, size=5, sigma=1.2)
    kps = as_matrix(keypoints_rc, cols=2, name="keypoints_rc")
    h, w = smooth.shape
    half = patch_size // 2

    rng = np.random.default_rng(seed)
    sigma = patch_size / 5.0
    p1 = np.clip(np.rint(rng.normal(0.0, sigma, size=(n_bits, 2))), -half, half).astype(np.int64)
    p2 = np.clip(np.rint(rng.normal(0.0, sigma, size=(n_bits, 2))), -half, half).astype(np.int64)

    descs: list[np.ndarray] = []
    valid_kps: list[tuple[int, int]] = []
    for kp in kps:
        r, c = int(round(kp[0])), int(round(kp[1]))
        if r - half < 0 or r + half >= h or c - half < 0 or c + half >= w:
            continue
        v1 = smooth[r + p1[:, 0], c + p1[:, 1]]
        v2 = smooth[r + p2[:, 0], c + p2[:, 1]]
        bits = (v1 < v2).astype(np.uint8)
        descs.append(np.packbits(bits))
        valid_kps.append((r, c))

    n_bytes = n_bits // 8
    if not descs:
        return np.zeros((0, n_bytes), dtype=np.uint8), np.zeros((0, 2), dtype=np.int64)
    return np.vstack(descs), np.array(valid_kps, dtype=np.int64)


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def match_hamming(
    desc1: Any,
    desc2: Any,
    *,
    max_ratio: float = 0.8,
) -> np.ndarray:
    """match packed uint8 binary descriptors using hamming distance and lowe ratio test."""
    d1 = np.asarray(desc1, dtype=np.uint8)
    d2 = np.asarray(desc2, dtype=np.uint8)
    if d1.ndim != 2 or d2.ndim != 2 or d1.shape[1] != d2.shape[1]:
        raise ValueError("descriptors must be 2d uint8 arrays with equal byte width")
    if d1.shape[0] == 0 or d2.shape[0] < 2:
        return np.zeros((0, 2), dtype=np.int64)

    matches: list[tuple[int, int]] = []
    for i in range(d1.shape[0]):
        xor = np.bitwise_xor(d2, d1[i])
        dists = np.sum(_POPCOUNT_LUT[xor], axis=1)
        order = np.argsort(dists)
        best, second = int(dists[order[0]]), int(dists[order[1]])
        if second == 0:
            continue
        if best <= max_ratio * second:
            matches.append((i, int(order[0])))
    return np.array(matches, dtype=np.int64) if matches else np.zeros((0, 2), dtype=np.int64)
