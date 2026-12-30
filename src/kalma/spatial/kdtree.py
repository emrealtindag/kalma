"""balanced median-split kd-tree for nearest-neighbor and radius queries."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix, as_vector


@dataclass
class _KDNode:
    index: int
    axis: int
    point: ArrayF64
    left: _KDNode | None
    right: _KDNode | None


class KDTree:
    """static kd-tree over (n, d) float64 points."""

    def __init__(self, points: Any) -> None:
        pts = as_matrix(points, name="points")
        if pts.shape[0] == 0:
            raise ValueError("points must contain at least one point")
        self.points = pts.copy()
        self.n, self.dim = self.points.shape
        indices = np.arange(self.n, dtype=np.int64)
        self._root = self._build(indices, depth=0)

    def _build(self, indices: np.ndarray, depth: int) -> _KDNode | None:
        if indices.size == 0:
            return None
        axis = depth % self.dim
        order = np.argsort(self.points[indices, axis], kind="mergesort")
        sorted_idx = indices[order]
        mid = sorted_idx.size // 2
        idx = int(sorted_idx[mid])
        return _KDNode(
            index=idx,
            axis=axis,
            point=self.points[idx],
            left=self._build(sorted_idx[:mid], depth + 1),
            right=self._build(sorted_idx[mid + 1 :], depth + 1),
        )

    def query(self, point: Any, k: int = 1) -> tuple[ArrayF64, np.ndarray]:
        """return sorted (distances, indices) for the k nearest neighbors."""
        if k < 1 or k > self.n:
            raise ValueError(f"k must be in [1, {self.n}], got {k}")
        q = as_vector(point, dim=self.dim, name="point")
        # max-heap storing (-dist_sq, index)
        heap: list[tuple[float, int]] = []

        def visit(node: _KDNode | None) -> None:
            if node is None:
                return
            diff = q - node.point
            d2 = float(np.dot(diff, diff))
            if len(heap) < k:
                heapq.heappush(heap, (-d2, node.index))
            elif d2 < -heap[0][0]:
                heapq.heapreplace(heap, (-d2, node.index))

            delta = float(q[node.axis] - node.point[node.axis])
            near, far = (node.left, node.right) if delta <= 0.0 else (node.right, node.left)
            visit(near)
            if len(heap) < k or (delta * delta) <= -heap[0][0]:
                visit(far)

        visit(self._root)
        results = sorted((-neg_d2, idx) for neg_d2, idx in heap)
        dists = np.array([math.sqrt(d2) for d2, _ in results], dtype=np.float64)
        idxs = np.array([idx for _, idx in results], dtype=np.int64)
        return dists, idxs

    def query_radius(self, point: Any, radius: float) -> tuple[ArrayF64, np.ndarray]:
        """return sorted (distances, indices) for all points within euclidean radius."""
        if radius < 0.0 or not np.isfinite(radius):
            raise ValueError(f"radius must be finite and non-negative, got {radius}")
        q = as_vector(point, dim=self.dim, name="point")
        r2 = float(radius * radius)
        hits: list[tuple[float, int]] = []

        def visit(node: _KDNode | None) -> None:
            if node is None:
                return
            diff = q - node.point
            d2 = float(np.dot(diff, diff))
            if d2 <= r2:
                hits.append((d2, node.index))
            delta = float(q[node.axis] - node.point[node.axis])
            near, far = (node.left, node.right) if delta <= 0.0 else (node.right, node.left)
            visit(near)
            if delta * delta <= r2:
                visit(far)

        visit(self._root)
        hits.sort()
        if not hits:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
        dists = np.array([math.sqrt(d2) for d2, _ in hits], dtype=np.float64)
        idxs = np.array([idx for _, idx in hits], dtype=np.int64)
        return dists, idxs
