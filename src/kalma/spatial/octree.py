"""axis-aligned 3d octree for box and sphere spatial queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_vector


@dataclass(frozen=True)
class AABB:
    """cubic axis-aligned bounding box centered at center with half-extent half_size."""

    center: ArrayF64
    half_size: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", as_vector(self.center, dim=3, name="center").copy())
        if self.half_size <= 0.0 or not np.isfinite(self.half_size):
            raise NumericalError(f"half_size must be positive and finite, got {self.half_size}")

    def contains(self, pt: ArrayF64) -> bool:
        return bool(np.all(np.abs(pt - self.center) <= self.half_size))

    def intersects_box(self, other: AABB) -> bool:
        return bool(np.all(np.abs(self.center - other.center) <= (self.half_size + other.half_size)))

    def intersects_sphere(self, center: ArrayF64, radius: float) -> bool:
        diff = np.maximum(np.abs(center - self.center) - self.half_size, 0.0)
        return float(np.dot(diff, diff)) <= radius * radius


class _OctreeNode:
    __slots__ = ("bounds", "capacity", "depth", "max_depth", "points", "children")

    def __init__(self, bounds: AABB, capacity: int, depth: int, max_depth: int) -> None:
        self.bounds = bounds
        self.capacity = capacity
        self.depth = depth
        self.max_depth = max_depth
        self.points: list[ArrayF64] = []
        self.children: list[_OctreeNode] | None = None

    def subdivide(self) -> None:
        quarter = 0.5 * self.bounds.half_size
        cx, cy, cz = self.bounds.center
        children: list[_OctreeNode] = []
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    c = np.array([cx + sx * quarter, cy + sy * quarter, cz + sz * quarter], dtype=np.float64)
                    children.append(_OctreeNode(AABB(c, quarter), self.capacity, self.depth + 1, self.max_depth))
        self.children = children
        for pt in self.points:
            for child in self.children:
                if child.bounds.contains(pt):
                    child.insert(pt)
                    break
        self.points.clear()

    def insert(self, pt: ArrayF64) -> bool:
        if not self.bounds.contains(pt):
            return False
        if self.children is None:
            if len(self.points) < self.capacity or self.depth >= self.max_depth:
                self.points.append(pt)
                return True
            self.subdivide()
        assert self.children is not None
        for child in self.children:
            if child.insert(pt):
                return True
        return False

    def query_box(self, box: AABB, out: list[ArrayF64]) -> None:
        if not self.bounds.intersects_box(box):
            return
        if self.children is None:
            for pt in self.points:
                if box.contains(pt):
                    out.append(pt)
            return
        for child in self.children:
            child.query_box(box, out)

    def query_sphere(self, center: ArrayF64, radius: float, r2: float, out: list[ArrayF64]) -> None:
        if not self.bounds.intersects_sphere(center, radius):
            return
        if self.children is None:
            for pt in self.points:
                d = pt - center
                if float(np.dot(d, d)) <= r2:
                    out.append(pt)
            return
        for child in self.children:
            child.query_sphere(center, radius, r2, out)


class Octree:
    """3d octree supporting insertion, box range queries, and sphere range queries."""

    def __init__(
        self,
        center: Any,
        half_size: float,
        *,
        capacity: int = 8,
        max_depth: int = 8,
    ) -> None:
        if capacity < 1 or max_depth < 0:
            raise ValueError("capacity must be >= 1 and max_depth must be >= 0")
        self.bounds = AABB(as_vector(center, dim=3, name="center"), float(half_size))
        self._root = _OctreeNode(self.bounds, int(capacity), 0, int(max_depth))
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def insert(self, point: Any) -> bool:
        pt = as_vector(point, dim=3, name="point").copy()
        ok = self._root.insert(pt)
        if ok:
            self._count += 1
        return ok

    def query_box(self, center: Any, half_size: float) -> ArrayF64:
        box = AABB(as_vector(center, dim=3, name="center"), float(half_size))
        out: list[ArrayF64] = []
        self._root.query_box(box, out)
        return np.array(out, dtype=np.float64) if out else np.zeros((0, 3), dtype=np.float64)

    def query_sphere(self, center: Any, radius: float) -> ArrayF64:
        r = float(radius)
        if r < 0.0 or not np.isfinite(r):
            raise NumericalError(f"radius must be finite and non-negative, got {r}")
        c = as_vector(center, dim=3, name="center")
        out: list[ArrayF64] = []
        self._root.query_sphere(c, r, r * r, out)
        return np.array(out, dtype=np.float64) if out else np.zeros((0, 3), dtype=np.float64)
