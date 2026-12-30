"""sparse 3d voxel grid and log-odds 2d occupancy grid."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_matrix, as_vector


class VoxelGrid:
    """hash-backed 3d voxel grid for occupancy queries and centroid downsampling."""

    def __init__(self, voxel_size: float) -> None:
        if voxel_size <= 0.0 or not np.isfinite(voxel_size):
            raise NumericalError(f"voxel_size must be positive and finite, got {voxel_size}")
        self.voxel_size = float(voxel_size)
        self._sums: dict[tuple[int, int, int], ArrayF64] = {}
        self._counts: dict[tuple[int, int, int], int] = {}

    def _key(self, pt: ArrayF64) -> tuple[int, int, int]:
        inv = 1.0 / self.voxel_size
        return (
            int(np.floor(pt[0] * inv)),
            int(np.floor(pt[1] * inv)),
            int(np.floor(pt[2] * inv)),
        )

    def insert_points(self, points: Any) -> None:
        pts = as_matrix(points, cols=3, name="points")
        for p in pts:
            k = self._key(p)
            if k in self._sums:
                self._sums[k] = self._sums[k] + p
                self._counts[k] += 1
            else:
                self._sums[k] = p.copy()
                self._counts[k] = 1

    def is_occupied(self, point: Any) -> bool:
        return self._key(as_vector(point, dim=3, name="point")) in self._counts

    def occupied_voxels(self) -> ArrayF64:
        if not self._sums:
            return np.zeros((0, 3), dtype=np.float64)
        return np.array([s / self._counts[k] for k, s in self._sums.items()], dtype=np.float64)

    def downsample(self, points: Any) -> ArrayF64:
        """return voxel centroid downsampled point cloud without mutating grid."""
        tmp = VoxelGrid(self.voxel_size)
        tmp.insert_points(points)
        return tmp.occupied_voxels()


def _bresenham(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    cells: list[tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return cells


class OccupancyGrid2D:
    """log-odds 2d occupancy grid with bresenham ray casting."""

    def __init__(
        self,
        resolution: float,
        origin: Any,
        shape: tuple[int, int],
        *,
        l_occ: float = 0.85,
        l_free: float = -0.4,
        l_min: float = -4.0,
        l_max: float = 4.0,
    ) -> None:
        if resolution <= 0.0:
            raise NumericalError("resolution must be positive")
        self.resolution = float(resolution)
        self.origin = as_vector(origin, dim=2, name="origin").copy()
        self.shape = (int(shape[0]), int(shape[1]))
        self.l_occ = float(l_occ)
        self.l_free = float(l_free)
        self.l_min = float(l_min)
        self.l_max = float(l_max)
        self.log_odds = np.zeros(self.shape, dtype=np.float64)

    def world_to_cell(self, xy: Any) -> tuple[int, int]:
        pt = as_vector(xy, dim=2, name="xy")
        c = int(np.floor((pt[0] - self.origin[0]) / self.resolution))
        r = int(np.floor((pt[1] - self.origin[1]) / self.resolution))
        return r, c

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.shape[0] and 0 <= c < self.shape[1]

    def update_ray(self, start_xy: Any, end_xy: Any, *, hit: bool = True) -> None:
        r0, c0 = self.world_to_cell(start_xy)
        r1, c1 = self.world_to_cell(end_xy)
        cells = _bresenham(r0, c0, r1, c1)
        for r, c in cells[:-1]:
            if self._in_bounds(r, c):
                self.log_odds[r, c] = float(np.clip(self.log_odds[r, c] + self.l_free, self.l_min, self.l_max))
        er, ec = cells[-1]
        if self._in_bounds(er, ec):
            delta = self.l_occ if hit else self.l_free
            self.log_odds[er, ec] = float(np.clip(self.log_odds[er, ec] + delta, self.l_min, self.l_max))

    def probability_grid(self) -> ArrayF64:
        return 1.0 - 1.0 / (1.0 + np.exp(self.log_odds))
