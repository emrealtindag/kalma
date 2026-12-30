"""pinhole camera model with brown-conrady radial and tangential distortion."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix
from kalma.lie.se3 import SE3


class PinholeCamera:
    """opencv-style pinhole camera (rdf optical frame: x right, y down, z forward)."""

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        *,
        k1: float = 0.0,
        k2: float = 0.0,
        p1: float = 0.0,
        p2: float = 0.0,
    ) -> None:
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.p1 = float(p1)
        self.p2 = float(p2)

    @property
    def K(self) -> ArrayF64:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _distort(self, x: ArrayF64, y: ArrayF64) -> tuple[ArrayF64, ArrayF64]:
        r2 = x * x + y * y
        r4 = r2 * r2
        radial = 1.0 + self.k1 * r2 + self.k2 * r4
        xd = x * radial + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
        yd = y * radial + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
        return xd, yd

    def project(self, pts_cam: Any) -> ArrayF64:
        """project (n, 3) camera-frame points to (n, 2) distorted pixels."""
        pts = as_matrix(pts_cam, cols=3, name="pts_cam")
        z = pts[:, 2]
        x = pts[:, 0] / z
        y = pts[:, 1] / z
        xd, yd = self._distort(x, y)
        u = self.fx * xd + self.cx
        v = self.fy * yd + self.cy
        return np.column_stack([u, v])

    def unproject(self, uv: Any, *, depth: float = 1.0, max_iter: int = 12) -> ArrayF64:
        """undistort (n, 2) pixels and lift to (n, 3) camera-frame points at z=depth."""
        pix = as_matrix(uv, cols=2, name="uv")
        xd = (pix[:, 0] - self.cx) / self.fx
        yd = (pix[:, 1] - self.cy) / self.fy

        x, y = xd.copy(), yd.copy()
        for _ in range(max_iter):
            fx_e, fy_e = self._distort(x, y)
            x = x - (fx_e - xd)
            y = y - (fy_e - yd)

        d = float(depth)
        return np.column_stack([x * d, y * d, np.full(pix.shape[0], d, dtype=np.float64)])

    def project_world(self, pts_world: Any, t_cam_world: SE3) -> ArrayF64:
        """transform (n, 3) world points into camera frame and project to pixels."""
        pts = as_matrix(pts_world, cols=3, name="pts_world")
        pts_cam = (t_cam_world @ pts.T).T
        return self.project(pts_cam)
