"""geometric path tracking controllers: pure pursuit and stanley."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.numerics import wrap_to_pi
from kalma.core.types import ArrayF64, as_matrix
from kalma.lie.se2 import SE2


class PurePursuit:
    """pure pursuit lateral steering controller for ackermann/bicycle vehicles."""

    def __init__(self, lookahead: float, wheelbase: float) -> None:
        if lookahead <= 0.0 or wheelbase <= 0.0:
            raise NumericalError("lookahead and wheelbase must be positive")
        self.lookahead = float(lookahead)
        self.wheelbase = float(wheelbase)

    def steering_angle(self, pose: SE2, path: Any) -> float:
        pts = as_matrix(path, cols=2, name="path")
        pos = pose.translation
        dists = np.linalg.norm(pts - pos, axis=1)
        nearest = int(np.argmin(dists))

        target = pts[-1]
        for i in range(nearest, pts.shape[0]):
            if float(dists[i]) >= self.lookahead:
                target = pts[i]
                break

        local = pose.inverse().act(target)
        ld_sq = float(np.dot(local, local))
        if ld_sq < 1e-12:
            return 0.0
        alpha = float(np.arctan2(local[1], local[0]))
        return float(np.arctan2(2.0 * self.wheelbase * np.sin(alpha), self.lookahead))


class StanleyController:
    """stanley front-axle lateral path-tracking controller."""

    def __init__(self, k_gain: float, *, k_soft: float = 1e-2) -> None:
        if k_gain < 0.0 or k_soft <= 0.0:
            raise NumericalError("k_gain must be >= 0 and k_soft must be > 0")
        self.k_gain = float(k_gain)
        self.k_soft = float(k_soft)

    def steering_angle(self, pose: SE2, speed: float, path: Any) -> float:
        pts = as_matrix(path, cols=2, name="path")
        if pts.shape[0] < 2:
            raise ValueError("path must contain at least 2 points")
        pos = pose.translation
        yaw = pose.rotation.angle()

        dists = np.linalg.norm(pts - pos, axis=1)
        idx = int(np.argmin(dists))
        if idx == pts.shape[0] - 1:
            p0, p1 = pts[-2], pts[-1]
        else:
            p0, p1 = pts[idx], pts[idx + 1]

        tangent = p1 - p0
        path_yaw = float(np.arctan2(tangent[1], tangent[0]))
        heading_err = float(wrap_to_pi(path_yaw - yaw))

        # signed cross-track error (positive when path is to the left of vehicle)
        rel = p0 - pos
        cross_track = float(np.sin(path_yaw) * rel[0] - np.cos(path_yaw) * rel[1])
        steer = heading_err - float(np.arctan2(self.k_gain * cross_track, abs(float(speed)) + self.k_soft))
        return float(wrap_to_pi(steer))
