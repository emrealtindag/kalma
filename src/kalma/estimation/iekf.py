"""right-invariant extended kalman filter on se(3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.numerics import symmetrize
from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.estimation.kalman import _joseph_update
from kalma.lie.se3 import SE3


@dataclass
class SE3Belief:
    """pose estimate on se(3) with 6x6 right-invariant tangent covariance."""

    pose: SE3
    cov: ArrayF64

    def __post_init__(self) -> None:
        self.cov = symmetrize(as_matrix(self.cov, rows=6, cols=6, name="cov"))


class RightIEKF:
    """right-invariant ekf for 6-dof pose estimation on se(3)."""

    def __init__(self, belief: SE3Belief) -> None:
        self.belief = SE3Belief(belief.pose, belief.cov)

    def predict(self, twist: Any, q_twist: Any) -> SE3Belief:
        """propagate pose with body-frame incremental twist xi in se(3)."""
        xi = as_vector(twist, dim=6, name="twist")
        q = as_matrix(q_twist, rows=6, cols=6, name="q_twist")
        g = self.belief.pose.adjoint() @ SE3.right_jacobian(xi)
        pose_new = self.belief.pose @ SE3.exp(xi)
        cov_new = symmetrize(self.belief.cov + g @ q @ g.T)
        self.belief = SE3Belief(pose_new, cov_new)
        return self.belief

    def update_pose(self, pose_meas: SE3, r_body: Any) -> SE3Belief:
        """assimilate a 6-dof pose measurement with body-frame noise covariance."""
        r = as_matrix(r_body, rows=6, cols=6, name="r_body")
        ad = self.belief.pose.adjoint()
        r_eff = symmetrize(ad @ r @ ad.T)
        h = np.eye(6, dtype=np.float64)
        k, cov_upd = _joseph_update(self.belief.cov, h, r_eff)
        innov = (pose_meas @ self.belief.pose.inverse()).log()
        pose_new = SE3.exp(k @ innov) @ self.belief.pose
        self.belief = SE3Belief(pose_new, cov_upd)
        return self.belief
