"""standard dh serial manipulator forward/inverse kinematics and geometric jacobian."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_vector
from kalma.lie.se3 import SE3
from kalma.lie.so3 import SO3


@dataclass(frozen=True)
class DHLink:
    """standard denavit-hartenberg link parameters."""

    a: float
    alpha: float
    d: float
    theta_offset: float = 0.0
    joint_type: str = "revolute"

    def __post_init__(self) -> None:
        if self.joint_type not in ("revolute", "prismatic"):
            raise ValueError(f"joint_type must be 'revolute' or 'prismatic', got '{self.joint_type}'")

    def transform(self, q: float) -> SE3:
        theta = self.theta_offset + (float(q) if self.joint_type == "revolute" else 0.0)
        d = self.d + (float(q) if self.joint_type == "prismatic" else 0.0)
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        ca, sa = float(np.cos(self.alpha)), float(np.sin(self.alpha))
        rot = np.array(
            [
                [ct, -st * ca, st * sa],
                [st, ct * ca, -ct * sa],
                [0.0, sa, ca],
            ],
            dtype=np.float64,
        )
        t = np.array([self.a * ct, self.a * st, d], dtype=np.float64)
        return SE3.from_rt(SO3.from_matrix(rot), t)


class SerialManipulator:
    """serial-link robot manipulator defined by standard dh parameters."""

    def __init__(self, links: list[DHLink]) -> None:
        if not links:
            raise ValueError("manipulator must contain at least one link")
        self.links = list(links)
        self.n_joints = len(self.links)

    def link_poses(self, q: Any) -> list[SE3]:
        """return cumulative transforms [T_0_0, T_0_1, ..., T_0_n]."""
        qv = as_vector(q, dim=self.n_joints, name="q")
        poses = [SE3.identity()]
        curr = SE3.identity()
        for link, qi in zip(self.links, qv):
            curr = curr @ link.transform(float(qi))
            poses.append(curr)
        return poses

    def forward_kinematics(self, q: Any) -> SE3:
        return self.link_poses(q)[-1]

    def geometric_jacobian(self, q: Any) -> ArrayF64:
        """6xn base-frame geometric jacobian [J_v; J_w] (translation-first)."""
        poses = self.link_poses(q)
        p_ee = poses[-1].translation
        jac = np.zeros((6, self.n_joints), dtype=np.float64)
        for i, link in enumerate(self.links):
            t_i = poses[i]
            z_i = t_i.rotation.as_matrix()[:, 2]
            if link.joint_type == "revolute":
                jac[:3, i] = np.cross(z_i, p_ee - t_i.translation)
                jac[3:, i] = z_i
            else:
                jac[:3, i] = z_i
        return jac

    def inverse_kinematics(
        self,
        target: SE3,
        *,
        q_init: Any | None = None,
        max_iter: int = 150,
        tol: float = 1e-7,
        damping: float = 1e-2,
    ) -> tuple[ArrayF64, bool]:
        """damped least-squares inverse kinematics matching target se(3) pose."""
        q = np.zeros(self.n_joints, dtype=np.float64) if q_init is None else as_vector(q_init, dim=self.n_joints, name="q_init").copy()
        lam2 = float(damping * damping)

        for _ in range(max_iter):
            curr = self.forward_kinematics(q)
            err_p = target.translation - curr.translation
            err_r = (target.rotation @ curr.rotation.inverse()).log()
            err = np.concatenate([err_p, err_r])
            if float(np.linalg.norm(err)) < tol:
                return q, True
            jac = self.geometric_jacobian(q)
            jjt = jac @ jac.T + lam2 * np.eye(6, dtype=np.float64)
            dq = jac.T @ np.linalg.solve(jjt, err)
            q = q + dq

        curr = self.forward_kinematics(q)
        err_p = target.translation - curr.translation
        err_r = (target.rotation @ curr.rotation.inverse()).log()
        converged = float(np.linalg.norm(np.concatenate([err_p, err_r]))) < tol
        return q, converged
