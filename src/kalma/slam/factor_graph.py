"""tightly coupled 15-dof inertial factor graph (pose, velocity, accel/gyro bias)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.numerics import project_to_spd, symmetrize
from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.lie.se3 import SE3
from kalma.optim.losses import LossKernel
from kalma.optim.solvers import OptimResult, levenberg_marquardt_manifold
from kalma.slam.imu_preintegration import IMUPreintegrator


@dataclass(frozen=True)
class NavNode:
    """navigation keyframe state (se(3) pose, velocity, accel bias, gyro bias)."""

    pose: SE3
    v: ArrayF64
    ba: ArrayF64
    bg: ArrayF64

    def __post_init__(self) -> None:
        object.__setattr__(self, "v", as_vector(self.v, dim=3, name="v").copy())
        object.__setattr__(self, "ba", as_vector(self.ba, dim=3, name="ba").copy())
        object.__setattr__(self, "bg", as_vector(self.bg, dim=3, name="bg").copy())


@dataclass(frozen=True)
class _PosFactor:
    node_id: int
    pos: ArrayF64
    sqrt_info: ArrayF64


@dataclass(frozen=True)
class _PoseFactor:
    node_id: int
    pose: SE3
    sqrt_info: ArrayF64


@dataclass(frozen=True)
class _IMUFactor:
    id_i: int
    id_j: int
    preint: IMUPreintegrator
    sqrt_info: ArrayF64
    gravity: ArrayF64


def _chol_t(info: Any, dim: int) -> ArrayF64:
    omega = symmetrize(as_matrix(info, rows=dim, cols=dim, name="information"))
    try:
        return np.linalg.cholesky(omega).T
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(project_to_spd(omega, min_eig=1e-9)).T


class InertialFactorGraph:
    """factor graph combining forster imu pre-integration, position, and pose factors."""

    def __init__(self) -> None:
        self._nodes: dict[int, NavNode] = {}
        self._fixed: set[int] = set()
        self._pos_factors: list[_PosFactor] = []
        self._pose_factors: list[_PoseFactor] = []
        self._imu_factors: list[_IMUFactor] = []

    def add_node(self, node_id: int, state: NavNode, *, fixed: bool = False) -> None:
        if node_id in self._nodes:
            raise ValueError(f"node {node_id} already exists")
        self._nodes[node_id] = state
        if fixed:
            self._fixed.add(node_id)

    def add_position_factor(self, node_id: int, pos_meas: Any, information: Any) -> None:
        if node_id not in self._nodes:
            raise ValueError(f"unknown node {node_id}")
        self._pos_factors.append(_PosFactor(node_id, as_vector(pos_meas, dim=3, name="pos_meas").copy(), _chol_t(information, 3)))

    def add_pose_factor(self, node_id: int, pose_meas: SE3, information: Any) -> None:
        if node_id not in self._nodes:
            raise ValueError(f"unknown node {node_id}")
        self._pose_factors.append(_PoseFactor(node_id, pose_meas, _chol_t(information, 6)))

    def add_imu_factor(
        self,
        id_i: int,
        id_j: int,
        preint: IMUPreintegrator,
        *,
        information: Any | None = None,
        gravity: Any = (0.0, 0.0, -9.80665),
    ) -> None:
        if id_i not in self._nodes or id_j not in self._nodes:
            raise ValueError("imu factor references unknown node id")
        if information is None:
            info = np.linalg.inv(project_to_spd(preint.cov, min_eig=1e-9))
        else:
            info = information
        g = as_vector(gravity, dim=3, name="gravity").copy()
        self._imu_factors.append(_IMUFactor(id_i, id_j, preint, _chol_t(info, 9), g))

    def optimize(
        self,
        *,
        max_iter: int = 40,
        tol: float = 1e-7,
        loss: LossKernel | None = None,
    ) -> tuple[dict[int, NavNode], OptimResult]:
        free_ids = [nid for nid in self._nodes if nid not in self._fixed]
        free_idx = {nid: i for i, nid in enumerate(free_ids)}
        tangent_dim = 15 * len(free_ids)
        if tangent_dim == 0:
            return dict(self._nodes), OptimResult(dict(self._nodes), 0.0, 0, True, 0.0, 0.0)

        def residual_fn(nodes: dict[int, NavNode]) -> ArrayF64:
            chunks: list[ArrayF64] = []
            for pf in self._pos_factors:
                n = nodes[pf.node_id]
                chunks.append(pf.sqrt_info @ (n.pose.translation - pf.pos))
            for pose_f in self._pose_factors:
                n = nodes[pose_f.node_id]
                err = (pose_f.pose.inverse() @ n.pose).log()
                chunks.append(pose_f.sqrt_info @ err)
            for imf in self._imu_factors:
                ni = nodes[imf.id_i]
                nj = nodes[imf.id_j]
                r_imu = imf.preint.residual(
                    ni.pose.rotation,
                    ni.v,
                    ni.pose.translation,
                    nj.pose.rotation,
                    nj.v,
                    nj.pose.translation,
                    ni.ba,
                    ni.bg,
                    gravity=imf.gravity,
                )
                chunks.append(imf.sqrt_info @ r_imu)
                # small random-walk consistency prior linking biases between keyframes
                chunks.append(10.0 * (nj.ba - ni.ba))
                chunks.append(50.0 * (nj.bg - ni.bg))
            return np.concatenate(chunks)

        def retract_fn(nodes: dict[int, NavNode], delta: ArrayF64) -> dict[int, NavNode]:
            updated = dict(nodes)
            for nid, i in free_idx.items():
                d = delta[15 * i : 15 * (i + 1)]
                n = nodes[nid]
                updated[nid] = NavNode(
                    pose=n.pose.boxplus(d[0:6]),
                    v=n.v + d[6:9],
                    ba=n.ba + d[9:12],
                    bg=n.bg + d[12:15],
                )
            return updated

        res = levenberg_marquardt_manifold(
            residual_fn=residual_fn,
            x0=dict(self._nodes),
            retract_fn=retract_fn,
            tangent_dim=tangent_dim,
            loss=loss,
            max_iter=max_iter,
            tol=tol,
        )
        self._nodes = dict(res.x)
        return dict(self._nodes), res
