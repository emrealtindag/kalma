"""2d and 3d pose graph optimization on se(2) and se(3) manifolds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.numerics import symmetrize
from kalma.core.types import ArrayF64, as_matrix
from kalma.lie.se2 import SE2
from kalma.lie.se3 import SE3
from kalma.optim.losses import LossKernel
from kalma.optim.solvers import OptimResult, levenberg_marquardt_manifold


@dataclass(frozen=True)
class _BetweenFactor:
    id_i: int
    id_j: int
    relative: Any
    sqrt_info: ArrayF64  # L.T such that L @ L.T == information


def _sqrt_information(info: Any, dim: int) -> ArrayF64:
    omega = symmetrize(as_matrix(info, rows=dim, cols=dim, name="information"))
    try:
        chol = np.linalg.cholesky(omega)
    except np.linalg.LinAlgError as exc:
        raise NumericalError("information matrix must be symmetric positive definite") from exc
    return chol.T


class PoseGraph3D:
    """3d pose graph optimizer over se(3) with analytical tangent-space jacobians."""

    def __init__(self) -> None:
        self._nodes: dict[int, SE3] = {}
        self._fixed: set[int] = set()
        self._factors: list[_BetweenFactor] = []

    def add_node(self, node_id: int, pose: SE3, *, fixed: bool = False) -> None:
        if node_id in self._nodes:
            raise ValueError(f"node {node_id} already exists")
        self._nodes[node_id] = pose
        if fixed:
            self._fixed.add(node_id)

    def add_between_factor(
        self,
        id_i: int,
        id_j: int,
        relative: SE3,
        information: Any,
    ) -> None:
        if id_i not in self._nodes or id_j not in self._nodes:
            raise ValueError("factor references unknown node id")
        if id_i == id_j:
            raise ValueError("self-loop factor is not allowed")
        sqrt_info = _sqrt_information(information, dim=6)
        self._factors.append(_BetweenFactor(id_i, id_j, relative, sqrt_info))

    def optimize(
        self,
        *,
        max_iter: int = 50,
        tol: float = 1e-7,
        loss: LossKernel | None = None,
    ) -> tuple[dict[int, SE3], OptimResult]:
        """optimize free nodes using on-manifold levenberg-marquardt."""
        if not self._factors:
            return dict(self._nodes), OptimResult(dict(self._nodes), 0.0, 0, True, 0.0, 0.0)

        if not self._fixed:
            first_id = next(iter(self._nodes))
            self._fixed.add(first_id)

        free_ids = [nid for nid in self._nodes if nid not in self._fixed]
        free_idx = {nid: idx for idx, nid in enumerate(free_ids)}
        n_free = len(free_ids)
        tangent_dim = 6 * n_free
        n_res = 6 * len(self._factors)

        def residual_fn(poses: dict[int, SE3]) -> ArrayF64:
            res = np.empty(n_res, dtype=np.float64)
            for k, fac in enumerate(self._factors):
                t_i = poses[fac.id_i]
                t_j = poses[fac.id_j]
                err = (fac.relative.inverse() @ (t_i.inverse() @ t_j)).log()
                res[6 * k : 6 * (k + 1)] = fac.sqrt_info @ err
            return res

        def jacobian_fn(poses: dict[int, SE3]) -> ArrayF64:
            jac = np.zeros((n_res, tangent_dim), dtype=np.float64)
            for k, fac in enumerate(self._factors):
                t_i = poses[fac.id_i]
                t_j = poses[fac.id_j]
                err = (fac.relative.inverse() @ (t_i.inverse() @ t_j)).log()
                jr_inv = SE3.right_jacobian_inv(err)
                row = slice(6 * k, 6 * (k + 1))
                w_jr = fac.sqrt_info @ jr_inv

                if fac.id_j in free_idx:
                    cj = 6 * free_idx[fac.id_j]
                    jac[row, cj : cj + 6] = w_jr
                if fac.id_i in free_idx:
                    ci = 6 * free_idx[fac.id_i]
                    ad_ji = (t_j.inverse() @ t_i).adjoint()
                    jac[row, ci : ci + 6] = -(w_jr @ ad_ji)
            return jac

        def retract_fn(poses: dict[int, SE3], delta: ArrayF64) -> dict[int, SE3]:
            updated = dict(poses)
            for nid, idx in free_idx.items():
                updated[nid] = poses[nid].boxplus(delta[6 * idx : 6 * (idx + 1)])
            return updated

        result = levenberg_marquardt_manifold(
            residual_fn=residual_fn,
            x0=dict(self._nodes),
            retract_fn=retract_fn,
            tangent_dim=tangent_dim,
            jacobian_fn=jacobian_fn,
            loss=loss,
            max_iter=max_iter,
            tol=tol,
        )
        self._nodes = dict(result.x)
        return dict(self._nodes), result


class PoseGraph2D:
    """2d pose graph optimizer over se(2) manifolds."""

    def __init__(self) -> None:
        self._nodes: dict[int, SE2] = {}
        self._fixed: set[int] = set()
        self._factors: list[_BetweenFactor] = []

    def add_node(self, node_id: int, pose: SE2, *, fixed: bool = False) -> None:
        if node_id in self._nodes:
            raise ValueError(f"node {node_id} already exists")
        self._nodes[node_id] = pose
        if fixed:
            self._fixed.add(node_id)

    def add_between_factor(
        self,
        id_i: int,
        id_j: int,
        relative: SE2,
        information: Any,
    ) -> None:
        if id_i not in self._nodes or id_j not in self._nodes:
            raise ValueError("factor references unknown node id")
        if id_i == id_j:
            raise ValueError("self-loop factor is not allowed")
        sqrt_info = _sqrt_information(information, dim=3)
        self._factors.append(_BetweenFactor(id_i, id_j, relative, sqrt_info))

    def optimize(
        self,
        *,
        max_iter: int = 50,
        tol: float = 1e-7,
        loss: LossKernel | None = None,
    ) -> tuple[dict[int, SE2], OptimResult]:
        """optimize free nodes using on-manifold levenberg-marquardt."""
        if not self._factors:
            return dict(self._nodes), OptimResult(dict(self._nodes), 0.0, 0, True, 0.0, 0.0)

        if not self._fixed:
            first_id = next(iter(self._nodes))
            self._fixed.add(first_id)

        free_ids = [nid for nid in self._nodes if nid not in self._fixed]
        free_idx = {nid: idx for idx, nid in enumerate(free_ids)}
        n_free = len(free_ids)
        tangent_dim = 3 * n_free
        n_res = 3 * len(self._factors)

        def residual_fn(poses: dict[int, SE2]) -> ArrayF64:
            res = np.empty(n_res, dtype=np.float64)
            for k, fac in enumerate(self._factors):
                t_i = poses[fac.id_i]
                t_j = poses[fac.id_j]
                err = (fac.relative.inverse() @ (t_i.inverse() @ t_j)).log()
                res[3 * k : 3 * (k + 1)] = fac.sqrt_info @ err
            return res

        def retract_fn(poses: dict[int, SE2], delta: ArrayF64) -> dict[int, SE2]:
            updated = dict(poses)
            for nid, idx in free_idx.items():
                updated[nid] = poses[nid].boxplus(delta[3 * idx : 3 * (idx + 1)])
            return updated

        result = levenberg_marquardt_manifold(
            residual_fn=residual_fn,
            x0=dict(self._nodes),
            retract_fn=retract_fn,
            tangent_dim=tangent_dim,
            loss=loss,
            max_iter=max_iter,
            tol=tol,
        )
        self._nodes = dict(result.x)
        return dict(self._nodes), result
