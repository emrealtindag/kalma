"""manifold bundle adjustment optimizing camera poses and 3d landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.numerics import skew
from kalma.core.types import ArrayF64, as_vector
from kalma.lie.se3 import SE3
from kalma.optim.losses import LossKernel
from kalma.optim.solvers import OptimResult, levenberg_marquardt_manifold
from kalma.vision3d.camera import PinholeCamera


@dataclass(frozen=True)
class _Observation:
    cam_id: int
    pt_id: int
    uv: ArrayF64


class BundleAdjustment:
    """reprojection-error bundle adjustment on se(3) cameras and r^3 landmarks."""

    def __init__(self, camera: PinholeCamera) -> None:
        self.camera = camera
        self._cameras: dict[int, SE3] = {}
        self._fixed_cams: set[int] = set()
        self._points: dict[int, ArrayF64] = {}
        self._fixed_pts: set[int] = set()
        self._obs: list[_Observation] = []
        self._has_distortion = any(abs(c) > 0.0 for c in (camera.k1, camera.k2, camera.p1, camera.p2))

    def add_camera(self, cam_id: int, pose: SE3, *, fixed: bool = False) -> None:
        if cam_id in self._cameras:
            raise ValueError(f"camera {cam_id} already exists")
        self._cameras[cam_id] = pose
        if fixed:
            self._fixed_cams.add(cam_id)

    def add_point(self, pt_id: int, xyz: Any, *, fixed: bool = False) -> None:
        if pt_id in self._points:
            raise ValueError(f"point {pt_id} already exists")
        self._points[pt_id] = as_vector(xyz, dim=3, name="xyz").copy()
        if fixed:
            self._fixed_pts.add(pt_id)

    def add_observation(self, cam_id: int, pt_id: int, uv: Any) -> None:
        if cam_id not in self._cameras or pt_id not in self._points:
            raise ValueError("observation references unknown camera or point id")
        self._obs.append(_Observation(cam_id, pt_id, as_vector(uv, dim=2, name="uv").copy()))

    def optimize(
        self,
        *,
        max_iter: int = 50,
        tol: float = 1e-7,
        loss: LossKernel | None = None,
    ) -> tuple[dict[int, SE3], dict[int, ArrayF64], OptimResult]:
        if not self._obs:
            empty = OptimResult((dict(self._cameras), dict(self._points)), 0.0, 0, True, 0.0, 0.0)
            return dict(self._cameras), dict(self._points), empty

        if not self._fixed_cams:
            first = next(iter(self._cameras))
            self._fixed_cams.add(first)

        free_cams = [cid for cid in self._cameras if cid not in self._fixed_cams]
        free_pts = [pid for pid in self._points if pid not in self._fixed_pts]
        cam_idx = {cid: i for i, cid in enumerate(free_cams)}
        pt_idx = {pid: i for i, pid in enumerate(free_pts)}

        n_cam_vars = 6 * len(free_cams)
        tangent_dim = n_cam_vars + 3 * len(free_pts)
        n_res = 2 * len(self._obs)
        fx, fy = self.camera.fx, self.camera.fy

        def residual_fn(state: tuple[dict[int, SE3], dict[int, ArrayF64]]) -> ArrayF64:
            cams, pts = state
            res = np.empty(n_res, dtype=np.float64)
            for k, ob in enumerate(self._obs):
                p_w = pts[ob.pt_id].reshape(1, 3)
                uv_pred = self.camera.project_world(p_w, cams[ob.cam_id])[0]
                res[2 * k : 2 * k + 2] = uv_pred - ob.uv
            return res

        def jacobian_fn(state: tuple[dict[int, SE3], dict[int, ArrayF64]]) -> ArrayF64:
            cams, pts = state
            jac = np.zeros((n_res, tangent_dim), dtype=np.float64)
            for k, ob in enumerate(self._obs):
                t_cw = cams[ob.cam_id]
                p_w = pts[ob.pt_id]
                r_mat = t_cw.rotation.as_matrix()
                p_c = t_cw.act(p_w)
                x, y, z = float(p_c[0]), float(p_c[1]), float(p_c[2])
                inv_z = 1.0 / z
                inv_z2 = inv_z * inv_z
                du_dpc = np.array(
                    [
                        [fx * inv_z, 0.0, -fx * x * inv_z2],
                        [0.0, fy * inv_z, -fy * y * inv_z2],
                    ],
                    dtype=np.float64,
                )
                row = slice(2 * k, 2 * k + 2)
                if ob.cam_id in cam_idx:
                    c0 = 6 * cam_idx[ob.cam_id]
                    jac[row, c0 : c0 + 3] = du_dpc @ r_mat
                    jac[row, c0 + 3 : c0 + 6] = -(du_dpc @ r_mat @ skew(p_w))
                if ob.pt_id in pt_idx:
                    p0 = n_cam_vars + 3 * pt_idx[ob.pt_id]
                    jac[row, p0 : p0 + 3] = du_dpc @ r_mat
            return jac

        def retract_fn(
            state: tuple[dict[int, SE3], dict[int, ArrayF64]],
            delta: ArrayF64,
        ) -> tuple[dict[int, SE3], dict[int, ArrayF64]]:
            cams, pts = state
            new_cams = dict(cams)
            new_pts = {k: v.copy() for k, v in pts.items()}
            for cid, i in cam_idx.items():
                new_cams[cid] = cams[cid].boxplus(delta[6 * i : 6 * i + 6])
            for pid, i in pt_idx.items():
                p0 = n_cam_vars + 3 * i
                new_pts[pid] = pts[pid] + delta[p0 : p0 + 3]
            return new_cams, new_pts

        x0 = (dict(self._cameras), {k: v.copy() for k, v in self._points.items()})
        res = levenberg_marquardt_manifold(
            residual_fn=residual_fn,
            x0=x0,
            retract_fn=retract_fn,
            tangent_dim=tangent_dim,
            jacobian_fn=None if self._has_distortion else jacobian_fn,
            loss=loss,
            max_iter=max_iter,
            tol=tol,
        )
        self._cameras, self._points = res.x
        return dict(self._cameras), {k: v.copy() for k, v in self._points.items()}, res
