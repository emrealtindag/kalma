"""15-state quaternion/so(3) error-state kalman filter (joan sola 2017)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.numerics import skew, symmetrize
from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.estimation.imu import IMUNoiseModel
from kalma.estimation.kalman import _joseph_update
from kalma.lie.se3 import SE3
from kalma.lie.so3 import SO3
from kalma.lie.quaternion import UnitQuaternion


@dataclass
class ESKFState:
    """nominal state and 15x15 error covariance for [p, v, theta, ba, bg]."""

    p: ArrayF64
    v: ArrayF64
    q: UnitQuaternion
    ba: ArrayF64
    bg: ArrayF64
    cov: ArrayF64

    def __post_init__(self) -> None:
        self.p = as_vector(self.p, dim=3, name="p").copy()
        self.v = as_vector(self.v, dim=3, name="v").copy()
        self.ba = as_vector(self.ba, dim=3, name="ba").copy()
        self.bg = as_vector(self.bg, dim=3, name="bg").copy()
        self.cov = symmetrize(as_matrix(self.cov, rows=15, cols=15, name="cov"))


class ESKF:
    """15-state error-state kalman filter for loosely coupled imu navigation."""

    def __init__(
        self,
        state: ESKFState,
        imu_noise: IMUNoiseModel,
        *,
        gravity: Any = (0.0, 0.0, -9.80665),
    ) -> None:
        self.state = ESKFState(state.p, state.v, state.q, state.ba, state.bg, state.cov)
        self.imu_noise = imu_noise
        self.gravity = as_vector(gravity, dim=3, name="gravity").copy()

    def predict(self, accel: Any, gyro: Any, dt: float) -> ESKFState:
        """propagate nominal state on so(3) and error-state covariance."""
        if dt <= 0.0 or not np.isfinite(dt):
            raise NumericalError(f"dt must be positive and finite, got {dt}")
        a_m = as_vector(accel, dim=3, name="accel")
        w_m = as_vector(gyro, dim=3, name="gyro")

        s = self.state
        a_u = a_m - s.ba
        w_u = w_m - s.bg
        r_mat = s.q.to_so3().as_matrix()
        a_world = r_mat @ a_u + self.gravity
        d_rot = SO3.exp(w_u * dt)

        p_new = s.p + s.v * dt + 0.5 * a_world * (dt * dt)
        v_new = s.v + a_world * dt
        q_new = s.q @ UnitQuaternion.from_rotvec(w_u * dt)

        f_x = np.eye(15, dtype=np.float64)
        f_x[0:3, 3:6] = np.eye(3, dtype=np.float64) * dt
        f_x[3:6, 6:9] = -(r_mat @ skew(a_u)) * dt
        f_x[3:6, 9:12] = -r_mat * dt
        f_x[6:9, 6:9] = d_rot.as_matrix().T
        f_x[6:9, 12:15] = -np.eye(3, dtype=np.float64) * dt

        f_i = np.zeros((15, 12), dtype=np.float64)
        f_i[3:15, 0:12] = np.eye(12, dtype=np.float64)
        q_i = self.imu_noise.discrete_noise_cov(dt)

        cov_new = symmetrize(f_x @ s.cov @ f_x.T + f_i @ q_i @ f_i.T)
        self.state = ESKFState(p_new, v_new, q_new, s.ba, s.bg, cov_new)
        return self.state

    def _inject_and_reset(self, dx: ArrayF64, cov_upd: ArrayF64) -> ESKFState:
        s = self.state
        dtheta = dx[6:9]
        p_new = s.p + dx[0:3]
        v_new = s.v + dx[3:6]
        q_new = s.q @ UnitQuaternion.from_rotvec(dtheta)
        ba_new = s.ba + dx[9:12]
        bg_new = s.bg + dx[12:15]

        g_reset = np.eye(15, dtype=np.float64)
        g_reset[6:9, 6:9] = np.eye(3, dtype=np.float64) - 0.5 * skew(dtheta)
        cov_reset = symmetrize(g_reset @ cov_upd @ g_reset.T)
        self.state = ESKFState(p_new, v_new, q_new, ba_new, bg_new, cov_reset)
        return self.state

    def update_position(self, pos_meas: Any, r_pos: Any) -> ESKFState:
        """assimilate a 3d position measurement with joseph-form update and reset."""
        z = as_vector(pos_meas, dim=3, name="pos_meas")
        r = as_matrix(r_pos, rows=3, cols=3, name="r_pos")
        h = np.zeros((3, 15), dtype=np.float64)
        h[0:3, 0:3] = np.eye(3, dtype=np.float64)
        k, cov_upd = _joseph_update(self.state.cov, h, r)
        dx = k @ (z - self.state.p)
        return self._inject_and_reset(dx, cov_upd)

    def update_pose(self, pose_meas: SE3, r_pose: Any) -> ESKFState:
        """assimilate a 6-dof se(3) pose measurement (noise order: [pos, rot])."""
        r = as_matrix(r_pose, rows=6, cols=6, name="r_pose")
        h = np.zeros((6, 15), dtype=np.float64)
        h[0:3, 0:3] = np.eye(3, dtype=np.float64)
        h[3:6, 6:9] = np.eye(3, dtype=np.float64)
        err_p = pose_meas.translation - self.state.p
        err_r = (self.state.q.to_so3().inverse() @ pose_meas.rotation).log()
        innov = np.concatenate([err_p, err_r])
        k, cov_upd = _joseph_update(self.state.cov, h, r)
        dx = k @ innov
        return self._inject_and_reset(dx, cov_upd)
