"""manifold imu pre-integration (forster et al., ieee tro 2017)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.numerics import skew, symmetrize
from kalma.core.types import ArrayF64, as_vector
from kalma.estimation.imu import IMUNoiseModel
from kalma.lie.so3 import SO3


@dataclass(frozen=True)
class PreintegratedMeasurements:
    """snapshot of pre-integrated imu deltas, covariance, and bias jacobians."""

    delta_r: SO3
    delta_v: ArrayF64
    delta_p: ArrayF64
    dt_sum: float
    cov: ArrayF64
    dr_dbg: ArrayF64
    dv_dbg: ArrayF64
    dv_dba: ArrayF64
    dp_dbg: ArrayF64
    dp_dba: ArrayF64
    ba_init: ArrayF64
    bg_init: ArrayF64


class IMUPreintegrator:
    """on-manifold imu pre-integrator with covariance and first-order bias jacobians.

    covariance order is [dtheta, dv, dp] (9x9).
    """

    def __init__(
        self,
        imu_noise: IMUNoiseModel,
        *,
        ba_init: Any = (0.0, 0.0, 0.0),
        bg_init: Any = (0.0, 0.0, 0.0),
    ) -> None:
        self.imu_noise = imu_noise
        self.ba_init = as_vector(ba_init, dim=3, name="ba_init").copy()
        self.bg_init = as_vector(bg_init, dim=3, name="bg_init").copy()
        self.reset()

    def reset(self) -> None:
        self.delta_r = SO3.identity()
        self.delta_v = np.zeros(3, dtype=np.float64)
        self.delta_p = np.zeros(3, dtype=np.float64)
        self.dt_sum = 0.0
        self.cov = np.zeros((9, 9), dtype=np.float64)
        self.dr_dbg = np.zeros((3, 3), dtype=np.float64)
        self.dv_dbg = np.zeros((3, 3), dtype=np.float64)
        self.dv_dba = np.zeros((3, 3), dtype=np.float64)
        self.dp_dbg = np.zeros((3, 3), dtype=np.float64)
        self.dp_dba = np.zeros((3, 3), dtype=np.float64)

    def integrate(self, accel: Any, gyro: Any, dt: float) -> None:
        """integrate one body-frame imu measurement over interval dt."""
        if dt <= 0.0 or not np.isfinite(dt):
            raise NumericalError(f"dt must be positive and finite, got {dt}")
        a_u = as_vector(accel, dim=3, name="accel") - self.ba_init
        w_u = as_vector(gyro, dim=3, name="gyro") - self.bg_init

        dt2 = dt * dt
        r_k = self.delta_r.as_matrix()
        d_rot = SO3.exp(w_u * dt)
        d_rot_mat = d_rot.as_matrix()
        jr_k = SO3.right_jacobian(w_u * dt)
        a_skew = skew(a_u)

        # propagate 9x9 error covariance [dtheta, dv, dp]
        a_mat = np.eye(9, dtype=np.float64)
        a_mat[0:3, 0:3] = d_rot_mat.T
        a_mat[3:6, 0:3] = -(r_k @ a_skew) * dt
        a_mat[6:9, 0:3] = -0.5 * (r_k @ a_skew) * dt2
        a_mat[6:9, 3:6] = np.eye(3, dtype=np.float64) * dt

        b_mat = np.zeros((9, 6), dtype=np.float64)
        b_mat[0:3, 0:3] = jr_k
        b_mat[3:6, 3:6] = r_k
        b_mat[6:9, 3:6] = 0.5 * r_k * dt

        q_d = np.diag(
            [
                *(3 * [self.imu_noise.gyro_noise_density**2 * dt]),
                *(3 * [self.imu_noise.accel_noise_density**2 * dt]),
            ]
        )
        self.cov = symmetrize(a_mat @ self.cov @ a_mat.T + b_mat @ q_d @ b_mat.T)

        # propagate bias jacobians using state prior to step update
        r_askew_dr = r_k @ a_skew @ self.dr_dbg
        self.dp_dba = self.dp_dba + self.dv_dba * dt - 0.5 * r_k * dt2
        self.dp_dbg = self.dp_dbg + self.dv_dbg * dt - 0.5 * r_askew_dr * dt2
        self.dv_dba = self.dv_dba - r_k * dt
        self.dv_dbg = self.dv_dbg - r_askew_dr * dt
        self.dr_dbg = d_rot_mat.T @ self.dr_dbg - jr_k * dt

        # update nominal pre-integrated deltas
        a_delta = r_k @ a_u
        self.delta_p = self.delta_p + self.delta_v * dt + 0.5 * a_delta * dt2
        self.delta_v = self.delta_v + a_delta * dt
        self.delta_r = self.delta_r @ d_rot
        self.dt_sum += float(dt)

    def snapshot(self) -> PreintegratedMeasurements:
        return PreintegratedMeasurements(
            delta_r=self.delta_r,
            delta_v=self.delta_v.copy(),
            delta_p=self.delta_p.copy(),
            dt_sum=self.dt_sum,
            cov=self.cov.copy(),
            dr_dbg=self.dr_dbg.copy(),
            dv_dbg=self.dv_dbg.copy(),
            dv_dba=self.dv_dba.copy(),
            dp_dbg=self.dp_dbg.copy(),
            dp_dba=self.dp_dba.copy(),
            ba_init=self.ba_init.copy(),
            bg_init=self.bg_init.copy(),
        )

    def corrected(self, ba: Any, bg: Any) -> tuple[SO3, ArrayF64, ArrayF64]:
        """return first-order bias-corrected (delta_r, delta_v, delta_p)."""
        dba = as_vector(ba, dim=3, name="ba") - self.ba_init
        dbg = as_vector(bg, dim=3, name="bg") - self.bg_init
        dr_corr = self.delta_r @ SO3.exp(self.dr_dbg @ dbg)
        dv_corr = self.delta_v + self.dv_dba @ dba + self.dv_dbg @ dbg
        dp_corr = self.delta_p + self.dp_dba @ dba + self.dp_dbg @ dbg
        return dr_corr, dv_corr, dp_corr

    def residual(
        self,
        r_i: SO3,
        v_i: Any,
        p_i: Any,
        r_j: SO3,
        v_j: Any,
        p_j: Any,
        ba: Any,
        bg: Any,
        *,
        gravity: Any = (0.0, 0.0, -9.80665),
    ) -> ArrayF64:
        """9d pre-integration residual [r_rot, r_vel, r_pos] between keyframes i and j."""
        vi = as_vector(v_i, dim=3, name="v_i")
        pi = as_vector(p_i, dim=3, name="p_i")
        vj = as_vector(v_j, dim=3, name="v_j")
        pj = as_vector(p_j, dim=3, name="p_j")
        g = as_vector(gravity, dim=3, name="gravity")
        dt = self.dt_sum

        dr_corr, dv_corr, dp_corr = self.corrected(ba, bg)
        ri_inv = r_i.inverse()
        r_rot = (dr_corr.inverse() @ (ri_inv @ r_j)).log()
        r_vel = ri_inv.act(vj - vi - g * dt) - dv_corr
        r_pos = ri_inv.act(pj - pi - vi * dt - 0.5 * g * (dt * dt)) - dp_corr
        return np.concatenate([r_rot, r_vel, r_pos])
