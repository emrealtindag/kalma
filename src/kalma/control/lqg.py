"""discrete-time linear quadratic gaussian (lqg) regulator (lqr + kf)."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.control.lqr import dlqr
from kalma.core.numerics import symmetrize
from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.estimation.kalman import KF, GaussianState


class LQGController:
    """output-feedback discrete lqg controller combining dlqr and kalman filter."""

    def __init__(
        self,
        a_mat: Any,
        b_mat: Any,
        c_mat: Any,
        q_lqr: Any,
        r_lqr: Any,
        q_kf: Any,
        r_kf: Any,
        *,
        x0_mean: Any | None = None,
        x0_cov: Any | None = None,
    ) -> None:
        self.a = as_matrix(a_mat, square=True, name="A").copy()
        self.n = self.a.shape[0]
        self.b = as_matrix(b_mat, rows=self.n, name="B").copy()
        self.m = self.b.shape[1]
        self.c = as_matrix(c_mat, cols=self.n, name="C").copy()
        self.q_kf = symmetrize(as_matrix(q_kf, rows=self.n, cols=self.n, name="Q_kf"))
        self.r_kf = symmetrize(as_matrix(r_kf, rows=self.c.shape[0], cols=self.c.shape[0], name="R_kf"))

        self.k_lqr, self.p_lqr, self.closed_loop_eigs = dlqr(self.a, self.b, q_lqr, r_lqr)
        mean0 = np.zeros(self.n, dtype=np.float64) if x0_mean is None else as_vector(x0_mean, dim=self.n, name="x0_mean")
        cov0 = np.eye(self.n, dtype=np.float64) if x0_cov is None else as_matrix(x0_cov, rows=self.n, cols=self.n, name="x0_cov")
        self.kf = KF(GaussianState(mean0, cov0))
        self._last_u = np.zeros(self.m, dtype=np.float64)

    @property
    def state_estimate(self) -> ArrayF64:
        return self.kf.state.mean.copy()

    def step(self, z_meas: Any, *, x_ref: Any | None = None) -> ArrayF64:
        """predict with previous input, update with z_meas, and return u = -k (x_hat - x_ref)."""
        self.kf.predict(self.a, self.q_kf, b_mat=self.b, u=self._last_u)
        self.kf.update(z_meas, self.c, self.r_kf)
        err = self.kf.state.mean if x_ref is None else self.kf.state.mean - as_vector(x_ref, dim=self.n, name="x_ref")
        u = -(self.k_lqr @ err)
        self._last_u = u.copy()
        return u
