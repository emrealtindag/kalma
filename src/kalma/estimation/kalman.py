"""linear kf, extended kf, and unscented kf with joseph-form covariance updates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.numerics import project_to_spd, symmetrize
from kalma.core.types import ArrayF64, as_matrix, as_vector


@dataclass
class GaussianState:
    """gaussian belief (mean, covariance)."""

    mean: ArrayF64
    cov: ArrayF64

    def __post_init__(self) -> None:
        self.mean = as_vector(self.mean, name="mean").copy()
        n = self.mean.shape[0]
        self.cov = symmetrize(as_matrix(self.cov, rows=n, cols=n, name="cov"))


def _joseph_update(
    p: ArrayF64,
    h: ArrayF64,
    r: ArrayF64,
) -> tuple[ArrayF64, ArrayF64]:
    """compute kalman gain and joseph-form updated covariance."""
    s = symmetrize(h @ p @ h.T + r)
    k = np.linalg.solve(s, h @ p).T
    i_kh = np.eye(p.shape[0], dtype=np.float64) - k @ h
    p_upd = symmetrize(i_kh @ p @ i_kh.T + k @ r @ k.T)
    return k, p_upd


class KF:
    """linear discrete-time kalman filter."""

    def __init__(self, state: GaussianState) -> None:
        self.state = GaussianState(state.mean, state.cov)

    def predict(
        self,
        f_mat: Any,
        q_mat: Any,
        *,
        b_mat: Any | None = None,
        u: Any | None = None,
    ) -> GaussianState:
        n = self.state.mean.shape[0]
        f = as_matrix(f_mat, rows=n, cols=n, name="F")
        q = as_matrix(q_mat, rows=n, cols=n, name="Q")
        mean = f @ self.state.mean
        if b_mat is not None and u is not None:
            u_vec = as_vector(u, name="u")
            b = as_matrix(b_mat, rows=n, cols=u_vec.shape[0], name="B")
            mean = mean + b @ u_vec
        cov = symmetrize(f @ self.state.cov @ f.T + q)
        self.state = GaussianState(mean, cov)
        return self.state

    def update(self, z: Any, h_mat: Any, r_mat: Any) -> GaussianState:
        z_vec = as_vector(z, name="z")
        m, n = z_vec.shape[0], self.state.mean.shape[0]
        h = as_matrix(h_mat, rows=m, cols=n, name="H")
        r = as_matrix(r_mat, rows=m, cols=m, name="R")
        k, p_upd = _joseph_update(self.state.cov, h, r)
        innov = z_vec - h @ self.state.mean
        self.state = GaussianState(self.state.mean + k @ innov, p_upd)
        return self.state


class EKF:
    """extended kalman filter with joseph-form covariance update."""

    def __init__(self, state: GaussianState) -> None:
        self.state = GaussianState(state.mean, state.cov)

    def predict(
        self,
        f_fn: Callable[[ArrayF64], Any],
        f_jac: Any,
        q_mat: Any,
    ) -> GaussianState:
        n = self.state.mean.shape[0]
        f = as_matrix(f_jac, rows=n, cols=n, name="F")
        q = as_matrix(q_mat, rows=n, cols=n, name="Q")
        mean = as_vector(f_fn(self.state.mean), dim=n, name="f(x)")
        cov = symmetrize(f @ self.state.cov @ f.T + q)
        self.state = GaussianState(mean, cov)
        return self.state

    def update(
        self,
        z: Any,
        h_fn: Callable[[ArrayF64], Any],
        h_jac: Any,
        r_mat: Any,
        *,
        innovation_fn: Callable[[ArrayF64, ArrayF64], ArrayF64] | None = None,
    ) -> GaussianState:
        z_vec = as_vector(z, name="z")
        m, n = z_vec.shape[0], self.state.mean.shape[0]
        h = as_matrix(h_jac, rows=m, cols=n, name="H")
        r = as_matrix(r_mat, rows=m, cols=m, name="R")
        z_pred = as_vector(h_fn(self.state.mean), dim=m, name="h(x)")
        innov = innovation_fn(z_vec, z_pred) if innovation_fn is not None else z_vec - z_pred
        k, p_upd = _joseph_update(self.state.cov, h, r)
        self.state = GaussianState(self.state.mean + k @ innov, p_upd)
        return self.state


class UKF:
    """unscented kalman filter using van der merwe scaled sigma points."""

    def __init__(
        self,
        state: GaussianState,
        *,
        alpha: float = 0.3,
        beta: float = 2.0,
        kappa: float = 0.0,
    ) -> None:
        self.state = GaussianState(state.mean, state.cov)
        self.n = self.state.mean.shape[0]
        lam = alpha * alpha * (self.n + kappa) - self.n
        scale = self.n + lam
        if scale <= 0.0:
            raise NumericalError("ukf scaling parameter n + lambda must be positive")
        self._scale = float(scale)
        wm = np.full(2 * self.n + 1, 0.5 / scale, dtype=np.float64)
        wc = np.full(2 * self.n + 1, 0.5 / scale, dtype=np.float64)
        wm[0] = lam / scale
        wc[0] = lam / scale + (1.0 - alpha * alpha + beta)
        self._wm = wm
        self._wc = wc

    def sigma_points(self, mean: ArrayF64, cov: ArrayF64) -> ArrayF64:
        scaled = self._scale * symmetrize(cov)
        try:
            sqrt_mat = np.linalg.cholesky(scaled)
        except np.linalg.LinAlgError:
            sqrt_mat = np.linalg.cholesky(project_to_spd(scaled, min_eig=1e-12))
        pts = np.empty((2 * self.n + 1, self.n), dtype=np.float64)
        pts[0] = mean
        for i in range(self.n):
            col = sqrt_mat[:, i]
            pts[i + 1] = mean + col
            pts[self.n + i + 1] = mean - col
        return pts

    def predict(
        self,
        f_fn: Callable[[ArrayF64], Any],
        q_mat: Any,
    ) -> GaussianState:
        q = as_matrix(q_mat, rows=self.n, cols=self.n, name="Q")
        pts = self.sigma_points(self.state.mean, self.state.cov)
        y_pts = np.array([as_vector(f_fn(p), dim=self.n, name="f(sigma)") for p in pts])
        mean = self._wm @ y_pts
        diff = y_pts - mean
        cov = symmetrize((diff.T * self._wc) @ diff + q)
        self.state = GaussianState(mean, cov)
        return self.state

    def update(
        self,
        z: Any,
        h_fn: Callable[[ArrayF64], Any],
        r_mat: Any,
        *,
        innovation_fn: Callable[[ArrayF64, ArrayF64], ArrayF64] | None = None,
        z_mean_fn: Callable[[ArrayF64, ArrayF64], ArrayF64] | None = None,
    ) -> GaussianState:
        z_vec = as_vector(z, name="z")
        m = z_vec.shape[0]
        r = as_matrix(r_mat, rows=m, cols=m, name="R")
        pts = self.sigma_points(self.state.mean, self.state.cov)
        z_pts = np.array([as_vector(h_fn(p), dim=m, name="h(sigma)") for p in pts])
        z_mean = z_mean_fn(z_pts, self._wm) if z_mean_fn is not None else self._wm @ z_pts

        if innovation_fn is not None:
            dz = np.array([innovation_fn(zp, z_mean) for zp in z_pts])
            innov = innovation_fn(z_vec, z_mean)
        else:
            dz = z_pts - z_mean
            innov = z_vec - z_mean

        dx = pts - self.state.mean
        s = symmetrize((dz.T * self._wc) @ dz + r)
        pxz = (dx.T * self._wc) @ dz
        k = np.linalg.solve(s, pxz.T).T
        mean = self.state.mean + k @ innov
        cov = symmetrize(self.state.cov - k @ s @ k.T)
        self.state = GaussianState(mean, cov)
        return self.state
