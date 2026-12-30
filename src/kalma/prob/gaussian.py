"""multivariate gaussian operations and unscented uncertainty propagation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from kalma.core.numerics import project_to_spd, symmetrize
from kalma.core.types import ArrayF64, as_matrix, as_vector


class MultivariateGaussian:
    """multivariate normal distribution n(mean, cov)."""

    def __init__(self, mean: Any, cov: Any) -> None:
        self.mean = as_vector(mean, name="mean").copy()
        self.dim = self.mean.shape[0]
        self.cov = symmetrize(as_matrix(cov, rows=self.dim, cols=self.dim, name="cov"))
        self._chol = np.linalg.cholesky(self.cov)

    def mahalanobis(self, x: Any) -> float:
        diff = as_vector(x, dim=self.dim, name="x") - self.mean
        whitened = np.linalg.solve(self._chol, diff)
        return float(np.linalg.norm(whitened))

    def log_pdf(self, x: Any) -> float:
        maha = self.mahalanobis(x)
        log_det = 2.0 * float(np.sum(np.log(np.diag(self._chol))))
        return float(-0.5 * (self.dim * np.log(2.0 * np.pi) + log_det + maha * maha))

    def sample(self, n: int = 1, *, rng: np.random.Generator | None = None) -> ArrayF64:
        gen = rng if rng is not None else np.random.default_rng()
        z = gen.standard_normal((n, self.dim))
        return self.mean + z @ self._chol.T

    def linear_transform(self, a_mat: Any, offset: Any | None = None) -> MultivariateGaussian:
        a = as_matrix(a_mat, cols=self.dim, name="A")
        b = np.zeros(a.shape[0], dtype=np.float64) if offset is None else as_vector(offset, dim=a.shape[0], name="offset")
        return MultivariateGaussian(a @ self.mean + b, symmetrize(a @ self.cov @ a.T))

    def condition(self, indices_obs: list[int], values_obs: Any) -> MultivariateGaussian:
        """condition on observed indices via schur complement."""
        obs = list(indices_obs)
        obs_set = set(obs)
        free = [i for i in range(self.dim) if i not in obs_set]
        y = as_vector(values_obs, dim=len(obs), name="values_obs")

        mu_x = self.mean[free]
        mu_y = self.mean[obs]
        s_xx = self.cov[np.ix_(free, free)]
        s_xy = self.cov[np.ix_(free, obs)]
        s_yy = self.cov[np.ix_(obs, obs)]

        gain = np.linalg.solve(s_yy, s_xy.T).T
        mean_cond = mu_x + gain @ (y - mu_y)
        cov_cond = symmetrize(s_xx - gain @ s_xy.T)
        return MultivariateGaussian(mean_cond, cov_cond)


def unscented_transform(
    mean: Any,
    cov: Any,
    func: Callable[[ArrayF64], Any],
    *,
    alpha: float = 0.3,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[ArrayF64, ArrayF64]:
    """propagate gaussian belief through nonlinear func via scaled sigma points."""
    mu = as_vector(mean, name="mean")
    n = mu.shape[0]
    p = symmetrize(as_matrix(cov, rows=n, cols=n, name="cov"))
    lam = alpha * alpha * (n + kappa) - n
    scale = n + lam

    wm = np.full(2 * n + 1, 0.5 / scale, dtype=np.float64)
    wc = np.full(2 * n + 1, 0.5 / scale, dtype=np.float64)
    wm[0] = lam / scale
    wc[0] = lam / scale + (1.0 - alpha * alpha + beta)

    scaled = scale * p
    try:
        sqrt_p = np.linalg.cholesky(scaled)
    except np.linalg.LinAlgError:
        sqrt_p = np.linalg.cholesky(project_to_spd(scaled, min_eig=1e-12))

    pts = np.empty((2 * n + 1, n), dtype=np.float64)
    pts[0] = mu
    for i in range(n):
        col = sqrt_p[:, i]
        pts[i + 1] = mu + col
        pts[n + i + 1] = mu - col

    y_pts = np.array([as_vector(func(pt), name="func(sigma)") for pt in pts], dtype=np.float64)
    y_mean = wm @ y_pts
    dy = y_pts - y_mean
    y_cov = symmetrize((dy.T * wc) @ dy)
    return y_mean, y_cov
