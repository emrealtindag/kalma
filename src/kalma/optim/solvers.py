"""gauss-newton, levenberg-marquardt, and manifold nonlinear least-squares solvers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from kalma.core.numerics import finite_diff_jacobian
from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.optim.losses import L2Loss, LossKernel

TState = TypeVar("TState")


@dataclass(frozen=True)
class OptimResult:
    """summary of a nonlinear least-squares solve."""

    x: Any
    cost: float
    iterations: int
    converged: bool
    grad_norm: float
    step_norm: float


def _weighted_cost_and_normal(
    r: ArrayF64,
    j: ArrayF64,
    loss: LossKernel,
) -> tuple[float, ArrayF64, ArrayF64]:
    # apply robust kernel elementwise (irls) so outliers do not downweight inliers
    if isinstance(loss, L2Loss):
        cost = 0.5 * float(np.dot(r, r))
        return cost, j.T @ r, j.T @ j
    total = 0.0
    weights = np.empty_like(r)
    for i in range(r.shape[0]):
        rho, w = loss.evaluate(float(r[i] * r[i]))
        total += rho
        weights[i] = w
    jw = j * weights[:, None]
    return 0.5 * total, jw.T @ r, jw.T @ j


def _weighted_cost(r: ArrayF64, loss: LossKernel) -> float:
    if isinstance(loss, L2Loss):
        return 0.5 * float(np.dot(r, r))
    return 0.5 * sum(loss.evaluate(float(ri * ri))[0] for ri in r)


def _solve_damped(h: ArrayF64, g: ArrayF64, damping: float) -> ArrayF64:
    diag = np.maximum(np.diag(h), 1.0)
    a = h + damping * np.diag(diag)
    try:
        return np.linalg.solve(a, -g)
    except np.linalg.LinAlgError:
        step, *_ = np.linalg.lstsq(a, -g, rcond=None)
        return step


def gauss_newton(
    residual_fn: Callable[[ArrayF64], Any],
    x0: Any,
    *,
    jacobian_fn: Callable[[ArrayF64], Any] | None = None,
    loss: LossKernel | None = None,
    max_iter: int = 50,
    tol: float = 1e-9,
    damping: float = 1e-12,
) -> OptimResult:
    """solve min 0.5 * rho(||r(x)||^2) using gauss-newton iterations."""
    kernel = loss if loss is not None else L2Loss()
    x = as_vector(x0, name="x0").copy()
    r = as_vector(residual_fn(x), name="residual")
    cost = _weighted_cost(r, kernel)
    grad_norm = float("inf")
    step_norm = float("inf")
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        if jacobian_fn is None:
            j = finite_diff_jacobian(residual_fn, x)
        else:
            j = as_matrix(jacobian_fn(x), rows=r.shape[0], cols=x.shape[0], name="jacobian")
        _, g, h = _weighted_cost_and_normal(r, j, kernel)
        grad_norm = float(np.linalg.norm(g))
        if grad_norm < tol:
            converged = True
            step_norm = 0.0
            break
        step = _solve_damped(h, g, damping)
        step_norm = float(np.linalg.norm(step))
        x = x + step
        r = as_vector(residual_fn(x), name="residual")
        cost = _weighted_cost(r, kernel)
        if step_norm < tol * (1.0 + float(np.linalg.norm(x))):
            converged = True
            break

    return OptimResult(
        x=x,
        cost=cost,
        iterations=it,
        converged=converged,
        grad_norm=grad_norm,
        step_norm=step_norm,
    )


def levenberg_marquardt(
    residual_fn: Callable[[ArrayF64], Any],
    x0: Any,
    *,
    jacobian_fn: Callable[[ArrayF64], Any] | None = None,
    loss: LossKernel | None = None,
    max_iter: int = 100,
    tol: float = 1e-9,
    lambda_init: float = 1e-3,
    lambda_min: float = 1e-12,
    lambda_max: float = 1e12,
) -> OptimResult:
    """solve min 0.5 * rho(||r(x)||^2) using adaptive levenberg-marquardt."""
    kernel = loss if loss is not None else L2Loss()
    x = as_vector(x0, name="x0").copy()

    def retract(pt: ArrayF64, delta: ArrayF64) -> ArrayF64:
        return pt + delta

    return levenberg_marquardt_manifold(
        residual_fn=residual_fn,
        x0=x,
        retract_fn=retract,
        tangent_dim=x.shape[0],
        jacobian_fn=jacobian_fn,
        loss=kernel,
        max_iter=max_iter,
        tol=tol,
        lambda_init=lambda_init,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
    )


def levenberg_marquardt_manifold(
    residual_fn: Callable[[TState], Any],
    x0: TState,
    retract_fn: Callable[[TState, ArrayF64], TState],
    tangent_dim: int,
    *,
    jacobian_fn: Callable[[TState], Any] | None = None,
    loss: LossKernel | None = None,
    max_iter: int = 100,
    tol: float = 1e-9,
    lambda_init: float = 1e-3,
    lambda_min: float = 1e-12,
    lambda_max: float = 1e12,
    fd_eps: float = 1e-6,
) -> OptimResult:
    """adaptive levenberg-marquardt solver on a smooth manifold via retraction."""
    kernel = loss if loss is not None else L2Loss()
    x = x0
    r = as_vector(residual_fn(x), name="residual")
    cost = _weighted_cost(r, kernel)
    lam = float(lambda_init)
    grad_norm = float("inf")
    step_norm = float("inf")
    converged = False

    def _compute_jacobian(curr: TState, m: int) -> ArrayF64:
        if jacobian_fn is not None:
            return as_matrix(jacobian_fn(curr), rows=m, cols=tangent_dim, name="jacobian")

        def local_residual(delta: ArrayF64) -> ArrayF64:
            return as_vector(residual_fn(retract_fn(curr, delta)), name="residual")

        return finite_diff_jacobian(local_residual, np.zeros(tangent_dim, dtype=np.float64), eps=fd_eps)

    it = 0
    for it in range(1, max_iter + 1):
        j = _compute_jacobian(x, r.shape[0])
        _, g, h = _weighted_cost_and_normal(r, j, kernel)
        grad_norm = float(np.linalg.norm(g))
        if grad_norm < tol:
            converged = True
            step_norm = 0.0
            break

        accepted = False
        while lam <= lambda_max:
            step = _solve_damped(h, g, lam)
            step_norm = float(np.linalg.norm(step))
            if step_norm < tol:
                x = retract_fn(x, step)
                r = as_vector(residual_fn(x), name="residual")
                cost = _weighted_cost(r, kernel)
                converged = True
                accepted = True
                break

            x_cand = retract_fn(x, step)
            r_cand = as_vector(residual_fn(x_cand), name="residual")
            cost_cand = _weighted_cost(r_cand, kernel)
            pred_reduction = -float(np.dot(g, step) + 0.5 * (step @ h @ step))
            if cost_cand < cost and pred_reduction >= 0.0:
                x = x_cand
                r = r_cand
                cost = cost_cand
                lam = max(lam * 0.3, lambda_min)
                accepted = True
                break
            lam *= 5.0

        if converged or not accepted:
            break

    return OptimResult(
        x=x,
        cost=cost,
        iterations=it,
        converged=converged,
        grad_norm=grad_norm,
        step_norm=step_norm,
    )
