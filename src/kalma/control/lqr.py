"""state-space controllability/observability and pure-numpy care/dare/lqr solvers."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import ConvergenceError
from kalma.core.numerics import symmetrize
from kalma.core.types import ArrayF64, as_matrix


def controllability_matrix(a_mat: Any, b_mat: Any) -> ArrayF64:
    """build kalman controllability matrix [b, ab, ..., a^{n-1}b]."""
    a = as_matrix(a_mat, square=True, name="A")
    n = a.shape[0]
    b = as_matrix(b_mat, rows=n, name="B")
    blocks = [b]
    curr = b
    for _ in range(1, n):
        curr = a @ curr
        blocks.append(curr)
    return np.hstack(blocks)


def is_controllable(a_mat: Any, b_mat: Any, tol: float = 1e-9) -> bool:
    """return true if (a, b) has full row rank controllability matrix."""
    ctrl = controllability_matrix(a_mat, b_mat)
    return bool(np.linalg.matrix_rank(ctrl, tol=tol) == ctrl.shape[0])


def observability_matrix(a_mat: Any, c_mat: Any) -> ArrayF64:
    """build kalman observability matrix [c; ca; ...; ca^{n-1}]."""
    a = as_matrix(a_mat, square=True, name="A")
    n = a.shape[0]
    c = as_matrix(c_mat, cols=n, name="C")
    blocks = [c]
    curr = c
    for _ in range(1, n):
        curr = curr @ a
        blocks.append(curr)
    return np.vstack(blocks)


def is_observable(a_mat: Any, c_mat: Any, tol: float = 1e-9) -> bool:
    """return true if (a, c) has full column rank observability matrix."""
    obs = observability_matrix(a_mat, c_mat)
    return bool(np.linalg.matrix_rank(obs, tol=tol) == obs.shape[1])


def solve_dare(
    a_mat: Any,
    b_mat: Any,
    q_mat: Any,
    r_mat: Any,
    *,
    max_iter: int = 2000,
    tol: float = 1e-13,
) -> tuple[ArrayF64, ArrayF64]:
    """solve discrete-time algebraic riccati equation via fixed-point iteration."""
    a = as_matrix(a_mat, square=True, name="A")
    n = a.shape[0]
    b = as_matrix(b_mat, rows=n, name="B")
    m = b.shape[1]
    q = symmetrize(as_matrix(q_mat, rows=n, cols=n, name="Q"))
    r = symmetrize(as_matrix(r_mat, rows=m, cols=m, name="R"))

    p = q.copy()
    for _ in range(max_iter):
        bt_p = b.T @ p
        gain = np.linalg.solve(r + bt_p @ b, bt_p @ a)
        p_next = symmetrize(a.T @ p @ a - a.T @ p @ b @ gain + q)
        denom = max(float(np.linalg.norm(p_next, ord="fro")), 1.0)
        if float(np.linalg.norm(p_next - p, ord="fro")) / denom < tol:
            bt_p = b.T @ p_next
            k = np.linalg.solve(r + bt_p @ b, bt_p @ a)
            return p_next, k
        p = p_next

    raise ConvergenceError(f"solve_dare did not converge in {max_iter} iterations")


def solve_care(
    a_mat: Any,
    b_mat: Any,
    q_mat: Any,
    r_mat: Any,
    *,
    max_iter: int = 100,
    tol: float = 1e-11,
) -> tuple[ArrayF64, ArrayF64]:
    """solve continuous-time algebraic riccati equation via hamiltonian matrix sign."""
    a = as_matrix(a_mat, square=True, name="A")
    n = a.shape[0]
    b = as_matrix(b_mat, rows=n, name="B")
    m = b.shape[1]
    q = symmetrize(as_matrix(q_mat, rows=n, cols=n, name="Q"))
    r = symmetrize(as_matrix(r_mat, rows=m, cols=m, name="R"))

    s_mat = b @ np.linalg.solve(r, b.T)
    z = np.block([[a, -s_mat], [-q, -a.T]])

    converged = False
    for _ in range(max_iter):
        z_inv = np.linalg.inv(z)
        sign, logdet = np.linalg.slogdet(z)
        if sign != 0.0 and np.isfinite(logdet):
            gamma = float(np.exp(-logdet / (2.0 * n)))
            gamma = float(np.clip(gamma, 1e-4, 1e4))
        else:
            gamma = 1.0
        z_next = 0.5 * (gamma * z + z_inv / gamma)
        denom = max(float(np.linalg.norm(z_next, ord="fro")), 1.0)
        if float(np.linalg.norm(z_next - z, ord="fro")) / denom < tol:
            z = z_next
            converged = True
            break
        z = z_next

    if not converged:
        raise ConvergenceError(f"solve_care matrix sign iteration did not converge in {max_iter} iterations")

    eye_n = np.eye(n, dtype=np.float64)
    w11, w12 = z[:n, :n], z[:n, n:]
    w21, w22 = z[n:, :n], z[n:, n:]
    lhs = np.vstack([w12, w22 + eye_n])
    rhs = -np.vstack([w11 + eye_n, w21])
    p, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    p = symmetrize(p)
    k = np.linalg.solve(r, b.T @ p)
    return p, k


def lqr(a_mat: Any, b_mat: Any, q_mat: Any, r_mat: Any) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
    """compute continuous-time lqr gain k such that u = -k x minimizes integral cost."""
    a = as_matrix(a_mat, square=True, name="A")
    b = as_matrix(b_mat, rows=a.shape[0], name="B")
    p, k = solve_care(a, b, q_mat, r_mat)
    eigs = np.linalg.eigvals(a - b @ k)
    return k, p, eigs


def dlqr(a_mat: Any, b_mat: Any, q_mat: Any, r_mat: Any) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
    """compute discrete-time lqr gain k such that u = -k x minimizes summed cost."""
    a = as_matrix(a_mat, square=True, name="A")
    b = as_matrix(b_mat, rows=a.shape[0], name="B")
    p, k = solve_dare(a, b, q_mat, r_mat)
    eigs = np.linalg.eigvals(a - b @ k)
    return k, p, eigs
