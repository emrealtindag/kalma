"""reference linear algebra implementations (kept separate from numpy production path)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from kalma.core.exceptions import ConvergenceError, NumericalError
from kalma.core.types import ArrayF64, as_matrix


def svd_jacobi(
    a_mat: Any,
    *,
    max_sweeps: int = 100,
    tol: float = 1e-14,
) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
    """thin svd via one-sided jacobi rotations (avoids squaring condition number)."""
    a = as_matrix(a_mat, name="A")
    m, n = a.shape
    if m < n:
        u_t, s, vt_t = svd_jacobi(a.T, max_sweeps=max_sweeps, tol=tol)
        return vt_t.T, s, u_t.T

    w = a.copy()
    v = np.eye(n, dtype=np.float64)
    converged = False

    for _ in range(max_sweeps):
        max_cos = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                wp = w[:, p]
                wq = w[:, q]
                alpha = float(np.dot(wp, wp))
                beta = float(np.dot(wq, wq))
                gamma = float(np.dot(wp, wq))
                if alpha == 0.0 or beta == 0.0:
                    continue
                cos_ang = abs(gamma) / math.sqrt(alpha * beta)
                max_cos = max(max_cos, cos_ang)
                if cos_ang <= tol:
                    continue

                tau = (beta - alpha) / (2.0 * gamma)
                sign = 1.0 if tau >= 0.0 else -1.0
                t = sign / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s_rot = t * c

                w_p_new = c * wp - s_rot * wq
                w_q_new = s_rot * wp + c * wq
                w[:, p] = w_p_new
                w[:, q] = w_q_new

                vp = v[:, p].copy()
                vq = v[:, q].copy()
                v[:, p] = c * vp - s_rot * vq
                v[:, q] = s_rot * vp + c * vq

        if max_cos <= tol:
            converged = True
            break

    if not converged:
        raise ConvergenceError(f"svd_jacobi did not converge in {max_sweeps} sweeps")

    s_vals = np.linalg.norm(w, axis=0)
    order = np.argsort(s_vals)[::-1]
    s_sorted = s_vals[order]
    v_sorted = v[:, order]
    u_sorted = np.zeros((m, n), dtype=np.float64)
    for j in range(n):
        if s_sorted[j] > 1e-15:
            u_sorted[:, j] = w[:, order[j]] / s_sorted[j]
        else:
            # orthogonalize arbitrary basis vector for zero singular value columns
            for e_idx in range(m):
                cand = np.zeros(m, dtype=np.float64)
                cand[e_idx] = 1.0
                for prev in range(j):
                    cand -= float(np.dot(cand, u_sorted[:, prev])) * u_sorted[:, prev]
                cn = float(np.linalg.norm(cand))
                if cn > 1e-10:
                    u_sorted[:, j] = cand / cn
                    break

    return u_sorted, s_sorted, v_sorted.T


def qr_householder(a_mat: Any) -> tuple[ArrayF64, ArrayF64]:
    """full qr factorization via householder reflections."""
    a = as_matrix(a_mat, name="A")
    m, n = a.shape
    q = np.eye(m, dtype=np.float64)
    r = a.copy()

    for k in range(min(m, n)):
        x = r[k:, k]
        norm_x = float(np.linalg.norm(x))
        if norm_x == 0.0:
            continue
        sign = 1.0 if x[0] >= 0.0 else -1.0
        v = x.copy()
        v[0] += sign * norm_x
        v_norm = float(np.linalg.norm(v))
        if v_norm == 0.0:
            continue
        v /= v_norm
        r[k:, k:] -= 2.0 * np.outer(v, v @ r[k:, k:])
        q[:, k:] -= 2.0 * np.outer(q[:, k:] @ v, v)

    return q, r


def lu_partial_pivot(a_mat: Any) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
    """lu factorization with partial pivoting: p @ a = l @ u."""
    a = as_matrix(a_mat, square=True, name="A")
    n = a.shape[0]
    u = a.copy()
    l = np.eye(n, dtype=np.float64)
    p = np.eye(n, dtype=np.float64)

    for k in range(n - 1):
        pivot = k + int(np.argmax(np.abs(u[k:, k])))
        if abs(u[pivot, k]) < 1e-15:
            raise NumericalError("matrix is singular or nearly singular")
        if pivot != k:
            u[[k, pivot], :] = u[[pivot, k], :]
            p[[k, pivot], :] = p[[pivot, k], :]
            if k > 0:
                l[[k, pivot], :k] = l[[pivot, k], :k]
        for i in range(k + 1, n):
            factor = u[i, k] / u[k, k]
            l[i, k] = factor
            u[i, k:] -= factor * u[k, k:]
    return p, l, u


def cholesky_ref(a_mat: Any) -> ArrayF64:
    """lower-triangular cholesky factorization a = l @ l.T for spd matrices."""
    a = as_matrix(a_mat, square=True, name="A")
    n = a.shape[0]
    l = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            acc = float(np.dot(l[i, :j], l[j, :j]))
            if i == j:
                val = a[i, i] - acc
                if val <= 0.0:
                    raise NumericalError("matrix is not positive definite")
                l[i, j] = math.sqrt(val)
            else:
                l[i, j] = (a[i, j] - acc) / l[j, j]
    return l


def _pade_coeffs(order: int = 6) -> list[float]:
    return [
        float(math.factorial(2 * order - k) * math.factorial(order))
        / float(math.factorial(2 * order) * math.factorial(order - k) * math.factorial(k))
        for k in range(order + 1)
    ]


_PADE6 = _pade_coeffs(6)


def expm_pade(a_mat: Any) -> ArrayF64:
    """matrix exponential via scaling-and-squaring with [6/6] pade approximant."""
    a = as_matrix(a_mat, square=True, name="A")
    n = a.shape[0]
    norm1 = float(np.linalg.norm(a, ord=1))
    s = max(0, int(math.ceil(math.log2(norm1 / 0.35)))) if norm1 > 0.35 else 0
    x = a / (2.0**s)

    eye = np.eye(n, dtype=np.float64)
    x2 = x @ x
    x4 = x2 @ x2
    x6 = x4 @ x2

    c = _PADE6
    u = x @ (c[1] * eye + c[3] * x2 + c[5] * x4)
    v = c[0] * eye + c[2] * x2 + c[4] * x4 + c[6] * x6
    out = np.linalg.solve(v - u, v + u)
    for _ in range(s):
        out = out @ out
    return out


def eckart_young_approx(a_mat: Any, rank: int) -> ArrayF64:
    """optimal rank-k approximation in frobenius and spectral norms."""
    a = as_matrix(a_mat, name="A")
    if rank < 1 or rank > min(a.shape):
        raise ValueError(f"rank must be in [1, {min(a.shape)}], got {rank}")
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vt[:rank, :]


def pca_svd(x_mat: Any, n_components: int) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
    """principal component analysis returning (components, explained_variance, mean)."""
    x = as_matrix(x_mat, name="X")
    if n_components < 1 or n_components > min(x.shape):
        raise ValueError(f"n_components must be in [1, {min(x.shape)}], got {n_components}")
    mean = np.mean(x, axis=0)
    centered = x - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    denom = max(x.shape[0] - 1, 1)
    explained_var = (s[:n_components] ** 2) / denom
    return vt[:n_components].copy(), explained_var, mean
