"""core numerical constants, angle wrapping, matrix checks, and finite differences."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from kalma.core.exceptions import DimensionError, NumericalError
from kalma.core.types import ArrayF64, as_float64, as_matrix, as_vector

EPS: float = float(np.finfo(np.float64).eps)
SMALL_ANGLE: float = 1e-7
DEFAULT_ATOL: float = 1e-9
DEFAULT_RTOL: float = 1e-9

_TWO_PI: float = 2.0 * float(np.pi)


def wrap_to_pi(angle: float | np.floating[Any] | Any) -> float | ArrayF64:
    """wrap angle(s) in radians to (-pi, pi]."""
    is_scalar = np.ndim(angle) == 0
    arr = as_float64(angle, name="angle")
    wrapped = np.remainder(arr + np.pi, _TWO_PI) - np.pi
    wrapped = np.where(wrapped <= -np.pi, np.pi, wrapped)
    if is_scalar:
        return float(wrapped.item())
    return wrapped


def wrap_to_2pi(angle: float | np.floating[Any] | Any) -> float | ArrayF64:
    """wrap angle(s) in radians to [0, 2*pi)."""
    is_scalar = np.ndim(angle) == 0
    arr = as_float64(angle, name="angle")
    wrapped = np.remainder(arr, _TWO_PI)
    wrapped = np.where((wrapped >= _TWO_PI) | (wrapped == 0.0), 0.0, wrapped)
    if is_scalar:
        return float(wrapped.item())
    return wrapped


def skew(v: Any) -> ArrayF64:
    """map a 3-vector to its 3x3 skew-symmetric cross-product matrix."""
    vec = as_vector(v, dim=3, name="v")
    x, y, z = vec[0], vec[1], vec[2]
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def vee_skew(mat: Any, atol: float = DEFAULT_ATOL) -> ArrayF64:
    """extract the 3-vector from a 3x3 skew-symmetric matrix."""
    m = as_matrix(mat, rows=3, cols=3, name="mat")
    skew_err = np.max(np.abs(m + m.T))
    if skew_err > atol:
        raise NumericalError(f"matrix is not skew-symmetric within atol={atol} (max err={skew_err})")
    return np.array(
        [
            0.5 * (m[2, 1] - m[1, 2]),
            0.5 * (m[0, 2] - m[2, 0]),
            0.5 * (m[1, 0] - m[0, 1]),
        ],
        dtype=np.float64,
    )


def symmetrize(mat: Any) -> ArrayF64:
    """return 0.5 * (mat + mat.T) for a square matrix."""
    m = as_matrix(mat, square=True, name="mat")
    return 0.5 * (m + m.T)


def is_symmetric(mat: Any, atol: float = DEFAULT_ATOL) -> bool:
    """return true if mat is a finite square matrix symmetric within atol."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    return bool(np.allclose(arr, arr.T, rtol=0.0, atol=atol))


def is_orthogonal(mat: Any, atol: float = DEFAULT_ATOL) -> bool:
    """return true if mat is a finite square matrix satisfying mat.T @ mat = i."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    eye = np.eye(arr.shape[0], dtype=np.float64)
    return bool(np.allclose(arr.T @ arr, eye, rtol=0.0, atol=atol))


def is_rotation_matrix(rot: Any, atol: float = DEFAULT_ATOL) -> bool:
    """return true if rot belongs to so(2) or so(3) within atol."""
    arr = np.asarray(rot, dtype=np.float64)
    if arr.ndim != 2 or arr.shape not in ((2, 2), (3, 3)):
        return False
    if not is_orthogonal(arr, atol=atol):
        return False
    return bool(abs(float(np.linalg.det(arr)) - 1.0) <= atol)


def is_spd(mat: Any, atol: float = 1e-12) -> bool:
    """return true if mat is symmetric within atol and positive definite."""
    arr = np.asarray(mat, dtype=np.float64)
    if not is_symmetric(arr, atol=atol):
        return False
    try:
        np.linalg.cholesky(0.5 * (arr + arr.T))
    except np.linalg.LinAlgError:
        return False
    return True


def project_to_so(mat: Any) -> ArrayF64:
    """project a 2x2 or 3x3 matrix to the nearest rotation matrix in frobenius norm."""
    m = as_matrix(mat, square=True, name="mat")
    if m.shape not in ((2, 2), (3, 3)):
        raise DimensionError(f"project_to_so supports 2x2 or 3x3 matrices, got {m.shape}")
    u, _, vt = np.linalg.svd(m)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return np.ascontiguousarray(rot, dtype=np.float64)


def project_to_spd(mat: Any, min_eig: float = 1e-12) -> ArrayF64:
    """symmetrize a square matrix and clamp its eigenvalues to at least min_eig."""
    if min_eig <= 0.0 or not np.isfinite(min_eig):
        raise NumericalError(f"min_eig must be positive and finite, got {min_eig}")
    sym = symmetrize(mat)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clamped = np.maximum(eigvals, min_eig)
    projected = (eigvecs * clamped) @ eigvecs.T
    return symmetrize(projected)


def finite_diff_jacobian(
    func: Callable[[ArrayF64], Any],
    x: Any,
    eps: float = 1e-6,
) -> ArrayF64:
    """compute central finite-difference jacobian (m, n) for func: r^n -> r^m."""
    if eps <= 0.0 or not np.isfinite(eps):
        raise NumericalError(f"eps must be positive and finite, got {eps}")
    x0 = as_vector(x, name="x")
    n = x0.shape[0]

    def _eval(pt: ArrayF64) -> ArrayF64:
        val = as_float64(func(pt), name="func(x)")
        if val.ndim == 0:
            return val.reshape(1)
        if val.ndim == 1:
            return val
        raise DimensionError(f"func(x) must be scalar or 1d, got shape {val.shape}")

    y0 = _eval(x0)
    m = y0.shape[0]
    jac = np.empty((m, n), dtype=np.float64)
    inv_2eps = 0.5 / eps

    for i in range(n):
        step = np.zeros(n, dtype=np.float64)
        step[i] = eps
        y_plus = _eval(x0 + step)
        y_minus = _eval(x0 - step)
        if y_plus.shape[0] != m or y_minus.shape[0] != m:
            raise DimensionError("func(x) output dimension changed during finite differences")
        jac[:, i] = (y_plus - y_minus) * inv_2eps

    return jac
