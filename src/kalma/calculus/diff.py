"""numerical differentiation: central differences, jacobian, and hessian."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from kalma.core.numerics import finite_diff_jacobian, symmetrize
from kalma.core.types import ArrayF64, as_vector


def central_diff(func: Callable[[float], float], x: float, eps: float = 1e-6) -> float:
    """scalar central finite difference derivative."""
    return float((func(x + eps) - func(x - eps)) / (2.0 * eps))


def jacobian(func: Callable[[ArrayF64], Any], x: Any, eps: float = 1e-6) -> ArrayF64:
    """central finite-difference jacobian matrix."""
    return finite_diff_jacobian(func, x, eps=eps)


def hessian(func: Callable[[ArrayF64], float], x: Any, eps: float = 1e-5) -> ArrayF64:
    """central finite-difference hessian matrix for scalar func: r^n -> r."""
    x0 = as_vector(x, name="x")
    n = x0.shape[0]
    f0 = float(func(x0))
    h_mat = np.zeros((n, n), dtype=np.float64)
    inv_h2 = 1.0 / (eps * eps)

    for i in range(n):
        ei = np.zeros(n, dtype=np.float64)
        ei[i] = eps
        h_mat[i, i] = (float(func(x0 + ei)) - 2.0 * f0 + float(func(x0 - ei))) * inv_h2
        for j in range(i + 1, n):
            ej = np.zeros(n, dtype=np.float64)
            ej[j] = eps
            val = (
                float(func(x0 + ei + ej))
                - float(func(x0 + ei - ej))
                - float(func(x0 - ei + ej))
                + float(func(x0 - ei - ej))
            ) * (0.25 * inv_h2)
            h_mat[i, j] = val
            h_mat[j, i] = val

    return symmetrize(h_mat)
