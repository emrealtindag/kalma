"""dense horn-schunck optical flow."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_matrix
from kalma.vision.filters import convolve2d


def horn_schunck(
    img1: Any,
    img2: Any,
    *,
    alpha: float = 1.0,
    num_iter: int = 100,
) -> tuple[ArrayF64, ArrayF64]:
    """compute dense (flow_row, flow_col) optical flow via horn-schunck iteration."""
    if alpha <= 0.0 or not np.isfinite(alpha):
        raise NumericalError(f"alpha must be positive and finite, got {alpha}")
    if num_iter < 1:
        raise ValueError("num_iter must be >= 1")

    i1 = as_matrix(img1, name="img1")
    i2 = as_matrix(img2, rows=i1.shape[0], cols=i1.shape[1], name="img2")

    # kernels are flipped inside convolve2d so negated weights yield forward differences
    kx = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 1.0, -1.0]], dtype=np.float64) * 0.25
    ky = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, -1.0, -1.0]], dtype=np.float64) * 0.25
    avg_kernel = np.array(
        [
            [1.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0],
            [1.0 / 6.0, 0.0, 1.0 / 6.0],
            [1.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0],
        ],
        dtype=np.float64,
    )

    ix = 0.5 * (convolve2d(i1, kx) + convolve2d(i2, kx))
    iy = 0.5 * (convolve2d(i1, ky) + convolve2d(i2, ky))
    it = i2 - i1
    denom = alpha * alpha + ix * ix + iy * iy

    u = np.zeros_like(i1)  # col flow
    v = np.zeros_like(i1)  # row flow
    for _ in range(num_iter):
        u_avg = convolve2d(u, avg_kernel)
        v_avg = convolve2d(v, avg_kernel)
        term = (ix * u_avg + iy * v_avg + it) / denom
        u = u_avg - ix * term
        v = v_avg - iy * term

    return v, u
