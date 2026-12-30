"""closed-form control barrier function (cbf) quadratic-program safety filter."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_vector


def cbf_filter(
    u_nom: Any,
    h: float,
    lf_h: float,
    lg_h: Any,
    *,
    alpha: float = 1.0,
) -> ArrayF64:
    """project nominal input onto lf_h + lg_h @ u + alpha * h >= 0 in minimum norm."""
    u = as_vector(u_nom, name="u_nom")
    lg = as_vector(lg_h, dim=u.shape[0], name="lg_h")
    psi = float(lf_h) + float(np.dot(lg, u)) + float(alpha) * float(h)
    if psi >= 0.0:
        return u.copy()
    denom = float(np.dot(lg, lg))
    if denom <= 1e-18:
        return u.copy()
    return u - (psi / denom) * lg
