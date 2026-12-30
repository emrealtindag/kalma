"""robust m-estimator loss kernels for nonlinear least squares."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from kalma.core.exceptions import NumericalError


class LossKernel(ABC):
    """maps squared residual norm s = ||r||^2 to (rho(s), rho'(s))."""

    @abstractmethod
    def evaluate(self, sq_norm: float) -> tuple[float, float]:
        """return (loss_value, weight) where cost = 0.5 * rho(s) and weight = rho'(s)."""


class L2Loss(LossKernel):
    """standard quadratic loss rho(s) = s."""

    def evaluate(self, sq_norm: float) -> tuple[float, float]:
        return float(sq_norm), 1.0


class HuberLoss(LossKernel):
    """huber robust loss transitioning from quadratic to linear at delta."""

    def __init__(self, delta: float = 1.0) -> None:
        if delta <= 0.0 or not np.isfinite(delta):
            raise NumericalError(f"huber delta must be positive and finite, got {delta}")
        self.delta = float(delta)

    def evaluate(self, sq_norm: float) -> tuple[float, float]:
        s = max(float(sq_norm), 0.0)
        d = self.delta
        d2 = d * d
        if s <= d2:
            return s, 1.0
        r = float(np.sqrt(s))
        return 2.0 * d * r - d2, d / r


class CauchyLoss(LossKernel):
    """cauchy (lorentzian) loss rho(s) = c^2 * log(1 + s / c^2)."""

    def __init__(self, scale: float = 1.0) -> None:
        if scale <= 0.0 or not np.isfinite(scale):
            raise NumericalError(f"cauchy scale must be positive and finite, got {scale}")
        self.scale = float(scale)

    def evaluate(self, sq_norm: float) -> tuple[float, float]:
        s = max(float(sq_norm), 0.0)
        c2 = self.scale * self.scale
        ratio = s / c2
        rho = float(c2 * np.log1p(ratio))
        weight = 1.0 / (1.0 + ratio)
        return rho, weight
