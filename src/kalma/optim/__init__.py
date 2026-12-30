"""nonlinear least-squares optimization on euclidean spaces and lie manifolds."""

from kalma.optim.losses import CauchyLoss, HuberLoss, L2Loss, LossKernel
from kalma.optim.solvers import (
    OptimResult,
    gauss_newton,
    levenberg_marquardt,
    levenberg_marquardt_manifold,
)

__all__ = [
    "CauchyLoss",
    "HuberLoss",
    "L2Loss",
    "LossKernel",
    "OptimResult",
    "gauss_newton",
    "levenberg_marquardt",
    "levenberg_marquardt_manifold",
]
