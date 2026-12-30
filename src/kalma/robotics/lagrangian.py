"""lagrangian manipulator matrices (m, c, g) and forward dynamics via rnea."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.numerics import symmetrize
from kalma.core.types import ArrayF64, as_vector
from kalma.robotics.dynamics import LinkInertia, rnea
from kalma.robotics.manipulator import SerialManipulator


def gravity_torques(
    manipulator: SerialManipulator,
    q: Any,
    link_inertias: list[LinkInertia],
    *,
    gravity: Any = (0.0, 0.0, -9.80665),
) -> ArrayF64:
    """gravity torque vector g(q)."""
    zeros = np.zeros(manipulator.n_joints, dtype=np.float64)
    return rnea(manipulator, q, zeros, zeros, link_inertias, gravity=gravity)


def coriolis_torques(
    manipulator: SerialManipulator,
    q: Any,
    qd: Any,
    link_inertias: list[LinkInertia],
) -> ArrayF64:
    """velocity-dependent coriolis and centrifugal torque vector c(q, qd) @ qd."""
    zeros = np.zeros(manipulator.n_joints, dtype=np.float64)
    return rnea(manipulator, q, qd, zeros, link_inertias, gravity=(0.0, 0.0, 0.0))


def mass_matrix(
    manipulator: SerialManipulator,
    q: Any,
    link_inertias: list[LinkInertia],
) -> ArrayF64:
    """joint-space inertia matrix m(q) computed columnwise via unit-acceleration rnea."""
    n = manipulator.n_joints
    zeros = np.zeros(n, dtype=np.float64)
    zero_g = (0.0, 0.0, 0.0)
    m_mat = np.empty((n, n), dtype=np.float64)
    for j in range(n):
        e_j = np.zeros(n, dtype=np.float64)
        e_j[j] = 1.0
        m_mat[:, j] = rnea(manipulator, q, zeros, e_j, link_inertias, gravity=zero_g)
    return symmetrize(m_mat)


def forward_dynamics(
    manipulator: SerialManipulator,
    q: Any,
    qd: Any,
    tau: Any,
    link_inertias: list[LinkInertia],
    *,
    gravity: Any = (0.0, 0.0, -9.80665),
) -> ArrayF64:
    """compute joint accelerations qdd = m(q)^{-1} (tau - c(q, qd) qd - g(q))."""
    n = manipulator.n_joints
    tau_vec = as_vector(tau, dim=n, name="tau")
    zeros = np.zeros(n, dtype=np.float64)
    bias = rnea(manipulator, q, qd, zeros, link_inertias, gravity=gravity)
    m_mat = mass_matrix(manipulator, q, link_inertias)
    return np.linalg.solve(m_mat, tau_vec - bias)
