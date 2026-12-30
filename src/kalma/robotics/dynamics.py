"""recursive newton-euler algorithm (rnea) for serial revolute manipulators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_matrix, as_vector
from kalma.robotics.manipulator import SerialManipulator


@dataclass(frozen=True)
class LinkInertia:
    """inertial properties of link i expressed in standard dh frame i."""

    mass: float
    com: ArrayF64
    inertia: ArrayF64

    def __post_init__(self) -> None:
        object.__setattr__(self, "com", as_vector(self.com, dim=3, name="com").copy())
        object.__setattr__(self, "inertia", as_matrix(self.inertia, rows=3, cols=3, name="inertia").copy())


def rnea(
    manipulator: SerialManipulator,
    q: Any,
    qd: Any,
    qdd: Any,
    link_inertias: list[LinkInertia],
    *,
    gravity: Any = (0.0, 0.0, -9.80665),
) -> ArrayF64:
    """compute joint torques tau for a revolute serial manipulator via rnea."""
    n = manipulator.n_joints
    if len(link_inertias) != n:
        raise ValueError(f"expected {n} LinkInertia entries, got {len(link_inertias)}")
    if any(link.joint_type != "revolute" for link in manipulator.links):
        raise ValueError("rnea currently supports revolute joints only")

    qv = as_vector(q, dim=n, name="q")
    qdv = as_vector(qd, dim=n, name="qd")
    qddv = as_vector(qdd, dim=n, name="qdd")
    g_vec = as_vector(gravity, dim=3, name="gravity")

    z_base = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    w_prev = np.zeros(3, dtype=np.float64)
    wd_prev = np.zeros(3, dtype=np.float64)
    a_prev = -g_vec  # fictitious upward base acceleration encodes gravity

    r_rel_list: list[ArrayF64] = []
    p_rel_list: list[ArrayF64] = []
    p_in_i_list: list[ArrayF64] = []
    z_in_i_list: list[ArrayF64] = []
    f_body_list: list[ArrayF64] = []
    n_body_list: list[ArrayF64] = []

    # forward kinematics and inertial wrench pass
    for i in range(n):
        t_rel = manipulator.links[i].transform(float(qv[i]))
        r_rel = t_rel.rotation.as_matrix()  # maps frame i -> frame i-1
        p_rel = t_rel.translation  # origin i relative to i-1, expressed in i-1
        rt = r_rel.T  # maps frame i-1 -> frame i

        z_i = rt @ z_base
        p_i = rt @ p_rel
        w_r = rt @ w_prev
        w_i = w_r + qdv[i] * z_i
        wd_i = rt @ wd_prev + qddv[i] * z_i + np.cross(w_r, qdv[i] * z_i)
        a_i = rt @ a_prev + np.cross(wd_i, p_i) + np.cross(w_i, np.cross(w_i, p_i))

        inert = link_inertias[i]
        a_ci = a_i + np.cross(wd_i, inert.com) + np.cross(w_i, np.cross(w_i, inert.com))
        f_body = inert.mass * a_ci
        n_body = inert.inertia @ wd_i + np.cross(w_i, inert.inertia @ w_i)

        r_rel_list.append(r_rel)
        p_rel_list.append(p_rel)
        p_in_i_list.append(p_i)
        z_in_i_list.append(z_i)
        f_body_list.append(f_body)
        n_body_list.append(n_body)

        w_prev, wd_prev, a_prev = w_i, wd_i, a_i

    # backward wrench accumulation pass
    tau = np.zeros(n, dtype=np.float64)
    f_next = np.zeros(3, dtype=np.float64)
    n_next = np.zeros(3, dtype=np.float64)

    for i in range(n - 1, -1, -1):
        inert = link_inertias[i]
        if i == n - 1:
            f_ext = np.zeros(3, dtype=np.float64)
            n_ext = np.zeros(3, dtype=np.float64)
            n_from_next = np.zeros(3, dtype=np.float64)
        else:
            r_i_next = r_rel_list[i + 1]
            p_i_next = p_rel_list[i + 1]
            f_ext = r_i_next @ f_next
            n_ext = r_i_next @ n_next
            n_from_next = n_ext + np.cross(p_i_next, f_ext)

        # wrench about frame i origin, then shifted to joint i origin (frame i-1)
        f_i = f_body_list[i] + f_ext
        n_i_origin = n_body_list[i] + np.cross(inert.com, f_body_list[i]) + n_from_next
        n_i_joint = n_i_origin + np.cross(p_in_i_list[i], f_i)
        tau[i] = float(np.dot(n_i_joint, z_in_i_list[i]))
        f_next, n_next = f_i, n_i_origin

    return tau
