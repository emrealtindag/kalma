"""unit tests for kalma.robotics."""

import numpy as np

from kalma.core import finite_diff_jacobian, is_spd
from kalma.robotics import (
    DHLink,
    LinkInertia,
    SerialManipulator,
    coriolis_torques,
    forward_dynamics,
    gravity_torques,
    mass_matrix,
    rnea,
)


def test_geometric_jacobian_matches_finite_diff() -> None:
    arm = SerialManipulator(
        [
            DHLink(a=0.0, alpha=0.5 * np.pi, d=0.4),
            DHLink(a=0.5, alpha=0.0, d=0.0),
            DHLink(a=0.4, alpha=0.0, d=0.0),
        ]
    )
    q = np.array([0.3, -0.5, 0.8])
    jac = arm.geometric_jacobian(q)

    t0 = arm.forward_kinematics(q)
    jv_num = finite_diff_jacobian(lambda qx: arm.forward_kinematics(qx).translation, q, eps=1e-6)
    jw_num = finite_diff_jacobian(
        lambda qx: (arm.forward_kinematics(qx).rotation @ t0.rotation.inverse()).log(),
        q,
        eps=1e-6,
    )
    assert np.allclose(jac[:3, :], jv_num, atol=1e-6)
    assert np.allclose(jac[3:, :], jw_num, atol=1e-6)


def test_inverse_kinematics_reaches_target() -> None:
    # 6-dof spherical-wrist manipulator
    arm = SerialManipulator(
        [
            DHLink(a=0.0, alpha=0.5 * np.pi, d=0.3),
            DHLink(a=0.5, alpha=0.0, d=0.0),
            DHLink(a=0.4, alpha=0.5 * np.pi, d=0.0),
            DHLink(a=0.0, alpha=-0.5 * np.pi, d=0.3),
            DHLink(a=0.0, alpha=0.5 * np.pi, d=0.0),
            DHLink(a=0.0, alpha=0.0, d=0.1),
        ]
    )
    q_target = np.array([0.4, 0.3, -0.6, 0.2, 0.5, -0.4])
    target_pose = arm.forward_kinematics(q_target)
    q_init = q_target + np.array([0.2, -0.15, 0.15, -0.1, 0.1, -0.1])

    q_sol, ok = arm.inverse_kinematics(target_pose, q_init=q_init, tol=1e-6)
    assert ok
    reached = arm.forward_kinematics(q_sol)
    assert np.linalg.norm(reached.translation - target_pose.translation) < 1e-5
    assert np.linalg.norm((reached.rotation @ target_pose.rotation.inverse()).log()) < 1e-5


def test_rnea_matches_analytical_2link_gravity() -> None:
    l1, l2 = 0.8, 0.6
    m1, m2 = 2.0, 1.5
    g = 9.80665
    arm = SerialManipulator([DHLink(a=l1, alpha=0.0, d=0.0), DHLink(a=l2, alpha=0.0, d=0.0)])
    inertias = [
        LinkInertia(mass=m1, com=[-0.5 * l1, 0.0, 0.0], inertia=np.diag([0.01, 0.05, 0.05])),
        LinkInertia(mass=m2, com=[-0.5 * l2, 0.0, 0.0], inertia=np.diag([0.01, 0.03, 0.03])),
    ]
    q = np.array([0.4, -0.7])
    tau = rnea(arm, q, np.zeros(2), np.zeros(2), inertias, gravity=[0.0, -g, 0.0])
    tau1_ana = m1 * g * 0.5 * l1 * np.cos(q[0]) + m2 * g * (l1 * np.cos(q[0]) + 0.5 * l2 * np.cos(q[0] + q[1]))
    tau2_ana = m2 * g * 0.5 * l2 * np.cos(q[0] + q[1])
    assert np.allclose(tau, [tau1_ana, tau2_ana], atol=1e-10)


def test_lagrangian_matrices_and_forward_inverse_consistency() -> None:
    l1, l2 = 0.8, 0.6
    arm = SerialManipulator([DHLink(a=l1, alpha=0.0, d=0.0), DHLink(a=l2, alpha=0.0, d=0.0)])
    inertias = [
        LinkInertia(mass=2.0, com=[-0.5 * l1, 0.0, 0.0], inertia=np.diag([0.01, 0.05, 0.05])),
        LinkInertia(mass=1.5, com=[-0.5 * l2, 0.0, 0.0], inertia=np.diag([0.01, 0.03, 0.03])),
    ]
    q = np.array([0.4, -0.7])
    qd = np.array([0.5, -0.9])
    tau = np.array([3.2, -1.1])
    grav = np.array([0.0, -9.80665, 0.0])

    m_mat = mass_matrix(arm, q, inertias)
    assert is_spd(m_mat)
    g_vec = gravity_torques(arm, q, inertias, gravity=grav)
    c_vec = coriolis_torques(arm, q, qd, inertias)
    qdd = forward_dynamics(arm, q, qd, tau, inertias, gravity=grav)

    assert np.allclose(m_mat @ qdd + c_vec + g_vec, tau, atol=1e-10)
    assert np.allclose(rnea(arm, q, qd, qdd, inertias, gravity=grav), tau, atol=1e-10)
