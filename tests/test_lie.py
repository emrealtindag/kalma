"""unit tests for kalma.lie."""

import numpy as np
import pytest

from kalma.core import finite_diff_jacobian, is_rotation_matrix, is_spd
from kalma.lie import SE2, SE3, SO2, SO3, UnitQuaternion


def test_so2_group_and_exp_log(rng: np.random.Generator) -> None:
    eye = SO2.identity()
    assert is_rotation_matrix(eye.as_matrix())
    assert np.isclose(eye.log(), 0.0, atol=1e-15)

    for theta in [-np.pi, -1.2, -1e-10, 0.0, 1e-10, 0.7, np.pi]:
        r = SO2.exp(theta)
        assert is_rotation_matrix(r.as_matrix(), atol=1e-13)
        assert np.allclose(SO2.exp(r.log()).as_matrix(), r.as_matrix(), atol=1e-13)
        assert np.allclose((r @ r.inverse()).as_matrix(), np.eye(2), atol=1e-13)
        assert np.isclose(SO2.vee(SO2.hat(theta)), theta, atol=1e-15)

    a = SO2.exp(0.4)
    b = SO2.exp(-0.9)
    assert np.allclose(a.slerp(b, 0.0).as_matrix(), a.as_matrix(), atol=1e-13)
    assert np.allclose(a.slerp(b, 1.0).as_matrix(), b.as_matrix(), atol=1e-13)
    assert np.allclose(a.boxplus(b.boxminus(a)).as_matrix(), b.as_matrix(), atol=1e-13)

    pts = rng.standard_normal((2, 5))
    assert np.allclose(a @ pts, a.as_matrix() @ pts, atol=1e-14)


def test_se2_exp_log_adjoint(rng: np.random.Generator) -> None:
    for theta in [0.0, 1e-12, 1e-8, 0.5, -1.7, np.pi - 1e-5, np.pi]:
        xi = np.array([1.2, -0.7, theta])
        t = SE2.exp(xi)
        assert np.allclose(SE2.exp(t.log()).as_matrix(), t.as_matrix(), atol=1e-11)
        assert np.allclose((t @ t.inverse()).as_matrix(), np.eye(3), atol=1e-12)
        assert np.allclose(SE2.vee(SE2.hat(xi)), xi, atol=1e-14)

        zeta = rng.standard_normal(3)
        lhs = SE2.hat(t.adjoint() @ zeta)
        rhs = t.as_matrix() @ SE2.hat(zeta) @ t.inverse().as_matrix()
        assert np.allclose(lhs, rhs, atol=1e-12)

    t1 = SE2.from_xy_theta(1.0, 2.0, 0.3)
    t2 = SE2.from_xy_theta(-0.5, 1.5, -1.1)
    assert np.allclose(t1.boxplus(t2.boxminus(t1)).as_matrix(), t2.as_matrix(), atol=1e-12)
    cov = np.diag([0.1, 0.2, 0.05])
    assert is_spd(t1.transform_covariance(cov))


def test_quaternion_and_so3_consistency(rng: np.random.Generator) -> None:
    for _ in range(25):
        phi = rng.standard_normal(3)
        phi *= rng.uniform(0.0, np.pi * 0.99) / max(np.linalg.norm(phi), 1e-12)
        q = UnitQuaternion.from_rotvec(phi)
        r = SO3.exp(phi)
        assert np.allclose(q.to_so3().as_matrix(), r.as_matrix(), atol=1e-12)
        assert np.allclose(r.to_quaternion().to_so3().as_matrix(), r.as_matrix(), atol=1e-12)

        v = rng.standard_normal(3)
        assert np.allclose(q @ v, r @ v, atol=1e-12)

        roll, pitch, yaw = r.to_euler_zyx()
        if abs(pitch) < 1.4:
            r2 = SO3.from_euler_zyx(roll, pitch, yaw)
            assert np.allclose(r2.as_matrix(), r.as_matrix(), atol=1e-11)

    q_a = UnitQuaternion.from_axis_angle([0, 0, 1], 0.2)
    q_b = UnitQuaternion.from_wxyz(-UnitQuaternion.from_axis_angle([0, 0, 1], 0.6).wxyz)
    q_mid = q_a.slerp(q_b, 0.5)
    assert np.allclose(
        q_mid.to_so3().as_matrix(),
        SO3.from_axis_angle([0, 0, 1], 0.4).as_matrix(),
        atol=1e-12,
    )


def test_so3_exp_log_edge_angles(rng: np.random.Generator) -> None:
    axes = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        rng.standard_normal(3),
    ]
    angles = [0.0, 1e-12, 1e-8, 1e-5, 0.8, np.pi - 1e-5, np.pi]
    for axis in axes:
        u = axis / np.linalg.norm(axis)
        for angle in angles:
            phi = angle * u
            r = SO3.exp(phi)
            assert is_rotation_matrix(r.as_matrix(), atol=1e-12)
            assert np.allclose(SO3.exp(r.log()).as_matrix(), r.as_matrix(), atol=1e-11)
            assert np.allclose((r @ r.inverse()).as_matrix(), np.eye(3), atol=1e-12)


def test_so3_adjoint_and_jacobians(rng: np.random.Generator) -> None:
    test_phis = [
        np.zeros(3),
        1e-9 * np.array([1.0, -2.0, 0.5]),
        np.array([0.3, -0.5, 0.7]),
        np.array([1.2, -0.4, 0.9]),
    ]
    for phi in test_phis:
        r = SO3.exp(phi)
        xi = rng.standard_normal(3)
        assert np.allclose(
            SO3.hat(r.adjoint() @ xi),
            r.as_matrix() @ SO3.hat(xi) @ r.inverse().as_matrix(),
            atol=1e-12,
        )

        jl = SO3.left_jacobian(phi)
        jl_inv = SO3.left_jacobian_inv(phi)
        jr = SO3.right_jacobian(phi)
        jr_inv = SO3.right_jacobian_inv(phi)
        assert np.allclose(jl @ jl_inv, np.eye(3), atol=1e-11)
        assert np.allclose(jr @ jr_inv, np.eye(3), atol=1e-11)

        def f_left(d: np.ndarray, p: np.ndarray = phi) -> np.ndarray:
            return (SO3.exp(p + d) @ SO3.exp(p).inverse()).log()

        def f_right(d: np.ndarray, p: np.ndarray = phi) -> np.ndarray:
            return (SO3.exp(p).inverse() @ SO3.exp(p + d)).log()

        j_left_num = finite_diff_jacobian(f_left, np.zeros(3), eps=1e-6)
        j_right_num = finite_diff_jacobian(f_right, np.zeros(3), eps=1e-6)
        assert np.allclose(jl, j_left_num, atol=1e-6)
        assert np.allclose(jr, j_right_num, atol=1e-6)


def test_se3_exp_log_adjoint_and_jacobians(rng: np.random.Generator) -> None:
    test_xis = [
        np.zeros(6),
        np.array([1.0, -2.0, 0.5, 1e-9, -1e-9, 0.5e-9]),
        np.array([0.5, -1.2, 2.0, 0.3, -0.4, 0.8]),
        np.array([-0.8, 0.4, 1.1, 1.1, 0.2, -0.7]),
        np.array([1.0, 0.5, -0.3, np.pi - 1e-5, 0.0, 0.0]),
        np.array([1.0, 0.5, -0.3, 0.0, np.pi, 0.0]),
    ]
    for xi in test_xis:
        t = SE3.exp(xi)
        assert np.allclose(SE3.exp(t.log()).as_matrix(), t.as_matrix(), atol=1e-10)
        assert np.allclose((t @ t.inverse()).as_matrix(), np.eye(4), atol=1e-12)
        assert np.allclose(SE3.vee(SE3.hat(xi)), xi, atol=1e-14)

        zeta = rng.standard_normal(6)
        assert np.allclose(
            SE3.hat(t.adjoint() @ zeta),
            t.as_matrix() @ SE3.hat(zeta) @ t.inverse().as_matrix(),
            atol=1e-11,
        )

    for xi in test_xis[:4]:
        jl = SE3.left_jacobian(xi)
        jl_inv = SE3.left_jacobian_inv(xi)
        jr = SE3.right_jacobian(xi)
        jr_inv = SE3.right_jacobian_inv(xi)
        assert np.allclose(jl @ jl_inv, np.eye(6), atol=1e-11)
        assert np.allclose(jr @ jr_inv, np.eye(6), atol=1e-11)

        def f_left(d: np.ndarray, x: np.ndarray = xi) -> np.ndarray:
            return (SE3.exp(x + d) @ SE3.exp(x).inverse()).log()

        def f_right(d: np.ndarray, x: np.ndarray = xi) -> np.ndarray:
            return (SE3.exp(x).inverse() @ SE3.exp(x + d)).log()

        j_left_num = finite_diff_jacobian(f_left, np.zeros(6), eps=1e-6)
        j_right_num = finite_diff_jacobian(f_right, np.zeros(6), eps=1e-6)
        assert np.allclose(jl, j_left_num, atol=1e-5)
        assert np.allclose(jr, j_right_num, atol=1e-5)


def test_se3_box_ops_slerp_and_cov() -> None:
    t1 = SE3.from_rt(SO3.from_euler_zyx(0.1, -0.2, 0.5), [1.0, 2.0, -3.0])
    t2 = SE3.from_rt(SO3.from_euler_zyx(-0.3, 0.4, 1.2), [-1.0, 0.5, 2.0])
    assert np.allclose(t1.boxplus(t2.boxminus(t1)).as_matrix(), t2.as_matrix(), atol=1e-11)
    assert np.allclose(t1.slerp(t2, 0.0).as_matrix(), t1.as_matrix(), atol=1e-12)
    assert np.allclose(t1.slerp(t2, 1.0).as_matrix(), t2.as_matrix(), atol=1e-12)
    cov = np.diag([0.1, 0.2, 0.3, 0.01, 0.02, 0.03])
    assert is_spd(t1.transform_covariance(cov))
