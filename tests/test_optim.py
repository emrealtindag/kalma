"""unit tests for kalma.optim."""

import numpy as np

from kalma.lie import SE3, SO3
from kalma.optim import (
    CauchyLoss,
    HuberLoss,
    L2Loss,
    gauss_newton,
    levenberg_marquardt,
    levenberg_marquardt_manifold,
)


def _rosenbrock(x: np.ndarray) -> np.ndarray:
    return np.array([1.0 - x[0], 10.0 * (x[1] - x[0] ** 2)])


def _rosenbrock_jac(x: np.ndarray) -> np.ndarray:
    return np.array([[-1.0, 0.0], [-20.0 * x[0], 10.0]])


def test_gn_and_lm_solve_rosenbrock() -> None:
    x0 = np.array([-1.2, 1.0])
    res_gn = gauss_newton(_rosenbrock, x0, jacobian_fn=_rosenbrock_jac)
    assert res_gn.converged
    assert np.allclose(res_gn.x, [1.0, 1.0], atol=1e-8)
    assert res_gn.cost < 1e-12

    res_lm = levenberg_marquardt(_rosenbrock, x0)
    assert res_lm.converged
    assert np.allclose(res_lm.x, [1.0, 1.0], atol=1e-8)
    assert res_lm.cost < 1e-12


def test_robust_losses_suppress_outliers(rng: np.random.Generator) -> None:
    x_data = np.linspace(-2.0, 2.0, 30)
    true_params = np.array([2.5, -1.0])
    y_data = true_params[0] * x_data + true_params[1] + 0.02 * rng.standard_normal(30)
    # inject severe outliers
    y_data[3] += 25.0
    y_data[17] -= 30.0

    def residual(p: np.ndarray) -> np.ndarray:
        return (p[0] * x_data + p[1]) - y_data

    res_l2 = levenberg_marquardt(residual, np.zeros(2), loss=L2Loss())
    res_huber = levenberg_marquardt(residual, np.zeros(2), loss=HuberLoss(delta=0.5))
    res_cauchy = levenberg_marquardt(residual, np.zeros(2), loss=CauchyLoss(scale=0.5))

    err_l2 = float(np.linalg.norm(res_l2.x - true_params))
    err_huber = float(np.linalg.norm(res_huber.x - true_params))
    err_cauchy = float(np.linalg.norm(res_cauchy.x - true_params))

    assert err_l2 > 1.0
    assert err_huber < 0.25
    assert err_cauchy < 0.05
    assert err_cauchy < err_huber < err_l2

    rho_h, w_h = HuberLoss(1.0).evaluate(100.0)
    assert np.isclose(w_h, 0.1) and np.isclose(rho_h, 19.0)
    rho_c, w_c = CauchyLoss(1.0).evaluate(99.0)
    assert np.isclose(w_c, 0.01) and np.isclose(rho_c, np.log(100.0))


def test_manifold_lm_frechet_mean_so3_and_se3() -> None:
    r_true = SO3.from_euler_zyx(0.3, -0.4, 0.9)
    offsets = [
        np.array([0.2, 0.0, 0.0]),
        np.array([-0.2, 0.0, 0.0]),
        np.array([0.0, 0.15, 0.0]),
        np.array([0.0, -0.15, 0.0]),
    ]
    samples = [r_true @ SO3.exp(d) for d in offsets]

    def r_res(rot: SO3) -> np.ndarray:
        return np.concatenate([(s.inverse() @ rot).log() for s in samples])

    res_so3 = levenberg_marquardt_manifold(
        r_res,
        SO3.identity(),
        retract_fn=lambda r, d: r.boxplus(d),
        tangent_dim=3,
    )
    assert res_so3.converged
    assert np.linalg.norm(res_so3.x.boxminus(r_true)) < 1e-8

    t_true = SE3.from_rt(r_true, [1.5, -2.0, 0.7])
    t_offsets = [
        np.array([0.3, -0.1, 0.2, 0.1, 0.0, 0.0]),
        np.array([-0.3, 0.1, -0.2, -0.1, 0.0, 0.0]),
        np.array([0.0, 0.2, -0.1, 0.0, 0.1, 0.0]),
        np.array([0.0, -0.2, 0.1, 0.0, -0.1, 0.0]),
    ]
    t_samples = [t_true @ SE3.exp(d) for d in t_offsets]

    def t_res(pose: SE3) -> np.ndarray:
        return np.concatenate([(s.inverse() @ pose).log() for s in t_samples])

    res_se3 = levenberg_marquardt_manifold(
        t_res,
        SE3.identity(),
        retract_fn=lambda t, d: t.boxplus(d),
        tangent_dim=6,
    )
    assert res_se3.converged
    assert res_se3.grad_norm < 1e-8
    cost_at_ref = 0.5 * float(np.dot(t_res(t_true), t_res(t_true)))
    assert res_se3.cost < cost_at_ref
    assert np.linalg.norm(res_se3.x.boxminus(t_true)) < 1e-2

    # with pure translations or pure rotations, t_true is the exact frechet mean
    t_sym_offsets = [
        np.array([0.3, -0.1, 0.2, 0.0, 0.0, 0.0]),
        np.array([-0.3, 0.1, -0.2, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.2, -0.1, 0.0, 0.0, 0.0]),
        np.array([0.0, -0.2, 0.1, 0.0, 0.0, 0.0]),
    ]
    t_sym_samples = [t_true @ SE3.exp(d) for d in t_sym_offsets]
    res_sym = levenberg_marquardt_manifold(
        lambda pose: np.concatenate([(s.inverse() @ pose).log() for s in t_sym_samples]),
        SE3.identity(),
        retract_fn=lambda t, d: t.boxplus(d),
        tangent_dim=6,
    )
    assert res_sym.converged
    assert np.linalg.norm(res_sym.x.boxminus(t_true)) < 1e-8
