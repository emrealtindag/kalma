"""unit tests for kalma.calculus."""

import numpy as np

from kalma.calculus import gauss_legendre, hessian, rk45_solve, rk4_solve, simpson


def test_hessian_matches_analytical() -> None:
    def f(x: np.ndarray) -> float:
        return float(x[0] ** 3 + 2.0 * x[0] * x[1] ** 2 - np.cos(x[1]))

    x0 = np.array([1.2, -0.7])
    h_num = hessian(f, x0, eps=1e-5)
    h_ana = np.array(
        [
            [6.0 * x0[0], 4.0 * x0[1]],
            [4.0 * x0[1], 4.0 * x0[0] + np.cos(x0[1])],
        ]
    )
    assert np.allclose(h_num, h_ana, atol=1e-4)


def test_quadrature_accuracy() -> None:
    exact = 1.0 - np.cos(np.pi)  # integral sin(x) from 0 to pi = 2
    assert abs(simpson(np.sin, 0.0, np.pi, n=200) - exact) < 1e-9
    assert abs(gauss_legendre(np.sin, 0.0, np.pi, order=12) - exact) < 1e-13


def test_rk4_fourth_order_convergence_and_rk45() -> None:
    def exp_ode(_: float, y: np.ndarray) -> np.ndarray:
        return y

    _, y1 = rk4_solve(exp_ode, [1.0], (0.0, 1.0), dt=0.1)
    _, y2 = rk4_solve(exp_ode, [1.0], (0.0, 1.0), dt=0.05)
    err1 = abs(float(y1[-1, 0]) - np.e)
    err2 = abs(float(y2[-1, 0]) - np.e)
    ratio = err1 / err2
    assert 14.0 < ratio < 18.0

    # harmonic oscillator y'' = -y
    def sho(_: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], -y[0]])

    t, ys = rk45_solve(sho, [1.0, 0.0], (0.0, 2.0 * np.pi), rtol=1e-9, atol=1e-11)
    assert np.isclose(t[-1], 2.0 * np.pi)
    assert np.allclose(ys[-1], [1.0, 0.0], atol=1e-7)
