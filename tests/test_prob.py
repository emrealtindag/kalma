"""unit tests for kalma.prob."""

import numpy as np

from kalma.prob import MultivariateGaussian, unscented_transform


def test_multivariate_gaussian_ops(rng: np.random.Generator) -> None:
    mean = np.array([1.0, -2.0])
    cov = np.array([[2.0, 0.6], [0.6, 1.0]])
    g = MultivariateGaussian(mean, cov)

    assert np.isclose(g.mahalanobis(mean), 0.0, atol=1e-12)
    expected_peak = -0.5 * (2.0 * np.log(2.0 * np.pi) + np.log(np.linalg.det(cov)))
    assert np.isclose(g.log_pdf(mean), expected_peak, atol=1e-12)

    samples = g.sample(2000, rng=rng)
    assert np.allclose(np.mean(samples, axis=0), mean, atol=0.1)

    a = np.array([[1.0, 2.0], [-1.0, 0.5]])
    g_t = g.linear_transform(a, offset=[0.5, -0.5])
    assert np.allclose(g_t.mean, a @ mean + np.array([0.5, -0.5]), atol=1e-12)
    assert np.allclose(g_t.cov, a @ cov @ a.T, atol=1e-12)

    g_cond = g.condition([1], [-1.0])
    expected_mu = mean[0] + (cov[0, 1] / cov[1, 1]) * (-1.0 - mean[1])
    expected_var = cov[0, 0] - cov[0, 1] ** 2 / cov[1, 1]
    assert np.isclose(g_cond.mean[0], expected_mu, atol=1e-12)
    assert np.isclose(g_cond.cov[0, 0], expected_var, atol=1e-12)


def test_unscented_transform_exact_on_linear_and_accurate_on_polar(rng: np.random.Generator) -> None:
    mean = np.array([5.0, 0.0])
    cov = np.diag([0.04, 0.09])
    a = np.array([[2.0, -1.0], [0.5, 3.0]])
    y_m, y_p = unscented_transform(mean, cov, lambda x: a @ x)
    assert np.allclose(y_m, a @ mean, atol=1e-11)
    assert np.allclose(y_p, a @ cov @ a.T, atol=1e-11)

    def polar_to_cart(p: np.ndarray) -> np.ndarray:
        return np.array([p[0] * np.cos(p[1]), p[0] * np.sin(p[1])])

    ut_mean, _ = unscented_transform(mean, cov, polar_to_cart)
    mc = rng.multivariate_normal(mean, cov, size=20000)
    mc_mean = np.mean(np.column_stack([mc[:, 0] * np.cos(mc[:, 1]), mc[:, 0] * np.sin(mc[:, 1])]), axis=0)
    assert np.linalg.norm(ut_mean - mc_mean) < 0.05
