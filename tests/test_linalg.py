"""unit tests for kalma.linalg reference implementations."""

import numpy as np

from kalma.lie import SO3
from kalma.linalg import (
    cholesky_ref,
    eckart_young_approx,
    expm_pade,
    lu_partial_pivot,
    pca_svd,
    qr_householder,
    svd_jacobi,
)


def test_svd_jacobi_shapes_and_ill_conditioned(rng: np.random.Generator) -> None:
    for shape in ((5, 5), (7, 4), (4, 7)):
        a = rng.standard_normal(shape)
        u, s, vt = svd_jacobi(a)
        assert np.allclose(u @ np.diag(s) @ vt, a, atol=1e-11)
        assert np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-11)
        assert np.allclose(vt @ vt.T, np.eye(vt.shape[0]), atol=1e-11)
        assert np.allclose(s, np.linalg.svd(a, compute_uv=False), atol=1e-11)

    # ill-conditioned matrix (cond = 1e6): verify smallest singular value relative accuracy
    u0, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    v0, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    s_true = np.array([1e3, 1e2, 10.0, 1.0, 1e-1, 1e-3])
    a_ill = u0 @ np.diag(s_true) @ v0.T
    u, s, vt = svd_jacobi(a_ill)
    assert np.allclose(u @ np.diag(s) @ vt, a_ill, atol=1e-9)
    assert np.allclose(s, s_true, rtol=1e-7, atol=1e-10)


def test_qr_lu_cholesky_and_expm(rng: np.random.Generator) -> None:
    a = rng.standard_normal((6, 4))
    q, r = qr_householder(a)
    assert np.allclose(q.T @ q, np.eye(6), atol=1e-12)
    assert np.allclose(q @ r, a, atol=1e-12)
    assert np.allclose(np.tril(r, -1), 0.0, atol=1e-12)

    sq = rng.standard_normal((5, 5)) + 3.0 * np.eye(5)
    p, l, u = lu_partial_pivot(sq)
    assert np.allclose(p @ sq, l @ u, atol=1e-12)
    assert np.allclose(np.triu(l, 1), 0.0)
    assert np.allclose(np.tril(u, -1), 0.0)

    spd = sq.T @ sq + 0.5 * np.eye(5)
    chol = cholesky_ref(spd)
    assert np.allclose(chol @ chol.T, spd, atol=1e-12)
    assert np.allclose(chol, np.linalg.cholesky(spd), atol=1e-12)

    phi = np.array([0.7, -1.2, 0.9])
    assert np.allclose(expm_pade(SO3.hat(phi)), SO3.exp(phi).as_matrix(), atol=1e-12)
    a_big = 4.0 * rng.standard_normal((4, 4))
    e_pade = expm_pade(a_big)
    e_half = expm_pade(0.5 * a_big)
    assert np.allclose(e_pade, e_half @ e_half, rtol=1e-9, atol=1e-9)


def test_eckart_young_and_pca(rng: np.random.Generator) -> None:
    a = rng.standard_normal((8, 6))
    a_k = eckart_young_approx(a, rank=2)
    assert np.linalg.matrix_rank(a_k) == 2
    s = np.linalg.svd(a, compute_uv=False)
    assert np.isclose(np.linalg.norm(a - a_k, ord=2), s[2], atol=1e-12)

    x = rng.standard_normal((100, 4)) @ np.diag([5.0, 2.0, 0.5, 0.1]) + np.array([1.0, -2.0, 3.0, 0.0])
    comps, var, mean = pca_svd(x, n_components=2)
    assert comps.shape == (2, 4)
    assert np.allclose(comps @ comps.T, np.eye(2), atol=1e-12)
    assert np.allclose(mean, np.mean(x, axis=0), atol=1e-12)
    assert var[0] > var[1] > 1.0
