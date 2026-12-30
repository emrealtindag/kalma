"""unit tests for kalma.core."""

import numpy as np
import pytest

import kalma
from kalma.core import (
    DimensionError,
    NumericalError,
    as_float64,
    as_matrix,
    as_vector,
    finite_diff_jacobian,
    is_orthogonal,
    is_rotation_matrix,
    is_spd,
    is_symmetric,
    project_to_so,
    project_to_spd,
    skew,
    symmetrize,
    vee_skew,
    wrap_to_2pi,
    wrap_to_pi,
)


def test_version_exposed() -> None:
    parts = kalma.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


def test_as_float64_valid_and_contiguous() -> None:
    raw = [[1, 2], [3, 4]]
    arr = as_float64(raw, shape=(2, 2))
    assert arr.dtype == np.float64
    assert arr.flags.c_contiguous
    assert arr.shape == (2, 2)


@pytest.mark.parametrize("bad", [[1.0, np.nan], [1.0, np.inf], [-np.inf, 0.0]])
def test_as_float64_rejects_non_finite(bad: list[float]) -> None:
    with pytest.raises(NumericalError):
        as_float64(bad)


def test_as_float64_rejects_wrong_shape() -> None:
    with pytest.raises(DimensionError):
        as_float64([1.0, 2.0, 3.0], shape=(2,))


def test_as_vector_validation() -> None:
    v = as_vector([1, 2, 3], dim=3)
    assert v.shape == (3,)
    assert v.dtype == np.float64
    with pytest.raises(DimensionError):
        as_vector([[1.0, 2.0]])
    with pytest.raises(DimensionError):
        as_vector([1.0, 2.0], dim=3)


def test_as_matrix_validation() -> None:
    m = as_matrix([[1, 2], [3, 4]], rows=2, cols=2, square=True)
    assert m.shape == (2, 2)
    with pytest.raises(DimensionError):
        as_matrix([1.0, 2.0])
    with pytest.raises(DimensionError):
        as_matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], square=True)
    with pytest.raises(DimensionError):
        as_matrix([[1.0, 2.0]], rows=2)
    with pytest.raises(DimensionError):
        as_matrix([[1.0, 2.0]], cols=3)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (np.pi, np.pi),
        (-np.pi, np.pi),
        (2.0 * np.pi, 0.0),
        (-2.0 * np.pi, 0.0),
        (3.0 * np.pi, np.pi),
        (-3.0 * np.pi, np.pi),
        (100.0 * np.pi + 0.25, 0.25),
        (-100.0 * np.pi - 0.25, -0.25),
    ],
)
def test_wrap_to_pi_scalars(angle: float, expected: float) -> None:
    out = wrap_to_pi(angle)
    assert isinstance(out, float)
    assert -np.pi < out <= np.pi
    assert np.isclose(out, expected, atol=1e-12)


def test_wrap_to_pi_array() -> None:
    angles = np.array([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 2.5 * np.pi])
    out = wrap_to_pi(angles)
    assert isinstance(out, np.ndarray)
    assert np.all((out > -np.pi) & (out <= np.pi))
    expected = np.array([np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 0.5 * np.pi])
    assert np.allclose(out, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (-1e-20, 0.0),
        (2.0 * np.pi, 0.0),
        (-0.5 * np.pi, 1.5 * np.pi),
        (101.0 * np.pi, np.pi),
    ],
)
def test_wrap_to_2pi_scalars(angle: float, expected: float) -> None:
    out = wrap_to_2pi(angle)
    assert isinstance(out, float)
    assert 0.0 <= out < 2.0 * np.pi
    assert np.isclose(out, expected, atol=1e-12)


def test_wrap_to_2pi_array() -> None:
    angles = np.array([-np.pi, 0.0, np.pi, 2.0 * np.pi, 2.5 * np.pi])
    out = wrap_to_2pi(angles)
    assert isinstance(out, np.ndarray)
    assert np.all((out >= 0.0) & (out < 2.0 * np.pi))
    expected = np.array([np.pi, 0.0, np.pi, 0.0, 0.5 * np.pi])
    assert np.allclose(out, expected, atol=1e-12)


def test_skew_and_vee_roundtrip(rng: np.random.Generator) -> None:
    for _ in range(20):
        a = rng.standard_normal(3)
        b = rng.standard_normal(3)
        s = skew(a)
        assert np.allclose(s, -s.T, atol=1e-15)
        assert np.allclose(s @ b, np.cross(a, b), atol=1e-14)
        assert np.allclose(vee_skew(s), a, atol=1e-14)


def test_vee_skew_rejects_non_skew() -> None:
    with pytest.raises(NumericalError):
        vee_skew(np.eye(3))


def test_symmetry_and_orthogonality_checks(rng: np.random.Generator) -> None:
    a = rng.standard_normal((4, 4))
    sym = symmetrize(a)
    assert is_symmetric(sym)
    assert not is_symmetric(a)
    assert not is_symmetric(np.zeros((2, 3)))

    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    assert is_orthogonal(q)
    assert not is_orthogonal(2.0 * q)
    assert not is_orthogonal(np.zeros((2, 3)))


def test_is_rotation_matrix_2d_and_3d() -> None:
    theta = 0.7
    r2 = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    assert is_rotation_matrix(r2)
    assert not is_rotation_matrix(np.diag([1.0, -1.0]))

    r3 = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert is_rotation_matrix(r3)
    assert not is_rotation_matrix(np.diag([1.0, 1.0, -1.0]))
    assert not is_rotation_matrix(np.eye(4))


def test_is_spd(rng: np.random.Generator) -> None:
    assert is_spd(np.eye(3))
    a = rng.standard_normal((4, 4))
    assert is_spd(a.T @ a + 1e-3 * np.eye(4))
    assert not is_spd(np.diag([1.0, 0.0, 1.0]))
    assert not is_spd(np.diag([1.0, -1e-2, 1.0]))
    asym = np.eye(3)
    asym[0, 1] = 1e-2
    assert not is_spd(asym)


def test_project_to_so_preserves_and_fixes_reflection(rng: np.random.Generator) -> None:
    theta = -1.2
    r2 = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    assert np.allclose(project_to_so(r2), r2, atol=1e-13)

    r2_noisy = r2 + 0.05 * rng.standard_normal((2, 2))
    r2_proj = project_to_so(r2_noisy)
    assert is_rotation_matrix(r2_proj, atol=1e-12)

    ref2 = np.diag([1.0, -1.0])
    assert is_rotation_matrix(project_to_so(ref2), atol=1e-12)

    ref3 = np.diag([1.0, 1.0, -1.0])
    assert is_rotation_matrix(project_to_so(ref3), atol=1e-12)

    m3 = rng.standard_normal((3, 3)) + 3.0 * np.eye(3)
    r3_proj = project_to_so(m3)
    assert is_rotation_matrix(r3_proj, atol=1e-12)

    with pytest.raises(DimensionError):
        project_to_so(np.eye(4))


def test_project_to_spd() -> None:
    indef = np.array([[2.0, 0.5, 0.0], [0.5, -1.0, 0.2], [0.0, 0.2, 0.0]])
    proj = project_to_spd(indef, min_eig=1e-6)
    assert is_spd(proj, atol=1e-12)
    eigs = np.linalg.eigvalsh(proj)
    assert np.min(eigs) >= 1e-6 - 1e-12
    assert np.allclose(proj, proj.T, atol=1e-15)

    with pytest.raises(NumericalError):
        project_to_spd(indef, min_eig=0.0)


def test_finite_diff_jacobian_vector_and_scalar() -> None:
    def f_vec(x: np.ndarray) -> np.ndarray:
        return np.array(
            [
                x[0] ** 2 * np.sin(x[1]) + x[2],
                np.exp(x[0]) - x[1] * x[2] ** 3,
            ]
        )

    x0 = np.array([0.4, -0.7, 1.2])
    j_num = finite_diff_jacobian(f_vec, x0, eps=1e-6)
    j_ana = np.array(
        [
            [2.0 * x0[0] * np.sin(x0[1]), x0[0] ** 2 * np.cos(x0[1]), 1.0],
            [np.exp(x0[0]), -(x0[2] ** 3), -3.0 * x0[1] * x0[2] ** 2],
        ]
    )
    assert j_num.shape == (2, 3)
    assert np.allclose(j_num, j_ana, atol=1e-8)

    def f_scalar(x: np.ndarray) -> float:
        return float(np.dot(x, x) + 3.0 * x[0] * x[2])

    js_num = finite_diff_jacobian(f_scalar, x0, eps=1e-6)
    js_ana = np.array([[2.0 * x0[0] + 3.0 * x0[2], 2.0 * x0[1], 2.0 * x0[2] + 3.0 * x0[0]]])
    assert js_num.shape == (1, 3)
    assert np.allclose(js_num, js_ana, atol=1e-8)

    with pytest.raises(NumericalError):
        finite_diff_jacobian(f_scalar, x0, eps=-1e-6)
