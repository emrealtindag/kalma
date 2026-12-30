"""unit tests for kalma.control."""

import numpy as np

from kalma.control import (
    PID,
    LQGController,
    LeeGeometricSE3,
    LinearMPC,
    TransferFunction,
    cbf_filter,
    dlqr,
    is_controllable,
    is_observable,
    lqr,
    solve_care,
    solve_dare,
)
from kalma.lie import SO3


def test_pid_anti_windup_prevents_blowup() -> None:
    dt = 0.01
    # with conditional integration anti-windup
    ctrl = PID(kp=2.0, ki=1.5, kd=1.2, u_min=-2.0, u_max=2.0)
    x_aw, v_aw = 0.0, 0.0
    max_aw = 0.0
    for _ in range(1500):
        u = ctrl.step(5.0 - x_aw, dt)
        v_aw += u * dt
        x_aw += v_aw * dt
        max_aw = max(max_aw, x_aw)

    # naive pid without anti-windup on the same plant
    x_n, v_n, integ, prev_e = 0.0, 0.0, 0.0, 5.0
    max_naive = 0.0
    for _ in range(1500):
        e = 5.0 - x_n
        integ += e * dt
        d = (e - prev_e) / dt
        prev_e = e
        u = float(np.clip(2.0 * e + 1.5 * integ + 1.2 * d, -2.0, 2.0))
        v_n += u * dt
        x_n += v_n * dt
        max_naive = max(max_naive, x_n)

    assert max_aw < max_naive - 0.5
    assert abs(x_aw - 5.0) < 0.1


def test_lqr_care_and_dare_residuals() -> None:
    # double integrator
    a = np.array([[0.0, 1.0], [0.0, 0.0]])
    b = np.array([[0.0], [1.0]])
    c = np.array([[1.0, 0.0]])
    q = np.diag([10.0, 1.0])
    r = np.array([[1.0]])

    assert is_controllable(a, b)
    assert is_observable(a, c)

    p_c, k_c = solve_care(a, b, q, r)
    care_res = a.T @ p_c + p_c @ a - p_c @ b @ np.linalg.solve(r, b.T @ p_c) + q
    assert np.linalg.norm(care_res, ord="fro") < 1e-10
    k_lqr, _, eigs_c = lqr(a, b, q, r)
    assert np.allclose(k_lqr, k_c, atol=1e-12)
    assert np.all(np.real(eigs_c) < 0.0)

    # linearized inverted pendulum (unstable open-loop)
    a_pend = np.array([[0.0, 1.0], [9.81, 0.0]])
    b_pend = np.array([[0.0], [1.0]])
    _, _, eigs_pend = lqr(a_pend, b_pend, np.diag([5.0, 1.0]), np.array([[0.5]]))
    assert np.all(np.real(eigs_pend) < 0.0)

    # discrete double integrator
    dt = 0.1
    ad = np.array([[1.0, dt], [0.0, 1.0]])
    bd = np.array([[0.5 * dt * dt], [dt]])
    p_d, k_d = solve_dare(ad, bd, q, r)
    dare_res = ad.T @ p_d @ ad - p_d - ad.T @ p_d @ bd @ np.linalg.solve(r + bd.T @ p_d @ bd, bd.T @ p_d @ ad) + q
    assert np.linalg.norm(dare_res, ord="fro") < 1e-10
    k_dlqr, _, eigs_d = dlqr(ad, bd, q, r)
    assert np.allclose(k_dlqr, k_d, atol=1e-12)
    assert np.all(np.abs(eigs_d) < 1.0)


def test_linear_mpc_matches_dlqr_and_obeys_constraints() -> None:
    dt = 0.1
    ad = np.array([[1.0, dt], [0.0, 1.0]])
    bd = np.array([[0.5 * dt * dt], [dt]])
    q = np.diag([10.0, 1.0])
    r = np.array([[1.0]])
    k_dlqr, _, _ = dlqr(ad, bd, q, r)

    mpc_free = LinearMPC(ad, bd, q, r, horizon=15)
    x0 = np.array([2.0, -0.5])
    u0, _ = mpc_free.solve(x0)
    assert np.allclose(u0, -k_dlqr @ x0, atol=1e-8)

    mpc_sat = LinearMPC(ad, bd, q, r, horizon=15, u_min=[-1.0], u_max=[1.0])
    x = x0.copy()
    for _ in range(80):
        u, u_seq = mpc_sat.solve(x)
        assert np.all(u_seq >= -1.0 - 1e-12)
        assert np.all(u_seq <= 1.0 + 1e-12)
        x = ad @ x + bd @ u
    assert np.linalg.norm(x) < 1e-2


def test_cbf_filter_enforces_safety() -> None:
    # keep 1d integrator x >= 0 under unsafe nominal command u_nom = -2.0
    x = 1.0
    dt = 0.02
    for _ in range(200):
        u_safe = cbf_filter(u_nom=[-2.0], h=x, lf_h=0.0, lg_h=[1.0], alpha=1.0)
        x += float(u_safe[0]) * dt
        assert x >= -1e-9


def test_lee_geometric_hover_equilibrium_and_restoring_torque() -> None:
    ctrl = LeeGeometricSE3(mass=1.2)
    f_hover, m_hover = ctrl.compute(
        p=[0.0, 0.0, 1.0],
        v=[0.0, 0.0, 0.0],
        rot=SO3.identity(),
        omega=[0.0, 0.0, 0.0],
        p_d=[0.0, 0.0, 1.0],
    )
    assert np.isclose(f_hover, 1.2 * 9.80665, atol=1e-12)
    assert np.allclose(m_hover, np.zeros(3), atol=1e-12)

    _, m_tilt = ctrl.compute(
        p=[0.0, 0.0, 1.0],
        v=[0.0, 0.0, 0.0],
        rot=SO3.from_axis_angle([1.0, 0.0, 0.0], 0.3),
        omega=[0.0, 0.0, 0.0],
        p_d=[0.0, 0.0, 1.0],
    )
    assert m_tilt[0] < 0.0


def test_transfer_function_bode_and_stability() -> None:
    # second-order low-pass: wn = 10, zeta = 0.707
    wn = 10.0
    zeta = 1.0 / np.sqrt(2.0)
    tf = TransferFunction([wn * wn], [1.0, 2.0 * zeta * wn, wn * wn])
    assert tf.is_stable()
    assert np.isclose(tf.dc_gain(), 1.0, atol=1e-12)
    assert np.allclose(np.abs(tf.poles()), wn, atol=1e-12)
    mag_db, phase_deg = tf.bode([1.0, wn, 100.0])
    assert np.isclose(mag_db[1], -3.0103, atol=1e-3)
    assert np.isclose(phase_deg[1], -90.0, atol=1e-6)

    unstable = TransferFunction([1.0], [1.0, -2.0])
    assert not unstable.is_stable()


def test_lqg_stabilizes_noisy_double_integrator(rng: np.random.Generator) -> None:
    dt = 0.1
    ad = np.array([[1.0, dt], [0.0, 1.0]])
    bd = np.array([[0.5 * dt * dt], [dt]])
    cd = np.array([[1.0, 0.0]])  # position-only sensor
    lqg = LQGController(
        ad,
        bd,
        cd,
        q_lqr=np.diag([10.0, 1.0]),
        r_lqr=np.array([[1.0]]),
        q_kf=np.diag([1e-3, 1e-3]),
        r_kf=np.array([[0.04]]),
    )
    x = np.array([3.0, -0.5])
    for _ in range(100):
        z = cd @ x + rng.normal(0.0, 0.2, size=1)
        u = lqg.step(z)
        x = ad @ x + bd @ u + rng.normal(0.0, 0.01, size=2)
    assert np.linalg.norm(x) < 0.35
