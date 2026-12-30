"""monte-carlo nees consistency study for the 15-state eskf."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.lie import UnitQuaternion


def run_nees_study(*, n_trials: int = 12, n_steps: int = 350, seed: int = 7) -> dict[str, Any]:
    """evaluate 3d position and attitude nees across monte-carlo trials."""
    dt = 0.01
    gravity = np.array([0.0, 0.0, -9.80665])
    true_ba = np.array([0.06, -0.04, 0.03])
    true_bg = np.array([0.008, -0.01, 0.006])
    noise = IMUNoiseModel(
        accel_noise_density=5e-3,
        gyro_noise_density=5e-4,
        accel_random_walk=1e-4,
        gyro_random_walk=1e-5,
    )
    gps_std = 0.05
    r_gps = (gps_std * gps_std) * np.eye(3)

    pos_nees = np.zeros((n_trials, n_steps), dtype=np.float64)
    att_nees = np.zeros((n_trials, n_steps), dtype=np.float64)
    ba_errs = np.zeros(n_trials, dtype=np.float64)
    bg_errs = np.zeros(n_trials, dtype=np.float64)

    for trial in range(n_trials):
        rng = np.random.default_rng(seed + trial)
        p_true = np.zeros(3)
        v_true = np.zeros(3)
        q_true = UnitQuaternion.identity()

        init_cov = np.diag([*(3 * [0.05]), *(3 * [0.05]), *(3 * [0.02]), *(3 * [0.04]), *(3 * [0.01])])
        eskf = ESKF(
            ESKFState(
                p=rng.normal(0.0, 0.1, 3),
                v=rng.normal(0.0, 0.05, 3),
                q=UnitQuaternion.from_rotvec(rng.normal(0.0, 0.02, 3)),
                ba=np.zeros(3),
                bg=np.zeros(3),
                cov=init_cov,
            ),
            noise,
            gravity=gravity,
        )

        for k in range(n_steps):
            t = k * dt
            a_world = np.array([1.2 * np.cos(0.8 * t), 1.0 * np.sin(1.1 * t), 0.3 * np.cos(0.6 * t)])
            w_body = np.array([0.25 * np.sin(0.9 * t), 0.2 * np.cos(0.7 * t), 0.3])

            a_meas = q_true.inverse().rotate(a_world - gravity) + true_ba + rng.normal(0.0, noise.accel_noise_density / np.sqrt(dt), 3)
            w_meas = w_body + true_bg + rng.normal(0.0, noise.gyro_noise_density / np.sqrt(dt), 3)

            p_true = p_true + v_true * dt + 0.5 * a_world * (dt * dt)
            v_true = v_true + a_world * dt
            q_true = q_true @ UnitQuaternion.from_rotvec(w_body * dt)

            eskf.predict(a_meas, w_meas, dt)
            if k % 10 == 0:
                eskf.update_position(p_true + rng.normal(0.0, gps_std, 3), r_gps)

            ep = p_true - eskf.state.p
            ea = (eskf.state.q.to_so3().inverse() @ q_true.to_so3()).log()
            pp = eskf.state.cov[0:3, 0:3]
            pa = eskf.state.cov[6:9, 6:9]
            pos_nees[trial, k] = float(ep @ np.linalg.solve(pp, ep))
            att_nees[trial, k] = float(ea @ np.linalg.solve(pa, ea))

        ba_errs[trial] = float(np.linalg.norm(eskf.state.ba - true_ba))
        bg_errs[trial] = float(np.linalg.norm(eskf.state.bg - true_bg))

    return {
        "t": np.arange(n_steps, dtype=np.float64) * dt,
        "mean_pos_nees": float(np.mean(pos_nees[:, 50:])),
        "mean_att_nees": float(np.mean(att_nees[:, 50:])),
        "pos_nees_curve": np.mean(pos_nees, axis=0),
        "att_nees_curve": np.mean(att_nees, axis=0),
        "mean_ba_err": float(np.mean(ba_errs)),
        "mean_bg_err": float(np.mean(bg_errs)),
    }


if __name__ == "__main__":
    res = run_nees_study()
    print(f"mean 3d pos nees (expected ~3.0): {res['mean_pos_nees']:.3f}")
    print(f"mean 3d att nees (expected ~3.0): {res['mean_att_nees']:.3f}")
    print(f"mean final ba error:              {res['mean_ba_err']:.4f} m/s^2")
    print(f"mean final bg error:              {res['mean_bg_err']:.5f} rad/s")
