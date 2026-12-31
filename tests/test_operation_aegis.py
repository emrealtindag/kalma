"""integration tests for c++20 multi-vehicle fcu, multidomain theater sdf, and operation aegis."""

from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.operation_aegis_multidomain import run_operation_aegis
from kalma.lie import SO3
from kalma.sim import (
    CppFixedWingSession,
    CppQuadFCU,
    GateSpec,
    ObstacleCylinder,
    build_multidomain_theater_sdf,
)


def test_cpp_quad_fcu_double_and_stm32_float_parity() -> None:
    fcu_d = CppQuadFCU([0.0, 0.0, 1.5], use_float_stm32=False)
    fcu_f = CppQuadFCU([0.0, 0.0, 1.5], use_float_stm32=True)
    try:
        for k in range(30):
            m_d, ds_d, est_d = fcu_d.step(
                [0.1, -0.05, 9.82],
                [0.01, -0.01, 0.02],
                0.004,
                pos_meas=[0.0, 0.0, 1.5] if k % 5 == 0 else None,
                ref_p=[0.2, 0.1, 1.6],
            )
            m_f, ds_f, est_f = fcu_f.step(
                [0.1, -0.05, 9.82],
                [0.01, -0.01, 0.02],
                0.004,
                pos_meas=[0.0, 0.0, 1.5] if k % 5 == 0 else None,
                ref_p=[0.2, 0.1, 1.6],
            )
        assert m_d.shape == (4,)
        assert ds_d.dtype == np.uint16
        assert np.allclose(m_d, m_f, atol=5e-2)
        assert np.allclose(est_d["p"], est_f["p"], atol=5e-3)
    finally:
        fcu_d.close()
        fcu_f.close()


def test_cpp_fixed_wing_session_loiter_stability() -> None:
    fw = CppFixedWingSession([0.0, -15.0, 24.0], [15.0, 0.0, 0.0], init_yaw=0.0)
    try:
        for k in range(250):
            st, est_p, u = fw.step_loiter(
                [0.0, 0.0],
                15.0,
                24.0,
                15.0,
                0.01,
                gps_noise=[0.0, 0.0, 0.0] if k % 10 == 0 else None,
            )
        assert 20.0 <= float(st.p[2]) <= 28.0
        assert 11.0 <= float(np.linalg.norm(st.v)) <= 19.0
        assert np.all(np.isfinite(est_p))
        assert 0.0 <= float(u[0]) <= 1.0
    finally:
        fw.close()


def test_build_multidomain_theater_sdf_xml() -> None:
    ts = np.linspace(0.0, 2.0, 10)
    fw_p = np.column_stack([ts * 5.0, np.zeros(10), np.full(10, 20.0)])
    q_p = np.column_stack([ts * 2.0, np.zeros(10), np.full(10, 2.0)])
    rots = [SO3.identity() for _ in range(10)]
    rv = np.column_stack([ts, ts * 0.5, np.zeros(10)])
    xml = build_multidomain_theater_sdf(
        fw_t=ts,
        fw_p=fw_p,
        fw_rot=rots,
        quad_t=ts,
        quad_p=q_p,
        quad_rot=rots,
        rover_t=ts,
        rover_xy_yaw=rv,
        gates=[GateSpec([4.0, 0.0, 2.0])],
        obstacles=[ObstacleCylinder((2.0, 1.0))],
    )
    root = ET.fromstring(xml)
    world = root.find("world")
    assert world is not None
    actors = {a.attrib["name"] for a in world.findall("actor")}
    assert actors == {"recon_fixed_wing", "strike_quadrotor", "ground_rover"}
    assert world.find("model[@name='extraction_manipulator']") is not None


def test_operation_aegis_end_to_end_metrics(tmp_path: Path) -> None:
    rep = run_operation_aegis(tmp_path, render_gif_path=None, open_gazebo=False)
    assert rep["fixed_wing_isr"]["ba_rmse_cauchy_robust_m"] < 0.25
    assert rep["fixed_wing_isr"]["ba_rmse_cauchy_robust_m"] < 0.35 * rep["fixed_wing_isr"]["ba_rmse_l2_outliers_m"]
    assert rep["fixed_wing_isr"]["mavlink_crc_retries"] >= 1
    assert rep["ground_rover"]["ukf_pos_rmse_m"] < 0.30
    assert rep["ground_rover"]["min_hazard_clearance_m"] > 0.0
    assert rep["strike_quadrotor"]["canyon_imu_dead_reckon_drift_m"] > 0.4
    assert rep["strike_quadrotor"]["canyon_inertial_factor_graph_rmse_m"] < 0.35
    assert 75.0 <= rep["strike_quadrotor"]["detected_rotor_fault_freq_hz"] <= 95.0
    assert rep["strike_quadrotor"]["moving_rover_deck_touchdown_err_m"] < 0.25
    assert rep["manipulator_6dof"]["icp_point_to_plane_err_mm"] < 15.0
    assert rep["manipulator_6dof"]["rnea_computed_torque_place_err_mm"] < 25.0
    assert (tmp_path / "operation_aegis_theater.sdf").is_file()
    assert (tmp_path / "mission_report.json").is_file()
