"""compile and verify header-only c++20 core against python implementation."""

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from kalma.control import PID, LeeGeometricSE3
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.lie import SE3, SO3, UnitQuaternion


def test_cpp20_core_and_python_parity(tmp_path: Path) -> None:
    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not available")

    repo_root = Path(__file__).resolve().parent.parent
    include_dir = repo_root / "cpp" / "include"
    src_file = repo_root / "cpp" / "tests" / "test_kalma_cpp.cpp"
    exe_file = tmp_path / "test_kalma_cpp.exe"

    cmd = [
        gpp,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{include_dir}",
        str(src_file),
        "-o",
        str(exe_file),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"g++ failed:\n{res.stderr}"

    run = subprocess.run([str(exe_file), "--parity"], capture_output=True, text=True, check=True)
    rows: dict[str, np.ndarray] = {}
    for line in run.stdout.strip().splitlines():
        parts = line.split(",")
        rows[parts[0]] = np.array([float(x) for x in parts[1:]], dtype=np.float64)

    # compute python reference vector
    phi = np.array([0.3, -0.4, 0.7])
    rv = SO3.exp(phi).log()
    xi = np.array([0.5, -1.2, 0.8, 0.2, -0.3, 0.5])
    xir = SE3.exp(xi).log()
    pid = PID(2.0, 1.5, 0.5, u_min=-5.0, u_max=5.0)
    pid.step(1.0, 0.01)
    u_pid = pid.step(0.8, 0.01)
    ctrl = LeeGeometricSE3(mass=1.2, inertia=np.diag([0.01, 0.01, 0.02]))
    thrust, moment = ctrl.compute(
        p=[0.1, -0.2, 0.9],
        v=[0.3, 0.1, -0.1],
        rot=SO3.exp([0.2, -0.1, 0.05]),
        omega=[0.1, -0.2, 0.05],
        p_d=[0.0, 0.0, 1.0],
    )

    eskf = ESKF(
        ESKFState(
            p=np.zeros(3),
            v=np.zeros(3),
            q=UnitQuaternion.identity(),
            ba=np.zeros(3),
            bg=np.zeros(3),
            cov=0.1 * np.eye(15),
        ),
        IMUNoiseModel.default_mems(),
    )
    eskf.predict([0.5, -0.2, 9.9], [0.05, -0.03, 0.1], 0.01)
    eskf.update_position([0.02, -0.01, 0.005], 0.04 * np.eye(3))
    cov_trace = float(np.trace(eskf.state.cov))

    py_ref = np.concatenate([rv, xir, [u_pid, thrust], moment, eskf.state.p, eskf.state.v, [cov_trace]])

    # per-type tolerances: double < 1e-10, float (stm32) < 1e-3
    assert np.allclose(rows["double"], py_ref, atol=1e-10, rtol=1e-10)
    assert np.allclose(rows["float"], py_ref, atol=1e-3, rtol=1e-3)
