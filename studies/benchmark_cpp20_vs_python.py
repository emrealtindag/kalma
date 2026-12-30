"""benchmark python vs header-only c++20 (double and stm32 float)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from kalma.control import LeeGeometricSE3
from kalma.estimation import ESKF, ESKFState, IMUNoiseModel
from kalma.lie import SE3, SO3, UnitQuaternion


def run_benchmark() -> dict[str, dict[str, float]]:
    """run python and c++20 micro-benchmarks returning latency in microseconds/op."""
    ops: dict[str, dict[str, float]] = {
        "so3_exp_log": {},
        "se3_exp_log": {},
        "lee_se3_compute": {},
        "eskf_predict_update": {},
    }

    # python timings
    n_fast = 5000
    phi = np.array([0.3, -0.4, 0.7])
    t0 = time.perf_counter()
    for _ in range(n_fast):
        phi[0] += 1e-7
        _ = SO3.exp(phi).log()
    ops["so3_exp_log"]["python"] = (time.perf_counter() - t0) * 1e6 / n_fast

    xi = np.array([0.5, -1.2, 0.8, 0.2, -0.3, 0.5])
    t0 = time.perf_counter()
    for _ in range(n_fast):
        xi[0] += 1e-7
        _ = SE3.exp(xi).log()
    ops["se3_exp_log"]["python"] = (time.perf_counter() - t0) * 1e6 / n_fast

    ctrl = LeeGeometricSE3(mass=1.2, inertia=np.diag([0.01, 0.01, 0.02]))
    p = np.array([0.1, -0.2, 0.9])
    v = np.array([0.3, 0.1, -0.1])
    rot = SO3.exp([0.2, -0.1, 0.05])
    w = np.array([0.1, -0.2, 0.05])
    pd = np.array([0.0, 0.0, 1.0])
    t0 = time.perf_counter()
    for _ in range(n_fast):
        p[0] += 1e-8
        _ = ctrl.compute(p, v, rot, w, pd)
    ops["lee_se3_compute"]["python"] = (time.perf_counter() - t0) * 1e6 / n_fast

    n_eskf = 1000
    eskf = ESKF(
        ESKFState(np.zeros(3), np.zeros(3), UnitQuaternion.identity(), np.zeros(3), np.zeros(3), 0.1 * np.eye(15)),
        IMUNoiseModel.default_mems(),
    )
    acc = np.array([0.2, -0.1, 9.81])
    gyr = np.array([0.02, -0.01, 0.05])
    z = np.array([0.01, 0.0, 0.0])
    r_pos = 0.04 * np.eye(3)
    t0 = time.perf_counter()
    for _ in range(n_eskf):
        eskf.predict(acc, gyr, 0.01)
        eskf.update_position(z, r_pos)
    ops["eskf_predict_update"]["python"] = (time.perf_counter() - t0) * 1e6 / n_eskf

    # c++20 timings
    gpp = shutil.which("g++")
    if gpp is not None:
        repo_root = Path(__file__).resolve().parent.parent
        inc = repo_root / "cpp" / "include"
        src = repo_root / "cpp" / "tests" / "bench_kalma_cpp.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "bench_kalma_cpp.exe"
            subprocess.run(
                [gpp, "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", f"-I{inc}", str(src), "-o", str(exe)],
                check=True,
                capture_output=True,
                text=True,
            )
            run = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            for line in run.stdout.strip().splitlines():
                op, scalar, ns_str = line.split(",")
                ops[op][f"cpp_{scalar}"] = float(ns_str) / 1000.0  # us/op

    return ops


def format_table(results: dict[str, dict[str, float]]) -> str:
    lines = [
        "| operation | python (us) | c++20 double (us) | c++20 float (us) | speedup (double) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for op, vals in results.items():
        py_us = vals["python"]
        d_us = vals.get("cpp_double", float("nan"))
        f_us = vals.get("cpp_float", float("nan"))
        spd = py_us / d_us if d_us > 0 else float("nan")
        lines.append(f"| `{op}` | {py_us:.2f} | {d_us:.3f} | {f_us:.3f} | {spd:.0f}x |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_table(run_benchmark()))
