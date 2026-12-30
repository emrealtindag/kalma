"""robust loss study: 3d pose graph slam with corrupted outlier loop closures."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.lie import SE3, SO3
from kalma.optim import CauchyLoss, HuberLoss, L2Loss
from kalma.slam import PoseGraph3D


def _build_scene() -> tuple[list[SE3], list[SE3], list[tuple[int, int, SE3, np.ndarray]]]:
    gt = [
        SE3.identity(),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, 0.0), [2.0, 0.0, 0.2]),
        SE3.from_rt(SO3.from_euler_zyx(0.04, -0.04, 0.5 * np.pi), [4.0, 0.0, 0.4]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.04, 0.5 * np.pi), [4.0, 2.0, 0.6]),
        SE3.from_rt(SO3.from_euler_zyx(-0.04, 0.0, np.pi), [4.0, 4.0, 0.4]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, np.pi), [2.0, 4.0, 0.2]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, -0.5 * np.pi), [0.0, 4.0, 0.1]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, -0.5 * np.pi), [0.0, 2.0, 0.0]),
    ]
    drift = np.array([0.05, -0.04, 0.03, 0.015, -0.01, 0.03])
    info = np.diag([100.0, 100.0, 100.0, 200.0, 200.0, 200.0])

    init = [gt[0]]
    factors: list[tuple[int, int, SE3, np.ndarray]] = []
    curr = gt[0]
    for i in range(1, len(gt)):
        rel = gt[i - 1].inverse() @ gt[i]
        curr = curr @ rel @ SE3.exp(drift)
        init.append(curr)
        factors.append((i - 1, i, rel, info))

    # 1 valid loop closure
    factors.append((len(gt) - 1, 0, gt[-1].inverse() @ gt[0], info * 2.0))
    # 2 false-positive outlier loop closures
    factors.append((2, 6, gt[2].inverse() @ gt[6] @ SE3.exp([3.0, -2.5, 1.0, 0.4, -0.3, 0.6]), info))
    factors.append((3, 7, gt[3].inverse() @ gt[7] @ SE3.exp([-2.8, 2.2, -0.8, -0.3, 0.4, -0.5]), info))
    return gt, init, factors


def _rmse(poses: list[SE3], gt: list[SE3]) -> float:
    return float(np.sqrt(np.mean([np.sum((p.translation - g.translation) ** 2) for p, g in zip(poses, gt)])))


def run_robust_slam_study() -> dict[str, Any]:
    gt, init, factors = _build_scene()
    out: dict[str, Any] = {"initial_rmse": _rmse(init, gt)}

    for name, kernel in (
        ("l2", L2Loss()),
        ("huber", HuberLoss(delta=0.2)),
        ("cauchy", CauchyLoss(scale=0.15)),
    ):
        graph = PoseGraph3D()
        for i, p in enumerate(init):
            graph.add_node(i, p, fixed=(i == 0))
        for i, j, rel, info in factors:
            graph.add_between_factor(i, j, rel, info)
        opt, res = graph.optimize(max_iter=60, tol=1e-7, loss=kernel)
        out[name] = {
            "rmse": _rmse([opt[i] for i in range(len(gt))], gt),
            "cost": res.cost,
            "iterations": res.iterations,
        }
    return out


if __name__ == "__main__":
    res = run_robust_slam_study()
    print(f"initial drifted rmse: {res['initial_rmse']:.4f} m")
    for k in ("l2", "huber", "cauchy"):
        print(f"{k:6s} rmse: {res[k]['rmse']:.4f} m (iters={res[k]['iterations']})")
