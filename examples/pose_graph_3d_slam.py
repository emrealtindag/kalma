"""3d pose graph slam with odometry drift corrected by a loop-closure factor."""

import numpy as np

from kalma.lie import SE3, SO3
from kalma.slam import PoseGraph3D


def main() -> None:
    gt = [
        SE3.identity(),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, 0.0), [2.0, 0.0, 0.2]),
        SE3.from_rt(SO3.from_euler_zyx(0.05, -0.05, 0.5 * np.pi), [4.0, 0.0, 0.5]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.05, 0.5 * np.pi), [4.0, 2.0, 0.7]),
        SE3.from_rt(SO3.from_euler_zyx(-0.05, 0.0, np.pi), [4.0, 4.0, 0.4]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, np.pi), [2.0, 4.0, 0.2]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, -0.5 * np.pi), [0.0, 4.0, 0.1]),
        SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, -0.5 * np.pi), [0.0, 2.0, 0.0]),
    ]
    drift = np.array([0.08, -0.06, 0.04, 0.02, -0.01, 0.04])
    info = np.diag([100.0, 100.0, 100.0, 200.0, 200.0, 200.0])

    graph = PoseGraph3D()
    est = gt[0]
    init_poses = [est]
    graph.add_node(0, est, fixed=True)
    for i in range(1, len(gt)):
        rel = gt[i - 1].inverse() @ gt[i]
        est = est @ rel @ SE3.exp(drift)
        init_poses.append(est)
        graph.add_node(i, est)
        graph.add_between_factor(i - 1, i, rel, info)
    graph.add_between_factor(len(gt) - 1, 0, gt[-1].inverse() @ gt[0], info * 2.0)

    def rmse(poses: list[SE3]) -> float:
        return float(np.sqrt(np.mean([np.sum((p.translation - g.translation) ** 2) for p, g in zip(poses, gt)])))

    before = rmse(init_poses)
    opt, res = graph.optimize(max_iter=50, tol=1e-8)
    after = rmse([opt[i] for i in range(len(gt))])
    print(f"rmse before: {before:.4f} m")
    print(f"rmse after:  {after:.6e} m (iters={res.iterations}, cost={res.cost:.3e})")


if __name__ == "__main__":
    main()
