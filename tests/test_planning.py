"""unit tests for kalma.planning."""

import numpy as np

from kalma.core import finite_diff_jacobian
from kalma.lie import SE2
from kalma.planning import (
    BSplineTrajectory,
    MinimumSnap,
    PurePursuit,
    StanleyController,
    astar,
    dijkstra,
    informed_rrt_star,
    jps,
    rrt,
    rrt_star,
)


def _path_len_cells(path: list[tuple[int, int]]) -> float:
    return float(sum(np.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]) for i in range(1, len(path))))


def _path_len_pts(path: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def test_grid_planners_agree_on_optimal_length() -> None:
    grid = np.zeros((12, 12), dtype=np.int8)
    grid[2:9, 5] = 1
    grid[6, 5:10] = 1
    start, goal = (0, 0), (10, 10)

    p_d = dijkstra(grid, start, goal)
    p_a = astar(grid, start, goal)
    p_j = jps(grid, start, goal)

    assert p_d is not None and p_a is not None and p_j is not None
    assert p_d[0] == start and p_d[-1] == goal
    assert p_a[0] == start and p_a[-1] == goal
    assert p_j[0] == start and p_j[-1] == goal
    for path in (p_d, p_a, p_j):
        assert all(grid[r, c] == 0 for r, c in path)

    len_d = _path_len_cells(p_d)
    assert np.isclose(_path_len_cells(p_a), len_d, atol=1e-9)
    assert np.isclose(_path_len_cells(p_j), len_d, atol=1e-9)

    blocked = grid.copy()
    blocked[1, :] = 1
    assert dijkstra(blocked, start, goal) is None
    assert astar(blocked, start, goal) is None
    assert jps(blocked, start, goal) is None


def test_sampling_planners_avoid_obstacle() -> None:
    center = np.array([5.0, 5.0])
    radius = 1.6

    def is_free(pt: np.ndarray) -> bool:
        return bool(np.linalg.norm(pt - center) > radius)

    start, goal = np.array([0.0, 0.0]), np.array([10.0, 10.0])
    bounds = (np.array([0.0, 0.0]), np.array([10.0, 10.0]))

    p_rrt = rrt(start, goal, bounds, is_free, step_size=0.6, max_iter=1500, rng=np.random.default_rng(1))
    p_star = rrt_star(start, goal, bounds, is_free, step_size=0.6, max_iter=600, rewire_radius=1.5, rng=np.random.default_rng(2))
    p_inf = informed_rrt_star(start, goal, bounds, is_free, step_size=0.6, max_iter=600, rewire_radius=1.5, rng=np.random.default_rng(3))

    assert p_rrt is not None and p_star is not None and p_inf is not None
    for path in (p_rrt, p_star, p_inf):
        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], goal)
        assert all(is_free(pt) for pt in path)
    assert _path_len_pts(p_inf) < _path_len_pts(p_rrt)


def test_minimum_snap_constraints_and_continuity() -> None:
    wps = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 1.5], [4.0, -1.0, 2.0], [6.0, 0.0, 1.0]])
    times = np.array([2.0, 2.5, 2.0])
    traj = MinimumSnap(wps, times)

    # waypoint positions
    for idx, t in enumerate(traj.cum_times):
        assert np.allclose(traj.position(float(t)), wps[idx], atol=1e-9)

    # zero start/end vel, acc, jerk
    for t in (0.0, traj.total_time):
        assert np.linalg.norm(traj.velocity(t)) < 1e-9
        assert np.linalg.norm(traj.acceleration(t)) < 1e-9
        assert np.linalg.norm(traj.jerk(t)) < 1e-9

    # interior c^4 continuity
    eps = 1e-7
    for t_int in traj.cum_times[1:-1]:
        t = float(t_int)
        assert np.allclose(traj.velocity(t - eps), traj.velocity(t + eps), atol=1e-5)
        assert np.allclose(traj.acceleration(t - eps), traj.acceleration(t + eps), atol=1e-4)
        assert np.allclose(traj.jerk(t - eps), traj.jerk(t + eps), atol=1e-3)


def test_bspline_endpoints_and_analytical_velocity() -> None:
    ctrl = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 2.5], [5.0, 0.5], [6.0, 2.0]])
    traj = BSplineTrajectory(ctrl, degree=3, duration=4.0)
    assert np.allclose(traj.position(0.0), ctrl[0], atol=1e-12)
    assert np.allclose(traj.position(4.0), ctrl[-1], atol=1e-12)

    for t in (0.5, 1.7, 2.9, 3.6):
        v_ana = traj.velocity(t)
        v_num = finite_diff_jacobian(lambda s: traj.position(float(s[0])), np.array([t]), eps=1e-6)[:, 0]
        assert np.allclose(v_ana, v_num, atol=1e-6)


def test_pure_pursuit_and_stanley_tracking() -> None:
    xs = np.linspace(0.0, 20.0, 100)
    path = np.column_stack([xs, np.zeros_like(xs)])
    dt = 0.05
    speed = 2.0
    wheelbase = 1.0

    for controller in (PurePursuit(lookahead=2.0, wheelbase=wheelbase), StanleyController(k_gain=1.5)):
        x, y, yaw = 0.0, 1.0, -0.2
        for _ in range(180):
            pose = SE2.from_xy_theta(x, y, yaw)
            if isinstance(controller, PurePursuit):
                delta = controller.steering_angle(pose, path)
            else:
                delta = controller.steering_angle(pose, speed, path)
            delta = float(np.clip(delta, -0.6, 0.6))
            x += speed * np.cos(yaw) * dt
            y += speed * np.sin(yaw) * dt
            yaw += (speed / wheelbase) * np.tan(delta) * dt
        assert abs(y) < 0.15
