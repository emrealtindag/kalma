"""sampling-based motion planners: rrt, rrt*, and informed rrt*."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from kalma.core.types import ArrayF64, as_vector


def _edge_free(
    a: ArrayF64,
    b: ArrayF64,
    is_free_fn: Callable[[ArrayF64], bool],
    resolution: float,
) -> bool:
    dist = float(np.linalg.norm(b - a))
    n_steps = max(2, int(np.ceil(dist / resolution)) + 1)
    for alpha in np.linspace(0.0, 1.0, n_steps):
        if not is_free_fn((1.0 - alpha) * a + alpha * b):
            return False
    return True


def _steer(a: ArrayF64, b: ArrayF64, step_size: float) -> ArrayF64:
    diff = b - a
    dist = float(np.linalg.norm(diff))
    if dist <= step_size:
        return b.copy()
    return a + (step_size / dist) * diff


def _extract_path(nodes: list[ArrayF64], parents: list[int], idx: int, goal: ArrayF64) -> ArrayF64:
    chain = [goal.copy()]
    curr = idx
    while curr != -1:
        chain.append(nodes[curr].copy())
        curr = parents[curr]
    chain.reverse()
    return np.array(chain, dtype=np.float64)


def _rotation_to_world(x_start: ArrayF64, x_goal: ArrayF64) -> tuple[ArrayF64, float, ArrayF64]:
    diff = x_goal - x_start
    c_min = float(np.linalg.norm(diff))
    dim = x_start.shape[0]
    a1 = (diff / max(c_min, 1e-12)).reshape(dim, 1)
    e1 = np.zeros((1, dim), dtype=np.float64)
    e1[0, 0] = 1.0
    u, _, vt = np.linalg.svd(a1 @ e1)
    det_sign = np.linalg.det(u) * np.linalg.det(vt)
    diag = np.ones(dim, dtype=np.float64)
    diag[-1] = 1.0 if det_sign >= 0.0 else -1.0
    c_rot = (u * diag) @ vt
    center = 0.5 * (x_start + x_goal)
    return c_rot, c_min, center


def _sample_unit_ball(dim: int, rng: np.random.Generator) -> ArrayF64:
    v = rng.standard_normal(dim)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.zeros(dim, dtype=np.float64)
    radius = float(rng.random() ** (1.0 / dim))
    return (radius / norm) * v


def rrt(
    start: Any,
    goal: Any,
    bounds: tuple[Any, Any],
    is_free_fn: Callable[[ArrayF64], bool],
    *,
    step_size: float = 0.5,
    max_iter: int = 2000,
    goal_tol: float = 0.5,
    goal_bias: float = 0.1,
    collision_res: float = 0.1,
    rng: np.random.Generator | None = None,
) -> ArrayF64 | None:
    """basic rapidly-exploring random tree planner in r^d."""
    gen = rng if rng is not None else np.random.default_rng()
    s = as_vector(start, name="start")
    g = as_vector(goal, dim=s.shape[0], name="goal")
    low = as_vector(bounds[0], dim=s.shape[0], name="bounds_low")
    high = as_vector(bounds[1], dim=s.shape[0], name="bounds_high")

    if not is_free_fn(s) or not is_free_fn(g):
        return None

    nodes = [s.copy()]
    parents = [-1]

    for _ in range(max_iter):
        sample = g.copy() if gen.random() < goal_bias else gen.uniform(low, high)
        arr = np.asarray(nodes)
        dists = np.linalg.norm(arr - sample, axis=1)
        nearest_idx = int(np.argmin(dists))
        new_pt = _steer(nodes[nearest_idx], sample, step_size)
        if not _edge_free(nodes[nearest_idx], new_pt, is_free_fn, collision_res):
            continue
        nodes.append(new_pt)
        parents.append(nearest_idx)
        new_idx = len(nodes) - 1
        if float(np.linalg.norm(new_pt - g)) <= goal_tol and _edge_free(new_pt, g, is_free_fn, collision_res):
            return _extract_path(nodes, parents, new_idx, g)
    return None


def _rrt_star_impl(
    start: Any,
    goal: Any,
    bounds: tuple[Any, Any],
    is_free_fn: Callable[[ArrayF64], bool],
    *,
    informed: bool,
    step_size: float = 0.5,
    max_iter: int = 1500,
    goal_tol: float = 0.5,
    rewire_radius: float = 1.2,
    goal_bias: float = 0.1,
    collision_res: float = 0.1,
    rng: np.random.Generator | None = None,
) -> ArrayF64 | None:
    gen = rng if rng is not None else np.random.default_rng()
    s = as_vector(start, name="start")
    g = as_vector(goal, dim=s.shape[0], name="goal")
    dim = s.shape[0]
    low = as_vector(bounds[0], dim=dim, name="bounds_low")
    high = as_vector(bounds[1], dim=dim, name="bounds_high")

    if not is_free_fn(s) or not is_free_fn(g):
        return None

    nodes = [s.copy()]
    parents = [-1]
    costs = [0.0]

    best_goal_parent: int | None = None
    best_cost = float("inf")
    c_rot, c_min, center = _rotation_to_world(s, g)

    for _ in range(max_iter):
        if informed and np.isfinite(best_cost) and best_cost > c_min:
            r1 = 0.5 * best_cost
            r_rest = 0.5 * float(np.sqrt(max(best_cost * best_cost - c_min * c_min, 0.0)))
            radii = np.full(dim, r_rest, dtype=np.float64)
            radii[0] = r1
            sample = center + c_rot @ (radii * _sample_unit_ball(dim, gen))
            sample = np.clip(sample, low, high)
        else:
            sample = g.copy() if gen.random() < goal_bias else gen.uniform(low, high)

        arr = np.asarray(nodes)
        dists = np.linalg.norm(arr - sample, axis=1)
        nearest_idx = int(np.argmin(dists))
        new_pt = _steer(nodes[nearest_idx], sample, step_size)
        if not _edge_free(nodes[nearest_idx], new_pt, is_free_fn, collision_res):
            continue

        # choose minimum-cost parent within rewire_radius
        new_dists = np.linalg.norm(arr - new_pt, axis=1)
        near_indices = np.nonzero(new_dists <= rewire_radius)[0]
        best_parent = nearest_idx
        best_new_cost = costs[nearest_idx] + float(np.linalg.norm(new_pt - nodes[nearest_idx]))
        for idx in near_indices:
            i = int(idx)
            cand_cost = costs[i] + float(new_dists[i])
            if cand_cost < best_new_cost and _edge_free(nodes[i], new_pt, is_free_fn, collision_res):
                best_parent = i
                best_new_cost = cand_cost

        nodes.append(new_pt)
        parents.append(best_parent)
        costs.append(best_new_cost)
        new_idx = len(nodes) - 1

        # rewire neighbors through new node when cheaper
        for idx in near_indices:
            i = int(idx)
            cand_cost = best_new_cost + float(new_dists[i])
            if cand_cost < costs[i] and _edge_free(new_pt, nodes[i], is_free_fn, collision_res):
                parents[i] = new_idx
                costs[i] = cand_cost

        goal_dist = float(np.linalg.norm(new_pt - g))
        if goal_dist <= goal_tol and _edge_free(new_pt, g, is_free_fn, collision_res):
            total = best_new_cost + goal_dist
            if total < best_cost:
                best_cost = total
                best_goal_parent = new_idx

    if best_goal_parent is None:
        return None
    return _extract_path(nodes, parents, best_goal_parent, g)


def rrt_star(
    start: Any,
    goal: Any,
    bounds: tuple[Any, Any],
    is_free_fn: Callable[[ArrayF64], bool],
    *,
    step_size: float = 0.5,
    max_iter: int = 1500,
    goal_tol: float = 0.5,
    rewire_radius: float = 1.2,
    goal_bias: float = 0.1,
    collision_res: float = 0.1,
    rng: np.random.Generator | None = None,
) -> ArrayF64 | None:
    """asymptotically optimal rrt* motion planner in r^d."""
    return _rrt_star_impl(
        start,
        goal,
        bounds,
        is_free_fn,
        informed=False,
        step_size=step_size,
        max_iter=max_iter,
        goal_tol=goal_tol,
        rewire_radius=rewire_radius,
        goal_bias=goal_bias,
        collision_res=collision_res,
        rng=rng,
    )


def informed_rrt_star(
    start: Any,
    goal: Any,
    bounds: tuple[Any, Any],
    is_free_fn: Callable[[ArrayF64], bool],
    *,
    step_size: float = 0.5,
    max_iter: int = 1500,
    goal_tol: float = 0.5,
    rewire_radius: float = 1.2,
    goal_bias: float = 0.1,
    collision_res: float = 0.1,
    rng: np.random.Generator | None = None,
) -> ArrayF64 | None:
    """informed rrt* using ellipsoidal sampling after finding an initial path."""
    return _rrt_star_impl(
        start,
        goal,
        bounds,
        is_free_fn,
        informed=True,
        step_size=step_size,
        max_iter=max_iter,
        goal_tol=goal_tol,
        rewire_radius=rewire_radius,
        goal_bias=goal_bias,
        collision_res=collision_res,
        rng=rng,
    )
