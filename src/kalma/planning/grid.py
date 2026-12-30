"""2d 8-connected grid path planners: dijkstra, a*, and jump point search (jps)."""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np

Cell = tuple[int, int]

_SQRT2 = math.sqrt(2.0)
_DIRS: tuple[Cell, ...] = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


def _validate_grid(grid: Any, start: Cell, goal: Cell) -> np.ndarray:
    g = np.asarray(grid, dtype=np.int8)
    if g.ndim != 2:
        raise ValueError(f"grid must be 2d, got shape {g.shape}")
    h, w = g.shape
    for name, cell in (("start", start), ("goal", goal)):
        r, c = cell
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"{name} cell {cell} is out of bounds for shape {g.shape}")
        if g[r, c] != 0:
            raise ValueError(f"{name} cell {cell} is occupied")
    return g


def _is_free(g: np.ndarray, r: int, c: int) -> bool:
    return 0 <= r < g.shape[0] and 0 <= c < g.shape[1] and g[r, c] == 0


def _octile(a: Cell, b: Cell) -> float:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return (dr + dc) + (_SQRT2 - 2.0) * min(dr, dc)


def _reconstruct(came_from: dict[Cell, Cell], goal: Cell) -> list[Cell]:
    path = [goal]
    curr = goal
    while curr in came_from:
        curr = came_from[curr]
        path.append(curr)
    path.reverse()
    return path


def _search(grid: Any, start: Cell, goal: Cell, use_heuristic: bool) -> list[Cell] | None:
    g = _validate_grid(grid, start, goal)
    if start == goal:
        return [start]

    g_score: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    heap: list[tuple[float, float, Cell]] = [(0.0, 0.0, start)]
    closed: set[Cell] = set()

    while heap:
        _, curr_g, curr = heapq.heappop(heap)
        if curr in closed:
            continue
        if curr == goal:
            return _reconstruct(came_from, goal)
        closed.add(curr)
        cr, cc = curr
        for dr, dc in _DIRS:
            nr, nc = cr + dr, cc + dc
            if not _is_free(g, nr, nc):
                continue
            # forbid cutting across obstacle corners
            if dr != 0 and dc != 0:
                if not (_is_free(g, cr + dr, cc) and _is_free(g, cr, cc + dc)):
                    continue
            step = _SQRT2 if (dr != 0 and dc != 0) else 1.0
            cand = curr_g + step
            nxt = (nr, nc)
            if cand < g_score.get(nxt, float("inf")):
                g_score[nxt] = cand
                came_from[nxt] = curr
                h = _octile(nxt, goal) if use_heuristic else 0.0
                heapq.heappush(heap, (cand + h, cand, nxt))
    return None


def dijkstra(grid: Any, start: Cell, goal: Cell) -> list[Cell] | None:
    """shortest 8-connected path on a binary grid using dijkstra."""
    return _search(grid, start, goal, use_heuristic=False)


def astar(grid: Any, start: Cell, goal: Cell) -> list[Cell] | None:
    """shortest 8-connected path on a binary grid using a* with octile heuristic."""
    return _search(grid, start, goal, use_heuristic=True)


def _step_cost(a: Cell, b: Cell) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _can_step(g: np.ndarray, r: int, c: int, dr: int, dc: int) -> bool:
    nr, nc = r + dr, c + dc
    if not _is_free(g, nr, nc):
        return False
    if dr != 0 and dc != 0:
        return _is_free(g, r + dr, c) and _is_free(g, r, c + dc)
    return True


def _jps_neighbors(g: np.ndarray, curr: Cell, parent: Cell | None) -> list[Cell]:
    r, c = curr
    if parent is None:
        return [(dr, dc) for dr, dc in _DIRS if _can_step(g, r, c, dr, dc)]
    dr = int(np.sign(r - parent[0]))
    dc = int(np.sign(c - parent[1]))
    dirs: list[Cell] = []
    if dr != 0 and dc != 0:
        if _can_step(g, r, c, dr, 0):
            dirs.append((dr, 0))
        if _can_step(g, r, c, 0, dc):
            dirs.append((0, dc))
        if _can_step(g, r, c, dr, dc):
            dirs.append((dr, dc))
        # strict no-corner-cutting forces checking diagonals only when corner is open
        if not _is_free(g, r - dr, c) and _is_free(g, r, c + dc) and _can_step(g, r, c, -dr, dc):
            dirs.append((-dr, dc))
        if not _is_free(g, r, c - dc) and _is_free(g, r + dr, c) and _can_step(g, r, c, dr, -dc):
            dirs.append((dr, -dc))
    elif dr != 0:
        if _can_step(g, r, c, dr, 0):
            dirs.append((dr, 0))
        if not _is_free(g, r - dr, c + 1) and _is_free(g, r, c + 1):
            dirs.append((0, 1))
            if _can_step(g, r, c, dr, 1):
                dirs.append((dr, 1))
        if not _is_free(g, r - dr, c - 1) and _is_free(g, r, c - 1):
            dirs.append((0, -1))
            if _can_step(g, r, c, dr, -1):
                dirs.append((dr, -1))
    else:
        if _can_step(g, r, c, 0, dc):
            dirs.append((0, dc))
        if not _is_free(g, r + 1, c - dc) and _is_free(g, r + 1, c):
            dirs.append((1, 0))
            if _can_step(g, r, c, 1, dc):
                dirs.append((1, dc))
        if not _is_free(g, r - 1, c - dc) and _is_free(g, r - 1, c):
            dirs.append((-1, 0))
            if _can_step(g, r, c, -1, dc):
                dirs.append((-1, dc))
    return dirs


def _jump(g: np.ndarray, r: int, c: int, dr: int, dc: int, goal: Cell) -> Cell | None:
    while True:
        if not _can_step(g, r, c, dr, dc):
            return None
        r += dr
        c += dc
        if (r, c) == goal:
            return (r, c)
        if dr != 0 and dc != 0:
            if (not _is_free(g, r - dr, c) and _is_free(g, r, c + dc) and _can_step(g, r, c, -dr, dc)) or (
                not _is_free(g, r, c - dc) and _is_free(g, r + dr, c) and _can_step(g, r, c, dr, -dc)
            ):
                return (r, c)
            if _jump(g, r, c, dr, 0, goal) is not None or _jump(g, r, c, 0, dc, goal) is not None:
                return (r, c)
        elif dr != 0:
            if (not _is_free(g, r - dr, c + 1) and _is_free(g, r, c + 1)) or (
                not _is_free(g, r - dr, c - 1) and _is_free(g, r, c - 1)
            ):
                return (r, c)
        else:
            if (not _is_free(g, r + 1, c - dc) and _is_free(g, r + 1, c)) or (
                not _is_free(g, r - 1, c - dc) and _is_free(g, r - 1, c)
            ):
                return (r, c)


def _expand_jump_path(jumps: list[Cell]) -> list[Cell]:
    full: list[Cell] = [jumps[0]]
    for i in range(1, len(jumps)):
        r, c = full[-1]
        tr, tc = jumps[i]
        while (r, c) != (tr, tc):
            r += int(np.sign(tr - r))
            c += int(np.sign(tc - c))
            full.append((r, c))
    return full


def jps(grid: Any, start: Cell, goal: Cell) -> list[Cell] | None:
    """shortest 8-connected path on a binary grid using jump point search."""
    g = _validate_grid(grid, start, goal)
    if start == goal:
        return [start]

    g_score: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    heap: list[tuple[float, float, Cell]] = [(0.0, 0.0, start)]
    closed: set[Cell] = set()

    while heap:
        _, curr_g, curr = heapq.heappop(heap)
        if curr in closed:
            continue
        if curr == goal:
            return _expand_jump_path(_reconstruct(came_from, goal))
        closed.add(curr)
        parent = came_from.get(curr)
        for dr, dc in _jps_neighbors(g, curr, parent):
            jp = _jump(g, curr[0], curr[1], dr, dc, goal)
            if jp is None or jp in closed:
                continue
            cand = curr_g + _step_cost(curr, jp)
            if cand < g_score.get(jp, float("inf")):
                g_score[jp] = cand
                came_from[jp] = curr
                heapq.heappush(heap, (cand + _octile(jp, goal), cand, jp))
    return None
