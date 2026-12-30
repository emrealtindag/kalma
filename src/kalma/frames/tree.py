"""lightweight static/dynamic coordinate frame graph."""

from __future__ import annotations

from collections import deque
from typing import Any

from kalma.core.exceptions import FrameError
from kalma.core.types import ArrayF64
from kalma.lie.se3 import SE3


class FrameTree:
    """undirected transform graph storing se(3) edges between named frames."""

    def __init__(self) -> None:
        self._edges: dict[str, dict[str, SE3]] = {}

    def set_transform(self, parent: str, child: str, t_parent_child: SE3) -> None:
        """register transform mapping points from child frame into parent frame."""
        if not parent or not child:
            raise FrameError("frame names must be non-empty strings")
        if parent == child:
            raise FrameError(f"cannot set self-transform for frame '{parent}'")
        self._edges.setdefault(parent, {})[child] = t_parent_child
        self._edges.setdefault(child, {})[parent] = t_parent_child.inverse()

    def frames(self) -> list[str]:
        return sorted(self._edges.keys())

    def transform(self, target: str, source: str) -> SE3:
        """return se(3) transform mapping points from source frame into target frame."""
        if target == source:
            if target not in self._edges and self._edges:
                raise FrameError(f"unknown frame '{target}'")
            return SE3.identity()
        if source not in self._edges:
            raise FrameError(f"unknown source frame '{source}'")
        if target not in self._edges:
            raise FrameError(f"unknown target frame '{target}'")

        # bfs from target toward source so accumulated edge is T_target_current
        visited: set[str] = {target}
        queue: deque[tuple[str, SE3]] = deque([(target, SE3.identity())])
        while queue:
            curr, t_target_curr = queue.popleft()
            for nxt, t_curr_nxt in self._edges[curr].items():
                if nxt in visited:
                    continue
                t_target_nxt = t_target_curr @ t_curr_nxt
                if nxt == source:
                    return t_target_nxt
                visited.add(nxt)
                queue.append((nxt, t_target_nxt))

        raise FrameError(f"no transform path from '{source}' to '{target}'")

    def transform_point(self, point: Any, target: str, source: str) -> ArrayF64:
        """transform a 3d point expressed in source frame into target frame."""
        return self.transform(target, source).act(point)
