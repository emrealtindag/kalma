"""fixed-capacity ring buffer and weighted graph containers."""

from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class RingBuffer(Generic[T]):
    """fixed-capacity circular buffer overwriting oldest elements when full."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._cap = int(capacity)
        self._buf: list[T | None] = [None] * self._cap
        self._head = 0
        self._size = 0

    @property
    def capacity(self) -> int:
        return self._cap

    @property
    def is_full(self) -> bool:
        return self._size == self._cap

    def __len__(self) -> int:
        return self._size

    def push(self, item: T) -> None:
        self._buf[self._head] = item
        self._head = (self._head + 1) % self._cap
        if self._size < self._cap:
            self._size += 1

    def to_list(self) -> list[T]:
        if self._size == 0:
            return []
        start = (self._head - self._size) % self._cap
        out: list[T] = []
        for i in range(self._size):
            val = self._buf[(start + i) % self._cap]
            out.append(val)  # type: ignore[arg-type]
        return out


class WeightedGraph(Generic[T]):
    """adjacency-list weighted graph (directed or undirected)."""

    def __init__(self, *, directed: bool = False) -> None:
        self._directed = directed
        self._adj: dict[T, list[tuple[T, float]]] = {}

    def add_edge(self, u: T, v: T, weight: float = 1.0) -> None:
        self._adj.setdefault(u, []).append((v, float(weight)))
        if self._directed:
            self._adj.setdefault(v, [])
        else:
            self._adj.setdefault(v, []).append((u, float(weight)))

    def neighbors(self, u: T) -> list[tuple[T, float]]:
        return list(self._adj.get(u, []))

    def nodes(self) -> list[T]:
        return list(self._adj.keys())
