"""composable behavior tree primitives."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import Any


class Status(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    RUNNING = "running"


class BTNode(ABC):
    @abstractmethod
    def tick(self, context: Any = None) -> Status:
        """execute one tick of the node."""


class Action(BTNode):
    def __init__(self, fn: Callable[[Any], Status]) -> None:
        self._fn = fn

    def tick(self, context: Any = None) -> Status:
        return self._fn(context)


class Condition(BTNode):
    def __init__(self, predicate: Callable[[Any], bool]) -> None:
        self._predicate = predicate

    def tick(self, context: Any = None) -> Status:
        return Status.SUCCESS if self._predicate(context) else Status.FAILURE


class Sequence(BTNode):
    """ticks children in order; succeeds only if all children succeed."""

    def __init__(self, children: list[BTNode]) -> None:
        self.children = list(children)

    def tick(self, context: Any = None) -> Status:
        for child in self.children:
            status = child.tick(context)
            if status is not Status.SUCCESS:
                return status
        return Status.SUCCESS


class Selector(BTNode):
    """ticks children in order; succeeds on first child that succeeds."""

    def __init__(self, children: list[BTNode]) -> None:
        self.children = list(children)

    def tick(self, context: Any = None) -> Status:
        for child in self.children:
            status = child.tick(context)
            if status is not Status.FAILURE:
                return status
        return Status.FAILURE


class Parallel(BTNode):
    """ticks all children; succeeds when success_threshold children succeed."""

    def __init__(self, children: list[BTNode], *, success_threshold: int | None = None) -> None:
        self.children = list(children)
        self.success_threshold = len(self.children) if success_threshold is None else int(success_threshold)

    def tick(self, context: Any = None) -> Status:
        successes = 0
        failures = 0
        for child in self.children:
            status = child.tick(context)
            if status is Status.SUCCESS:
                successes += 1
            elif status is Status.FAILURE:
                failures += 1
        if successes >= self.success_threshold:
            return Status.SUCCESS
        if failures > len(self.children) - self.success_threshold:
            return Status.FAILURE
        return Status.RUNNING


class Inverter(BTNode):
    def __init__(self, child: BTNode) -> None:
        self.child = child

    def tick(self, context: Any = None) -> Status:
        status = self.child.tick(context)
        if status is Status.SUCCESS:
            return Status.FAILURE
        if status is Status.FAILURE:
            return Status.SUCCESS
        return Status.RUNNING


class Retry(BTNode):
    def __init__(self, child: BTNode, max_attempts: int) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.child = child
        self.max_attempts = int(max_attempts)

    def tick(self, context: Any = None) -> Status:
        for _ in range(self.max_attempts):
            status = self.child.tick(context)
            if status is not Status.FAILURE:
                return status
        return Status.FAILURE
