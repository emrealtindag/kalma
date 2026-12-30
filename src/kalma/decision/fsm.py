"""generic finite state machine with guarded transitions and lifecycle hooks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Transition:
    src: str
    dst: str
    guard: Callable[[Any], bool]


class StateMachine:
    """deterministic finite state machine."""

    def __init__(self, initial_state: str) -> None:
        self._state = initial_state
        self._states: set[str] = {initial_state}
        self._transitions: dict[str, list[Transition]] = {}
        self._on_enter: dict[str, Callable[[Any], None]] = {}
        self._on_exit: dict[str, Callable[[Any], None]] = {}

    @property
    def state(self) -> str:
        return self._state

    def add_state(
        self,
        name: str,
        *,
        on_enter: Callable[[Any], None] | None = None,
        on_exit: Callable[[Any], None] | None = None,
    ) -> None:
        self._states.add(name)
        if on_enter is not None:
            self._on_enter[name] = on_enter
        if on_exit is not None:
            self._on_exit[name] = on_exit

    def add_transition(self, src: str, dst: str, guard: Callable[[Any], bool]) -> None:
        if src not in self._states or dst not in self._states:
            raise ValueError(f"unknown state in transition '{src}' -> '{dst}'")
        self._transitions.setdefault(src, []).append(Transition(src, dst, guard))

    def step(self, context: Any = None) -> str:
        """evaluate outgoing guards for the current state and fire the first match."""
        for trans in self._transitions.get(self._state, []):
            if trans.guard(context):
                exit_hook = self._on_exit.get(self._state)
                if exit_hook is not None:
                    exit_hook(context)
                self._state = trans.dst
                enter_hook = self._on_enter.get(self._state)
                if enter_hook is not None:
                    enter_hook(context)
                break
        return self._state
