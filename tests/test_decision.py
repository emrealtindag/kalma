"""unit tests for kalma.decision."""

from kalma.decision import (
    Action,
    Condition,
    Inverter,
    Parallel,
    Retry,
    Selector,
    Sequence,
    StateMachine,
    Status,
)


def test_fsm_transitions_and_hooks() -> None:
    log: list[str] = []
    fsm = StateMachine("idle")
    fsm.add_state("idle", on_exit=lambda _: log.append("exit_idle"))
    fsm.add_state("arm", on_enter=lambda _: log.append("enter_arm"), on_exit=lambda _: log.append("exit_arm"))
    fsm.add_state("fly", on_enter=lambda _: log.append("enter_fly"))
    fsm.add_transition("idle", "arm", lambda ctx: ctx["ready"])
    fsm.add_transition("arm", "fly", lambda ctx: ctx["takeoff"])

    assert fsm.step({"ready": False, "takeoff": False}) == "idle"
    assert fsm.step({"ready": True, "takeoff": False}) == "arm"
    assert fsm.step({"ready": True, "takeoff": True}) == "fly"
    assert log == ["exit_idle", "enter_arm", "exit_arm", "enter_fly"]


def test_behavior_tree_composites_and_decorators() -> None:
    ctx = {"battery_ok": True, "attempts": 0}

    def flaky(_: dict[str, object]) -> Status:
        ctx["attempts"] = int(ctx["attempts"]) + 1
        return Status.SUCCESS if int(ctx["attempts"]) >= 3 else Status.FAILURE

    tree = Sequence(
        [
            Condition(lambda c: bool(c["battery_ok"])),
            Inverter(Condition(lambda c: not bool(c["battery_ok"]))),
            Retry(Action(flaky), max_attempts=3),
            Selector([Condition(lambda _: False), Action(lambda _: Status.SUCCESS)]),
            Parallel([Action(lambda _: Status.SUCCESS), Action(lambda _: Status.FAILURE)], success_threshold=1),
        ]
    )
    assert tree.tick(ctx) is Status.SUCCESS
    assert ctx["attempts"] == 3

    ctx["battery_ok"] = False
    assert tree.tick(ctx) is Status.FAILURE
