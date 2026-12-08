from __future__ import annotations

from typing import Any, Iterable, Protocol, runtime_checkable

from open.interfaces.types import (
    ExecutionResultDict,
    HealthStatusDict,
    InterfaceValidationError,
    MotionGoalDict,
    failure_result,
    normalize_execution_result,
    normalize_motion_goal,
    success_result,
)


@runtime_checkable
class ExecutorProtocol(Protocol):
    """Minimum public contract for a custom MotionGoal executor."""

    def execute(self, goal: MotionGoalDict) -> ExecutionResultDict:
        """Execute exactly one MotionGoal and return a normalized execution result."""
        raise NotImplementedError


class BaseExecutor:
    """Convenience base class for user-defined executors.

    Subclasses usually only override `handle_goal`. Leave `supported_actions`
    empty to accept every action, or set it to a concrete allow-list.
    """

    name = "base_executor"
    supported_actions: set[str] = set()

    def execute(self, goal: MotionGoalDict) -> ExecutionResultDict:
        normalized_goal = normalize_motion_goal(goal)
        action = normalized_goal["action"]
        if self.supported_actions and action not in self.supported_actions:
            return failure_result(
                f"{self.name} does not support action {action!r}",
                status="unsupported",
                action=action,
                executor=self.name,
            )
        try:
            return normalize_execution_result(self.handle_goal(normalized_goal))
        except Exception as exc:  # pragma: no cover - defensive boundary for user plugins
            return failure_result(str(exc), status="exception", action=action, executor=self.name)

    def handle_goal(self, goal: MotionGoalDict) -> ExecutionResultDict:
        raise NotImplementedError("override handle_goal() or execute() in your executor")

    def execute_many(self, goals: Iterable[MotionGoalDict], *, stop_on_failure: bool = True) -> list[ExecutionResultDict]:
        results: list[ExecutionResultDict] = []
        for goal in goals:
            result = self.execute(goal)
            results.append(result)
            if stop_on_failure and not result["ok"]:
                break
        return results

    def health(self) -> HealthStatusDict:
        return {"ok": True, "status": "ready", "message": f"{self.name} is ready", "details": {}}

    def close(self) -> None:
        return None


class DryRunExecutor(BaseExecutor):
    """Executor that accepts goals and records them without moving hardware."""

    name = "dry_run_executor"

    def __init__(self, *, supported_actions: Iterable[str] | None = None):
        self.supported_actions = set(supported_actions or [])
        self.history: list[MotionGoalDict] = []

    def handle_goal(self, goal: MotionGoalDict) -> ExecutionResultDict:
        self.history.append(goal)
        return success_result("dry-run accepted goal", action=goal["action"], goal=dict(goal), executor=self.name)


def ensure_executor(executor: Any) -> ExecutorProtocol:
    execute = getattr(executor, "execute", None)
    if not callable(execute):
        raise InterfaceValidationError("executor must provide execute(goal)")
    return executor


def executor_health(executor: Any) -> HealthStatusDict:
    health = getattr(executor, "health", None)
    if callable(health):
        try:
            result = health()
            if not isinstance(result, dict):
                raise InterfaceValidationError("executor health result must be an object")
            if not isinstance(result.get("ok"), bool):
                raise InterfaceValidationError("executor health ok must be a boolean")
            details = result.get("details", {})
            if not isinstance(details, dict):
                raise InterfaceValidationError("executor health details must be an object")
            return {
                "ok": result["ok"],
                "status": str(result.get("status", "ready")),
                "message": str(result.get("message", "ready")),
                "details": dict(details),
            }
        except Exception as exc:
            return {
                "ok": False,
                "status": "error",
                "message": f"executor health check failed: {exc}",
                "details": {},
            }
    return {"ok": True, "status": "ready", "message": "executor has no health hook", "details": {}}


def execute_goal(executor: ExecutorProtocol, goal: MotionGoalDict) -> ExecutionResultDict:
    ensure_executor(executor)
    normalized_goal = normalize_motion_goal(goal)
    return normalize_execution_result(executor.execute(normalized_goal))


def execute_goals(
    executor: ExecutorProtocol,
    goals: Iterable[MotionGoalDict],
    *,
    stop_on_failure: bool = True,
) -> list[ExecutionResultDict]:
    results: list[ExecutionResultDict] = []
    for goal in goals:
        result = execute_goal(executor, goal)
        results.append(result)
        if stop_on_failure and not result["ok"]:
            break
    return results
