from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from core.execution.execution_feedback import failed
from core.runtime.skills import MotionGoal


class MotionGoalExecutor(Protocol):
    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        ...


@dataclass
class MotionExecutorRouter:
    """Route runtime goals to arm, slide, camera, or Nav2 executors."""

    arm_executor: MotionGoalExecutor
    left_arm_executor: MotionGoalExecutor | None = None
    right_arm_executor: MotionGoalExecutor | None = None
    bimanual_arm_executor: MotionGoalExecutor | None = None
    slide_executor: MotionGoalExecutor | None = None
    nav_executor: MotionGoalExecutor | None = None
    camera_executor: MotionGoalExecutor | None = None

    def validate_goal(self, goal: MotionGoal) -> None:
        """Reject goals for capabilities that have no configured executor.

        Runtime precheck calls this before the operator is asked to confirm a
        plan.  ``execute`` still performs the same checks so direct callers
        remain safe.
        """

        executor = self._executor_for_goal(goal)
        validator = getattr(executor, "validate_goal", None)
        if callable(validator):
            validator(goal)

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        try:
            executor = self._executor_for_goal(goal)
        except ValueError as exc:
            return failed(
                str(exc),
                action=goal.action,
                backend="router",
                status="unsupported",
            )
        return executor.execute(goal)

    def _executor_for_goal(self, goal: MotionGoal) -> MotionGoalExecutor:
        capability = self._capability_executor(goal.action)
        if capability is not None:
            executor, unavailable_message = capability
            return _require_executor(executor, unavailable_message)
        return self._arm_executor_for_goal(goal)

    def _capability_executor(
        self, action: str
    ) -> tuple[MotionGoalExecutor | None, str] | None:
        if action == "capture_image":
            return self.camera_executor, "Camera executor is not configured"
        if action.startswith("slide_"):
            return self.slide_executor, "Slide executor is not configured"
        if (
            action.startswith("base_")
            or action.startswith("nav_")
            or action == "stop_navigation"
        ):
            return self.nav_executor, "Navigation executor is not configured"
        return None

    def _arm_executor_for_goal(self, goal: MotionGoal) -> MotionGoalExecutor:
        arm_side = (goal.metadata or {}).get("arm_side")
        if arm_side == "left" and self.left_arm_executor is not None:
            return self.left_arm_executor
        if arm_side == "right" and self.right_arm_executor is not None:
            return self.right_arm_executor
        if arm_side != "both":
            return self.arm_executor
        if self.bimanual_arm_executor is not None:
            return self.bimanual_arm_executor
        raise ValueError(
            "Coordinated bimanual execution is not configured; "
            "provide explicit left/right goals instead"
        )


def _require_executor(
    executor: MotionGoalExecutor | None, unavailable_message: str
) -> MotionGoalExecutor:
    if executor is None:
        raise ValueError(unavailable_message)
    return executor
