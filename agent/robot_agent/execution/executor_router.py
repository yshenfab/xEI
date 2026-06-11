from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from robot_agent.execution.execution_feedback import failed
from robot_agent.runtime.skills import MotionGoal


class MotionGoalExecutor(Protocol):
    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        ...


@dataclass
class MotionExecutorRouter:
    """Route runtime goals to arm, slide, or navigation executors."""

    arm_executor: MotionGoalExecutor
    left_arm_executor: MotionGoalExecutor | None = None
    right_arm_executor: MotionGoalExecutor | None = None
    bimanual_arm_executor: MotionGoalExecutor | None = None
    slide_executor: MotionGoalExecutor | None = None
    base_executor: MotionGoalExecutor | None = None
    nav_executor: MotionGoalExecutor | None = None

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.action.startswith("slide_"):
            if self.slide_executor is None:
                return failed("Slide executor is not configured", action=goal.action, backend="router", status="unsupported")
            return self.slide_executor.execute(goal)
        if goal.action.startswith("base_"):
            if self.base_executor is None:
                return failed("Mobile base executor is not configured", action=goal.action, backend="router", status="unsupported")
            return self.base_executor.execute(goal)
        if goal.action.startswith("nav_") or goal.action == "stop_navigation":
            if self.nav_executor is None:
                return failed("Navigation executor is not configured", action=goal.action, backend="router", status="unsupported")
            return self.nav_executor.execute(goal)
        return self._execute_arm_goal(goal)

    def _execute_arm_goal(self, goal: MotionGoal) -> dict[str, Any]:
        arm_side = (goal.metadata or {}).get("arm_side")
        if arm_side == "left" and self.left_arm_executor is not None:
            return self.left_arm_executor.execute(goal)
        if arm_side == "right" and self.right_arm_executor is not None:
            return self.right_arm_executor.execute(goal)
        if arm_side == "both" and self.bimanual_arm_executor is not None:
            return self.bimanual_arm_executor.execute(goal)
        return self.arm_executor.execute(goal)
