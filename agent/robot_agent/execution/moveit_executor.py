from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from robot_agent.execution.execution_feedback import succeeded
from robot_agent.runtime.safety import RuntimeSafetyLimits
from robot_agent.runtime.skills import MotionGoal


class MotionGoalExecutor(Protocol):
    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        ...


@dataclass
class MoveItExecutor:
    dry_run: bool = True
    real_executor: MotionGoalExecutor | None = None
    workspace_limits: dict[str, tuple[float, float]] | None = None

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.pose:
            self._validate_workspace(goal.pose)
        if self.dry_run:
            return succeeded(f"dry-run {goal.action}", action=goal.action, backend="moveit_dry_run")
        return self._execute_real(goal)

    def _execute_real(self, goal: MotionGoal) -> dict[str, Any]:
        if self.real_executor is None:
            raise NotImplementedError("Connect this adapter to MoveIt/ROS controller before disabling dry_run.")
        return self.real_executor.execute(goal)

    def _validate_workspace(self, pose: dict[str, float]) -> None:
        workspace_limits = self.workspace_limits or RuntimeSafetyLimits.from_config({}).workspace
        for axis, (low, high) in workspace_limits.items():
            value = pose.get(axis)
            if value is None:
                continue
            if value < low or value > high:
                raise ValueError(f"Pose axis {axis}={value:.3f} is outside workspace [{low:.3f}, {high:.3f}]")
