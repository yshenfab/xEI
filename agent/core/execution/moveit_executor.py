from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from core.execution.config_values import config_bool
from core.execution.execution_feedback import succeeded
from core.execution.io_adapter import validate_digital_output
from core.runtime.safety import RuntimeSafetyLimits
from core.runtime.skills import MotionGoal


POSE_AXES = frozenset({"x", "y", "z", "roll", "pitch", "yaw"})
DEFAULT_GRIPPER_POSITION_RANGE_M = (0.0, 0.044)


class MotionGoalExecutor(Protocol):
    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        ...


@dataclass
class MoveItExecutor:
    dry_run: bool = True
    real_executor: MotionGoalExecutor | None = None
    workspace_limits: dict[str, tuple[float, float]] | None = None
    gripper_position_range: tuple[float, float] = DEFAULT_GRIPPER_POSITION_RANGE_M

    def __post_init__(self) -> None:
        self.dry_run = config_bool(self.dry_run, "moveit.dry_run")
        self.gripper_position_range = _validated_range(
            self.gripper_position_range, "gripper_position_range"
        )

    def validate_goal(self, goal: MotionGoal) -> None:
        if goal.action == "move_to":
            self._validate_move_to_goal(goal)
        elif goal.action == "move_relative":
            self._validate_relative_goal(goal)
        elif goal.action == "move_joints":
            _joint_positions(goal)
        elif goal.action == "set_gripper":
            self._validate_gripper_goal(goal)
        elif goal.action == "set_do" or (
            goal.action in {"open_gripper", "close_gripper"} and goal.io
        ):
            self._validate_io_goal(goal)
        elif goal.action == "wait":
            self._validate_wait_goal(goal)
        elif goal.action not in {"open_gripper", "close_gripper"}:
            raise ValueError(f"Unsupported MoveIt action: {goal.action}")

        validator = getattr(self.real_executor, "validate_goal", None)
        if callable(validator):
            validator(goal)

    def _validate_move_to_goal(self, goal: MotionGoal) -> None:
        if goal.pose is None:
            raise ValueError("move_to requires pose")
        self._validate_workspace(goal.pose)

    def _validate_relative_goal(self, goal: MotionGoal) -> None:
        if goal.relative is None:
            raise ValueError("move_relative requires relative pose")
        self._validate_pose_values(goal.relative, "Relative pose")

    def _validate_gripper_goal(self, goal: MotionGoal) -> None:
        if goal.gripper_position is None:
            raise ValueError("set_gripper requires gripper_position")
        position = _finite_float(goal.gripper_position, "gripper_position")
        low, high = self.gripper_position_range
        if not low <= position <= high:
            raise ValueError(
                f"gripper_position must be within [{low}, {high}] m"
            )

    @staticmethod
    def _validate_io_goal(goal: MotionGoal) -> None:
        if not goal.io or "channel" not in goal.io or "value" not in goal.io:
            raise ValueError("set_do requires channel and value")
        validate_digital_output(goal.io["channel"], goal.io["value"])

    @staticmethod
    def _validate_wait_goal(goal: MotionGoal) -> None:
        duration = 0 if goal.duration_ms is None else goal.duration_ms
        if isinstance(duration, bool):
            raise ValueError("wait duration_ms must be a non-negative integer")
        numeric_duration = _finite_float(duration, "wait duration_ms")
        if not numeric_duration.is_integer() or numeric_duration < 0.0:
            raise ValueError("wait duration_ms must be a non-negative integer")

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        self.validate_goal(goal)
        if self.dry_run:
            return succeeded(f"dry-run {goal.action}", action=goal.action, backend="moveit_dry_run")
        return self._execute_real(goal)

    def _execute_real(self, goal: MotionGoal) -> dict[str, Any]:
        if self.real_executor is None:
            raise NotImplementedError("Connect this adapter to MoveIt/ROS controller before disabling dry_run.")
        return self.real_executor.execute(goal)

    def _validate_workspace(self, pose: dict[str, float]) -> None:
        self._validate_pose_values(pose, "Pose")
        missing_translation = {"x", "y", "z"} - set(pose)
        if missing_translation:
            raise ValueError(
                "Pose must contain x, y, and z; missing "
                + ", ".join(sorted(missing_translation))
            )
        workspace_limits = self.workspace_limits or RuntimeSafetyLimits.from_config({}).workspace
        for axis, (low, high) in workspace_limits.items():
            value = pose.get(axis)
            if value is None:
                continue
            numeric_value = float(value)
            if numeric_value < low or numeric_value > high:
                raise ValueError(f"Pose axis {axis}={numeric_value:.3f} is outside workspace [{low:.3f}, {high:.3f}]")

    @staticmethod
    def _validate_pose_values(pose: dict[str, float], label: str) -> None:
        if not isinstance(pose, dict):
            raise ValueError(f"{label} must be an object")
        unknown = set(pose) - POSE_AXES
        if unknown:
            raise ValueError(
                f"{label} contains unsupported axes: {', '.join(sorted(unknown))}"
            )
        for axis, value in pose.items():
            _finite_float(value, f"{label} axis {axis}")


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _validated_range(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must contain [low, high]")
    low = _finite_float(value[0], f"{name}[0]")
    high = _finite_float(value[1], f"{name}[1]")
    if low >= high:
        raise ValueError(f"{name} must contain low < high")
    return low, high


def _joint_positions(goal: MotionGoal) -> list[float]:
    values = goal.joint_positions
    if not isinstance(values, list) or len(values) != 7:
        raise ValueError("move_joints requires seven joint_positions")
    return [
        _finite_float(value, f"joint_positions[{index}]")
        for index, value in enumerate(values)
    ]
