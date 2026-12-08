from __future__ import annotations

import math

from open.config import AgentConfig
from core.execution.camera_executor import CameraCaptureExecutor
from core.execution.config_values import config_bool
from core.execution.executor_router import MotionExecutorRouter
from core.execution.moveit_executor import MoveItExecutor
from core.execution.nav2_executor import Nav2Executor
from core.execution.slide_executor import RosSlideExecutor
from core.runtime.safety import RuntimeSafetyLimits


def build_motion_executor_router(
    config: AgentConfig,
    *,
    arm_executor: object | None = None,
    camera_executor: object | None = None,
    dry_run: bool | None = None,
) -> MotionExecutorRouter:
    resolved_dry_run = config_bool(
        config.dry_run if dry_run is None else dry_run,
        "dry_run",
    )
    if not resolved_dry_run and arm_executor is None:
        raise ValueError(
            "live arm execution requires an injected control-authority executor"
        )
    workspace_limits = RuntimeSafetyLimits.from_config(config.safety_limits).workspace
    moveit_config = config.ros2_config.get("moveit", {})
    gripper_range = _gripper_position_range(moveit_config)
    left_arm_executor = MoveItExecutor(
        dry_run=resolved_dry_run,
        workspace_limits=workspace_limits,
        gripper_position_range=gripper_range,
    )
    right_arm_executor = MoveItExecutor(
        dry_run=resolved_dry_run,
        workspace_limits=workspace_limits,
        gripper_position_range=gripper_range,
    )
    default_side = _arm_side(
        moveit_config.get("default_side", "right")
    )
    default_arm_executor = left_arm_executor if default_side == "left" else right_arm_executor
    return MotionExecutorRouter(
        arm_executor=arm_executor or default_arm_executor,
        left_arm_executor=None if arm_executor is not None else left_arm_executor,
        right_arm_executor=None if arm_executor is not None else right_arm_executor,
        slide_executor=RosSlideExecutor.from_config(
            config.ros2_config.get("slide", {}),
            dry_run=_component_dry_run(
                resolved_dry_run, config.ros2_config.get("slide", {})
            ),
        ),
        nav_executor=Nav2Executor.from_config(
            config.ros2_config.get("navigation", {}),
            dry_run=_component_dry_run(
                resolved_dry_run, config.ros2_config.get("navigation", {})
            ),
        ),
        camera_executor=camera_executor or CameraCaptureExecutor(dry_run=resolved_dry_run),
    )


def _component_dry_run(global_dry_run: bool, data: dict) -> bool:
    """A global dry-run disables everything; live mode still honors each device."""

    return global_dry_run or config_bool(data.get("dry_run", False), "dry_run")


def _arm_side(value: object) -> str:
    if not isinstance(value, str) or value.strip().lower() not in {"left", "right"}:
        raise ValueError("moveit.default_side must be left or right")
    return value.strip().lower()


def _gripper_position_range(data: dict) -> tuple[float, float]:
    opened = data.get("gripper_open_position", 0.044)
    closed = data.get("gripper_closed_position", 0.0)
    if isinstance(opened, bool) or isinstance(closed, bool):
        raise ValueError("MoveIt gripper positions must be finite")
    try:
        values = (float(opened), float(closed))
    except (TypeError, ValueError):
        raise ValueError("MoveIt gripper positions must be finite") from None
    if not all(math.isfinite(value) for value in values):
        raise ValueError("MoveIt gripper positions must be finite")
    if values[0] == values[1]:
        raise ValueError("MoveIt gripper open and closed positions must differ")
    return min(values), max(values)
