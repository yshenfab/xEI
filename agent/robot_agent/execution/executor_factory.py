from __future__ import annotations

from robot_agent.config import AgentConfig
from robot_agent.execution.executor_router import MotionExecutorRouter
from robot_agent.execution.mobile_base_executor import MobileBaseExecutor
from robot_agent.execution.moveit_executor import MoveItExecutor
from robot_agent.execution.nav2_executor import Nav2Executor
from robot_agent.execution.slide_executor import RosSlideExecutor
from robot_agent.runtime.safety import RuntimeSafetyLimits


def build_motion_executor_router(
    config: AgentConfig,
    *,
    arm_executor: object | None = None,
    dry_run: bool | None = None,
) -> MotionExecutorRouter:
    resolved_dry_run = config.dry_run if dry_run is None else dry_run
    workspace_limits = RuntimeSafetyLimits.from_config(config.safety_limits).workspace
    left_arm_executor = MoveItExecutor(dry_run=resolved_dry_run, workspace_limits=workspace_limits)
    right_arm_executor = MoveItExecutor(dry_run=resolved_dry_run, workspace_limits=workspace_limits)
    default_side = str(config.ros2_config.get("moveit", {}).get("default_side", "right"))
    default_arm_executor = left_arm_executor if default_side == "left" else right_arm_executor
    return MotionExecutorRouter(
        arm_executor=arm_executor or default_arm_executor,
        left_arm_executor=None if arm_executor is not None else left_arm_executor,
        right_arm_executor=None if arm_executor is not None else right_arm_executor,
        slide_executor=RosSlideExecutor.from_config(config.ros2_config.get("slide", {}), dry_run=resolved_dry_run),
        base_executor=MobileBaseExecutor.from_config(config.ros2_config.get("mobile_base", {}), dry_run=resolved_dry_run),
        nav_executor=Nav2Executor.from_config(config.ros2_config.get("navigation", {}), dry_run=resolved_dry_run),
    )
