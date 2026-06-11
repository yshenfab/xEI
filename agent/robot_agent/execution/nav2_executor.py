from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from robot_agent.execution.execution_feedback import failed, succeeded
from robot_agent.execution.ros_client import RosExecutorBase
from robot_agent.runtime.skills import MotionGoal


@dataclass(frozen=True)
class Nav2ExecutorConfig:
    action_name: str = "/navigate_to_pose"
    default_frame: str = "map"
    server_timeout_s: float = 3.0
    result_timeout_s: float = 120.0

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None) -> "Nav2ExecutorConfig":
        data = data or {}
        return cls(
            action_name=str(data.get("action_name", cls.action_name)),
            default_frame=str(data.get("default_frame", cls.default_frame)),
            server_timeout_s=float(data.get("server_timeout_s", cls.server_timeout_s)),
            result_timeout_s=float(data.get("result_timeout_s", cls.result_timeout_s)),
        )


class Nav2Executor(RosExecutorBase):
    """Execute navigation goals through Nav2 NavigateToPose."""

    def __init__(self, *, config: Nav2ExecutorConfig | None = None, dry_run: bool = True):
        super().__init__(node_name="robot_agent_nav2_executor")
        self.config = config or Nav2ExecutorConfig()
        self.dry_run = dry_run
        self._client = None

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None, *, dry_run: bool | None = None) -> "Nav2Executor":
        data = data or {}
        resolved_dry_run = bool(data.get("dry_run", True)) if dry_run is None else dry_run
        return cls(config=Nav2ExecutorConfig.from_config(data), dry_run=resolved_dry_run)

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.action == "nav_to_pose":
            return self._navigate_to_pose(goal)
        if goal.action == "stop_navigation":
            return failed("stop_navigation is not implemented yet", action=goal.action, backend="nav2", status="unsupported")
        return failed(f"Unsupported navigation action: {goal.action}", action=goal.action, backend="nav2", status="unsupported")

    def _navigate_to_pose(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.pose is None:
            return failed("nav_to_pose requires pose", action=goal.action, backend="nav2")
        frame_id = str((goal.metadata or {}).get("frame_id", self.config.default_frame))
        pose = goal.pose
        if self.dry_run:
            return succeeded("dry-run Nav2 NavigateToPose", action=goal.action, backend="nav2_dry_run", pose=pose, frame_id=frame_id)

        try:
            rclpy, NavigateToPose = self._ensure_imports()
            node = self._ensure_node(rclpy)
            client = self._action_client(action_type=NavigateToPose, action_name=self.config.action_name, cache_attr="_client")
            if not client.wait_for_server(timeout_sec=self.config.server_timeout_s):
                return failed(
                    f"Nav2 action server {self.config.action_name} is not available",
                    action=goal.action,
                    backend="nav2",
                    status="timeout",
                )
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose.header.frame_id = frame_id
            goal_msg.pose.header.stamp = node.get_clock().now().to_msg()
            goal_msg.pose.pose.position.x = float(pose.get("x", 0.0))
            goal_msg.pose.pose.position.y = float(pose.get("y", 0.0))
            goal_msg.pose.pose.position.z = float(pose.get("z", 0.0))
            qz, qw = _yaw_to_quaternion(float(pose.get("yaw", 0.0)))
            goal_msg.pose.pose.orientation.z = qz
            goal_msg.pose.pose.orientation.w = qw

            send_future = client.send_goal_async(goal_msg)
            goal_handle = self._spin_until_future_complete(send_future, timeout_s=self.config.server_timeout_s)
            if goal_handle is None or not goal_handle.accepted:
                return failed("Nav2 NavigateToPose goal rejected", action=goal.action, backend="nav2", status="rejected", pose=pose)

            result_future = goal_handle.get_result_async()
            result = self._spin_until_future_complete(result_future, timeout_s=self.config.result_timeout_s)
            if result is None:
                return failed("Nav2 NavigateToPose timed out", action=goal.action, backend="nav2", status="timeout", pose=pose)
            status_code = int(result.status)
            if status_code != 4:
                return failed(
                    "Nav2 NavigateToPose did not succeed",
                    action=goal.action,
                    backend="nav2",
                    status="failed",
                    pose=pose,
                    status_code=status_code,
                )
            return succeeded("Nav2 NavigateToPose complete", action=goal.action, backend="nav2", pose=pose, status_code=status_code)
        except Exception as exc:
            return failed(str(exc), action=goal.action, backend="nav2")

    def close(self) -> None:
        super().close()
        self._client = None

    @staticmethod
    def _ensure_imports() -> tuple[Any, Any]:
        import rclpy
        from nav2_msgs.action import NavigateToPose

        return rclpy, NavigateToPose


def _yaw_to_quaternion(yaw: float) -> tuple[float, float]:
    return math.sin(yaw * 0.5), math.cos(yaw * 0.5)
