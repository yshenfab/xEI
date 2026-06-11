from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from robot_agent.execution.execution_feedback import failed, succeeded
from robot_agent.execution.ros_client import RosExecutorBase
from robot_agent.runtime.skills import MotionGoal


@dataclass(frozen=True)
class RosSlideExecutorConfig:
    action_name: str = "/linear_slide/move"
    stop_service: str = "/linear_slide/stop"
    default_velocity_mm_s: float = 10.0
    default_acceleration_mm_s2: float = 50.0
    default_deceleration_mm_s2: float = 50.0
    move_timeout_s: float = 20.0
    server_timeout_s: float = 3.0
    result_timeout_s: float = 120.0

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None) -> "RosSlideExecutorConfig":
        data = data or {}
        return cls(
            action_name=str(data.get("action_name", cls.action_name)),
            stop_service=str(data.get("stop_service", cls.stop_service)),
            default_velocity_mm_s=float(data.get("default_velocity_mm_s", cls.default_velocity_mm_s)),
            default_acceleration_mm_s2=float(data.get("default_acceleration_mm_s2", cls.default_acceleration_mm_s2)),
            default_deceleration_mm_s2=float(data.get("default_deceleration_mm_s2", cls.default_deceleration_mm_s2)),
            move_timeout_s=float(data.get("move_timeout_s", cls.move_timeout_s)),
            server_timeout_s=float(data.get("server_timeout_s", cls.server_timeout_s)),
            result_timeout_s=float(data.get("result_timeout_s", cls.result_timeout_s)),
        )


class RosSlideExecutor(RosExecutorBase):
    """Execute linear-slide goals through the openei_slide_driver ROS2 action."""

    def __init__(self, *, config: RosSlideExecutorConfig | None = None, dry_run: bool = True):
        super().__init__(node_name="robot_agent_slide_executor")
        self.config = config or RosSlideExecutorConfig()
        self.dry_run = dry_run
        self._client = None
        self._stop_client = None

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None, *, dry_run: bool | None = None) -> "RosSlideExecutor":
        data = data or {}
        resolved_dry_run = bool(data.get("dry_run", True)) if dry_run is None else dry_run
        return cls(config=RosSlideExecutorConfig.from_config(data), dry_run=resolved_dry_run)

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.action == "slide_move_abs":
            return self._send_move(goal, command="move_abs")
        if goal.action == "slide_move_rel":
            return self._send_move(goal, command="move_rel")
        if goal.action == "slide_home":
            return self._send_move(goal, command="home")
        if goal.action == "slide_stop":
            return self._stop(goal)
        return failed(f"Unsupported slide action: {goal.action}", action=goal.action, backend="ros_slide", status="unsupported")

    def _send_move(self, goal: MotionGoal, *, command: str) -> dict[str, Any]:
        metadata = goal.metadata or {}
        target_mm = float(metadata.get("position_mm", metadata.get("target_mm", 0.0)))
        delta_mm = float(metadata.get("delta_mm", 0.0))
        if self.dry_run:
            return succeeded(
                f"dry-run ROS slide {command}",
                action=goal.action,
                backend="ros_slide_dry_run",
                command=command,
                target_mm=target_mm,
                delta_mm=delta_mm,
            )
        try:
            rclpy, SlideMove = self._ensure_imports()
            self._ensure_node(rclpy)
            client = self._action_client(action_type=SlideMove, action_name=self.config.action_name, cache_attr="_client")
            if not client.wait_for_server(timeout_sec=self.config.server_timeout_s):
                return failed(
                    f"slide action server {self.config.action_name} is not available",
                    action=goal.action,
                    backend="ros_slide",
                    status="timeout",
                )
            goal_msg = SlideMove.Goal()
            goal_msg.command = command
            goal_msg.target_mm = target_mm
            goal_msg.delta_mm = delta_mm
            goal_msg.velocity_mm_s = float(metadata.get("velocity_mm_s", self.config.default_velocity_mm_s))
            goal_msg.acceleration_mm_s2 = float(metadata.get("acceleration_mm_s2", self.config.default_acceleration_mm_s2))
            goal_msg.deceleration_mm_s2 = float(metadata.get("deceleration_mm_s2", self.config.default_deceleration_mm_s2))
            goal_msg.timeout_s = float(metadata.get("timeout_s", self.config.move_timeout_s))

            send_future = client.send_goal_async(goal_msg)
            goal_handle = self._spin_until_future_complete(send_future, timeout_s=self.config.server_timeout_s)
            if goal_handle is None or not goal_handle.accepted:
                return failed("slide action goal rejected", action=goal.action, backend="ros_slide", status="rejected")

            result_future = goal_handle.get_result_async()
            result_wrapper = self._spin_until_future_complete(result_future, timeout_s=self.config.result_timeout_s)
            if result_wrapper is None:
                return failed("slide action timed out", action=goal.action, backend="ros_slide", status="timeout")
            result = result_wrapper.result
            if bool(result.success):
                return succeeded(
                    str(result.message),
                    action=goal.action,
                    backend="ros_slide",
                    command=command,
                    position_mm=float(result.position_mm),
                )
            return failed(str(result.message), action=goal.action, backend="ros_slide", command=command, position_mm=float(result.position_mm))
        except Exception as exc:
            return failed(str(exc), action=goal.action, backend="ros_slide")

    def _stop(self, goal: MotionGoal) -> dict[str, Any]:
        if self.dry_run:
            return succeeded("dry-run ROS slide stop", action=goal.action, backend="ros_slide_dry_run")
        try:
            rclpy, _SlideMove = self._ensure_imports()
            self._ensure_node(rclpy)
            client = self._service_client(service_type=_trigger_type(), service_name=self.config.stop_service, cache_attr="_stop_client")
            if not client.wait_for_service(timeout_sec=self.config.server_timeout_s):
                return failed(
                    f"slide stop service {self.config.stop_service} is not available",
                    action=goal.action,
                    backend="ros_slide",
                    status="timeout",
                )
            request = client.srv_type.Request()
            future = client.call_async(request)
            result = self._spin_until_future_complete(future, timeout_s=self.config.server_timeout_s)
            if result is not None and bool(result.success):
                return succeeded(str(result.message), action=goal.action, backend="ros_slide")
            return failed(str(getattr(result, "message", "slide stop failed")), action=goal.action, backend="ros_slide")
        except Exception as exc:
            return failed(str(exc), action=goal.action, backend="ros_slide")

    @staticmethod
    def _ensure_imports() -> tuple[Any, Any]:
        import rclpy
        from openei_slide_driver.action import SlideMove

        return rclpy, SlideMove

    def close(self) -> None:
        super().close()
        self._client = None
        self._stop_client = None


def _trigger_type() -> Any:
    from std_srvs.srv import Trigger

    return Trigger
