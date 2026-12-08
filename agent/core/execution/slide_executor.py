from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.execution.config_values import config_bool
from core.execution.execution_feedback import failed, succeeded
from core.execution.ros_client import RosExecutorBase
from core.runtime.skills import MotionGoal


@dataclass(frozen=True)
class RosSlideExecutorConfig:
    action_name: str = "/linear_slide/move"
    stop_service: str = "/linear_slide/stop"
    min_position_mm: float = -350.0
    max_position_mm: float = 90.0
    max_relative_mm: float = 20.0
    default_velocity_mm_s: float = 10.0
    default_acceleration_mm_s2: float = 50.0
    default_deceleration_mm_s2: float = 50.0
    move_timeout_s: float = 20.0
    server_timeout_s: float = 3.0
    result_timeout_s: float = 120.0

    def __post_init__(self) -> None:
        numeric_names = (
            "min_position_mm",
            "max_position_mm",
            "max_relative_mm",
            "default_velocity_mm_s",
            "default_acceleration_mm_s2",
            "default_deceleration_mm_s2",
            "move_timeout_s",
            "server_timeout_s",
            "result_timeout_s",
        )
        if any(isinstance(getattr(self, name), bool) for name in numeric_names):
            raise ValueError(
                "slide speeds, timeouts, and accelerations must be positive and finite"
            )
        try:
            values = {
                name: float(getattr(self, name))
                for name in numeric_names
            }
        except (TypeError, ValueError):
            raise ValueError(
                "slide speeds, timeouts, and accelerations must be positive and finite"
            ) from None
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("slide speeds, timeouts, and accelerations must be positive and finite")
        positive_names = set(numeric_names) - {"min_position_mm", "max_position_mm"}
        if any(values[name] <= 0.0 for name in positive_names):
            raise ValueError("slide speeds, limits, timeouts, and accelerations must be positive and finite")
        if values["min_position_mm"] >= values["max_position_mm"]:
            raise ValueError("slide min_position_mm must be less than max_position_mm")
        for name, value in values.items():
            object.__setattr__(self, name, value)
        if (
            not isinstance(self.action_name, str)
            or not self.action_name.strip()
            or not isinstance(self.stop_service, str)
            or not self.stop_service.strip()
        ):
            raise ValueError("slide action and stop service names must not be empty")

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None) -> "RosSlideExecutorConfig":
        if data is not None and not isinstance(data, dict):
            raise ValueError("slide config must be an object")
        data = data or {}
        return cls(
            action_name=data.get("action_name", cls.action_name),
            stop_service=data.get("stop_service", cls.stop_service),
            min_position_mm=data.get("min_position_mm", cls.min_position_mm),
            max_position_mm=data.get("max_position_mm", cls.max_position_mm),
            max_relative_mm=data.get("max_relative_mm", cls.max_relative_mm),
            default_velocity_mm_s=data.get(
                "default_velocity_mm_s", cls.default_velocity_mm_s
            ),
            default_acceleration_mm_s2=data.get(
                "default_acceleration_mm_s2", cls.default_acceleration_mm_s2
            ),
            default_deceleration_mm_s2=data.get(
                "default_deceleration_mm_s2", cls.default_deceleration_mm_s2
            ),
            move_timeout_s=data.get("move_timeout_s", cls.move_timeout_s),
            server_timeout_s=data.get("server_timeout_s", cls.server_timeout_s),
            result_timeout_s=data.get("result_timeout_s", cls.result_timeout_s),
        )


class RosSlideExecutor(RosExecutorBase):
    """Execute linear-slide goals through the openei_slide_driver ROS2 action."""

    def __init__(self, *, config: RosSlideExecutorConfig | None = None, dry_run: bool = True):
        super().__init__(node_name="robot_agent_slide_executor")
        self.config = config or RosSlideExecutorConfig()
        self.dry_run = config_bool(dry_run, "slide.dry_run")
        self._client = None
        self._stop_client = None

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None, *, dry_run: bool | None = None) -> "RosSlideExecutor":
        if data is not None and not isinstance(data, dict):
            raise ValueError("slide config must be an object")
        data = data or {}
        resolved_dry_run = (
            config_bool(data.get("dry_run", True), "slide.dry_run")
            if dry_run is None
            else dry_run
        )
        return cls(config=RosSlideExecutorConfig.from_config(data), dry_run=resolved_dry_run)

    def validate_goal(self, goal: MotionGoal) -> None:
        if goal.action == "slide_stop":
            return
        if goal.action not in {"slide_move_abs", "slide_move_rel", "slide_home"}:
            raise ValueError(f"Unsupported slide action: {goal.action}")
        self._move_parameters(goal)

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
        try:
            (
                target_mm,
                delta_mm,
                velocity,
                acceleration,
                deceleration,
                move_timeout,
            ) = self._move_parameters(goal)
        except (TypeError, ValueError) as exc:
            return failed(
                str(exc),
                action=goal.action,
                backend="ros_slide",
                status="rejected",
            )
        if self.dry_run:
            return succeeded(
                f"dry-run ROS slide {command}",
                action=goal.action,
                backend="ros_slide_dry_run",
                command=command,
                target_mm=target_mm,
                delta_mm=delta_mm,
            )
        goal_handle = None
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
            goal_msg.velocity_mm_s = velocity
            goal_msg.acceleration_mm_s2 = acceleration
            goal_msg.deceleration_mm_s2 = deceleration
            goal_msg.timeout_s = move_timeout

            send_future = client.send_goal_async(goal_msg)
            goal_handle = self._spin_until_future_complete(send_future, timeout_s=self.config.server_timeout_s)
            if goal_handle is None or not goal_handle.accepted:
                return failed("slide action goal rejected", action=goal.action, backend="ros_slide", status="rejected")

            result_future = goal_handle.get_result_async()
            result_wrapper = self._spin_until_future_complete(result_future, timeout_s=self.config.result_timeout_s)
            if result_wrapper is None:
                self._cancel_and_stop(goal_handle)
                return failed("slide action timed out", action=goal.action, backend="ros_slide", status="timeout")
            result = result_wrapper.result
            position_mm = _finite_float(result.position_mm, "driver position_mm")
            action_status = int(getattr(result_wrapper, "status", -1))
            if action_status != 4:
                return failed(
                    str(getattr(result, "message", "slide action did not succeed")),
                    action=goal.action,
                    backend="ros_slide",
                    status="failed",
                    action_status=action_status,
                    position_mm=position_mm,
                )
            if result.success is True:
                return succeeded(
                    str(result.message),
                    action=goal.action,
                    backend="ros_slide",
                    command=command,
                    position_mm=position_mm,
                )
            return failed(str(result.message), action=goal.action, backend="ros_slide", command=command, position_mm=position_mm)
        except Exception as exc:
            if goal_handle is not None:
                self._cancel_and_stop(goal_handle)
            return failed(str(exc), action=goal.action, backend="ros_slide")

    def _move_parameters(
        self, goal: MotionGoal
    ) -> tuple[float, float, float, float, float, float]:
        metadata = goal.metadata or {}
        if not isinstance(metadata, dict):
            raise ValueError("slide goal metadata must be an object")
        target_mm = _finite_float(
            metadata.get("position_mm", metadata.get("target_mm", 0.0)),
            "position_mm",
        )
        delta_mm = _finite_float(metadata.get("delta_mm", 0.0), "delta_mm")
        if goal.action == "slide_move_abs" and not (
            self.config.min_position_mm <= target_mm <= self.config.max_position_mm
        ):
            raise ValueError(
                "slide position_mm must be within "
                f"[{self.config.min_position_mm}, {self.config.max_position_mm}]"
            )
        if goal.action == "slide_move_rel" and abs(delta_mm) > self.config.max_relative_mm:
            raise ValueError(
                f"slide delta_mm must be within ±{self.config.max_relative_mm}"
            )
        velocity = _positive_float(
            metadata.get("velocity_mm_s", self.config.default_velocity_mm_s),
            "velocity_mm_s",
        )
        acceleration = _positive_float(
            metadata.get(
                "acceleration_mm_s2", self.config.default_acceleration_mm_s2
            ),
            "acceleration_mm_s2",
        )
        deceleration = _positive_float(
            metadata.get(
                "deceleration_mm_s2", self.config.default_deceleration_mm_s2
            ),
            "deceleration_mm_s2",
        )
        move_timeout = _positive_float(
            metadata.get("timeout_s", self.config.move_timeout_s), "timeout_s"
        )
        return (
            target_mm,
            delta_mm,
            velocity,
            acceleration,
            deceleration,
            move_timeout,
        )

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
            if result is not None and result.success is True:
                return succeeded(str(result.message), action=goal.action, backend="ros_slide")
            return failed(str(getattr(result, "message", "slide stop failed")), action=goal.action, backend="ros_slide")
        except Exception as exc:
            return failed(str(exc), action=goal.action, backend="ros_slide")

    def _cancel_and_stop(self, goal_handle: Any) -> None:
        try:
            future = goal_handle.cancel_goal_async()
            self._spin_until_future_complete(
                future, timeout_s=self.config.server_timeout_s
            )
        except Exception:
            pass
        try:
            client = self._service_client(
                service_type=_trigger_type(),
                service_name=self.config.stop_service,
                cache_attr="_stop_client",
            )
            if client.wait_for_service(timeout_sec=self.config.server_timeout_s):
                future = client.call_async(client.srv_type.Request())
                self._spin_until_future_complete(
                    future, timeout_s=self.config.server_timeout_s
                )
        except Exception:
            pass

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


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"slide {name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"slide {name} must be finite") from None
    if not math.isfinite(result):
        raise ValueError(f"slide {name} must be finite")
    return result


def _positive_float(value: Any, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"slide {name} must be greater than zero")
    return result
