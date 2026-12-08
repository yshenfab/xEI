from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

from core.execution.config_values import config_bool
from core.execution.execution_feedback import failed, succeeded
from core.execution.ros_client import RosExecutorBase
from core.runtime.skills import MotionGoal


NAV2_SUCCEEDED = 4
ZERO_TOLERANCE = 1e-9


@dataclass(frozen=True)
class RelativeBaseRequest:
    delta_x_m: float
    delta_yaw_rad: float
    linear_speed_m_s: float
    timeout_s: float


@dataclass(frozen=True)
class Nav2ExecutorConfig:
    action_name: str = "/navigate_to_pose"
    drive_on_heading_action_name: str = "/drive_on_heading"
    spin_action_name: str = "/spin"
    default_frame: str = "map"
    server_timeout_s: float = 3.0
    result_timeout_s: float = 120.0
    behavior_timeout_s: float = 10.0
    default_linear_speed_m_s: float = 0.02
    max_linear_speed_m_s: float = 0.26
    max_relative_translation_m: float = 0.2
    max_relative_yaw_rad: float = 0.785

    def __post_init__(self) -> None:
        string_fields = (
            "action_name",
            "drive_on_heading_action_name",
            "spin_action_name",
            "default_frame",
        )
        if any(
            not isinstance(getattr(self, name), str)
            or not getattr(self, name).strip()
            for name in string_fields
        ):
            raise ValueError("Nav2 action names and default frame must not be empty")
        numeric_fields = (
            "server_timeout_s",
            "result_timeout_s",
            "behavior_timeout_s",
            "default_linear_speed_m_s",
            "max_linear_speed_m_s",
            "max_relative_translation_m",
            "max_relative_yaw_rad",
        )
        for name in numeric_fields:
            value = _finite_float(getattr(self, name), f"configuration {name}")
            if value <= 0.0:
                raise ValueError(f"Nav2 {name} must be greater than zero")
            object.__setattr__(self, name, value)
        if self.default_linear_speed_m_s > self.max_linear_speed_m_s:
            raise ValueError(
                "Nav2 default_linear_speed_m_s must not exceed max_linear_speed_m_s"
            )

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None) -> "Nav2ExecutorConfig":
        if data is not None and not isinstance(data, dict):
            raise ValueError("Nav2 config must be an object")
        data = data or {}
        return cls(
            action_name=data.get("action_name", cls.action_name),
            drive_on_heading_action_name=data.get(
                "drive_on_heading_action_name", cls.drive_on_heading_action_name
            ),
            spin_action_name=data.get("spin_action_name", cls.spin_action_name),
            default_frame=data.get("default_frame", cls.default_frame),
            server_timeout_s=data.get("server_timeout_s", cls.server_timeout_s),
            result_timeout_s=data.get("result_timeout_s", cls.result_timeout_s),
            behavior_timeout_s=data.get(
                "behavior_timeout_s", cls.behavior_timeout_s
            ),
            default_linear_speed_m_s=data.get(
                "default_linear_speed_m_s", cls.default_linear_speed_m_s
            ),
            max_linear_speed_m_s=data.get(
                "max_linear_speed_m_s", cls.max_linear_speed_m_s
            ),
            max_relative_translation_m=data.get(
                "max_relative_translation_m", cls.max_relative_translation_m
            ),
            max_relative_yaw_rad=data.get(
                "max_relative_yaw_rad", cls.max_relative_yaw_rad
            ),
        )


class Nav2Executor(RosExecutorBase):
    """Delegate all mobile-base motion to standard Nav2 action servers."""

    def __init__(
        self,
        *,
        config: Nav2ExecutorConfig | None = None,
        dry_run: bool = True,
    ) -> None:
        super().__init__(node_name="robot_agent_nav2_executor")
        self.config = config or Nav2ExecutorConfig()
        self.dry_run = config_bool(dry_run, "navigation.dry_run")
        self._navigate_client = None
        self._drive_client = None
        self._spin_client = None
        self._active_goal_handle = None
        self._goal_lock = threading.Lock()

    @classmethod
    def from_config(
        cls,
        data: dict[str, Any] | None = None,
        *,
        dry_run: bool | None = None,
    ) -> "Nav2Executor":
        if data is not None and not isinstance(data, dict):
            raise ValueError("Nav2 config must be an object")
        data = data or {}
        resolved_dry_run = (
            config_bool(data.get("dry_run", True), "navigation.dry_run")
            if dry_run is None
            else dry_run
        )
        return cls(
            config=Nav2ExecutorConfig.from_config(data),
            dry_run=resolved_dry_run,
        )

    def validate_goal(self, goal: MotionGoal) -> None:
        if goal.action in {"base_stop", "stop_navigation"}:
            return
        if goal.action == "base_move_rel":
            self._relative_request(goal)
            return
        if goal.action == "nav_to_pose":
            self._navigation_request(goal)
            return
        raise ValueError(f"Unsupported Nav2 action: {goal.action}")

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.action == "base_move_rel":
            return self._move_relative(goal)
        if goal.action == "nav_to_pose":
            return self._navigate_to_pose(goal)
        if goal.action in {"base_stop", "stop_navigation"}:
            return self._stop_navigation(goal)
        return failed(
            f"Unsupported Nav2 action: {goal.action}",
            action=goal.action,
            backend="nav2",
            status="unsupported",
        )

    def _move_relative(self, goal: MotionGoal) -> dict[str, Any]:
        try:
            request = self._relative_request(goal)
        except (TypeError, ValueError) as exc:
            return failed(
                str(exc),
                action=goal.action,
                backend="nav2",
                status="rejected",
            )
        planned_behaviors = self._relative_behavior_names(request)
        if self.dry_run:
            return succeeded(
                "dry-run Nav2 relative base motion",
                action=goal.action,
                backend="nav2_dry_run",
                delta_x_m=request.delta_x_m,
                delta_yaw_rad=request.delta_yaw_rad,
                behaviors=planned_behaviors,
            )

        completed: list[str] = []
        if abs(request.delta_x_m) > ZERO_TOLERANCE:
            try:
                DriveOnHeading, _Spin = self._ensure_behavior_imports()
                drive_goal = self._drive_goal(DriveOnHeading, request)
            except Exception as exc:
                return failed(str(exc), action=goal.action, backend="nav2")
            result = self._execute_action(
                action=goal.action,
                action_type=DriveOnHeading,
                action_name=self.config.drive_on_heading_action_name,
                cache_attr="_drive_client",
                goal_message=drive_goal,
                result_timeout_s=self._behavior_result_timeout(request.timeout_s),
                label="DriveOnHeading",
                details={"delta_x_m": request.delta_x_m},
            )
            if not result["ok"]:
                result["details"]["completed_behaviors"] = completed
                return result
            completed.append("drive_on_heading")

        if abs(request.delta_yaw_rad) > ZERO_TOLERANCE:
            try:
                _DriveOnHeading, Spin = self._ensure_behavior_imports()
                spin_goal = self._spin_goal(Spin, request)
            except Exception as exc:
                return failed(str(exc), action=goal.action, backend="nav2")
            result = self._execute_action(
                action=goal.action,
                action_type=Spin,
                action_name=self.config.spin_action_name,
                cache_attr="_spin_client",
                goal_message=spin_goal,
                result_timeout_s=self._behavior_result_timeout(request.timeout_s),
                label="Spin",
                details={"delta_yaw_rad": request.delta_yaw_rad},
            )
            if not result["ok"]:
                result["details"]["completed_behaviors"] = completed
                return result
            completed.append("spin")

        return succeeded(
            "Nav2 relative base motion complete",
            action=goal.action,
            backend="nav2",
            delta_x_m=request.delta_x_m,
            delta_yaw_rad=request.delta_yaw_rad,
            completed_behaviors=completed,
        )

    def _navigate_to_pose(self, goal: MotionGoal) -> dict[str, Any]:
        try:
            pose, frame_id = self._navigation_request(goal)
        except (TypeError, ValueError) as exc:
            return failed(
                str(exc),
                action=goal.action,
                backend="nav2",
                status="rejected",
            )
        if self.dry_run:
            return succeeded(
                "dry-run Nav2 NavigateToPose",
                action=goal.action,
                backend="nav2_dry_run",
                pose=pose,
                frame_id=frame_id,
            )
        try:
            NavigateToPose = self._ensure_navigation_import()
            node = self._ensure_node()
            goal_message = self._navigation_goal(
                NavigateToPose, node, pose, frame_id
            )
        except Exception as exc:
            return failed(str(exc), action=goal.action, backend="nav2")
        return self._execute_action(
            action=goal.action,
            action_type=NavigateToPose,
            action_name=self.config.action_name,
            cache_attr="_navigate_client",
            goal_message=goal_message,
            result_timeout_s=self.config.result_timeout_s,
            label="NavigateToPose",
            details={"pose": pose, "frame_id": frame_id},
        )

    def _execute_action(
        self,
        *,
        action: str,
        action_type: Any,
        action_name: str,
        cache_attr: str,
        goal_message: Any,
        result_timeout_s: float,
        label: str,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        goal_handle = None
        try:
            client = self._action_client(
                action_type=action_type,
                action_name=action_name,
                cache_attr=cache_attr,
            )
            if not client.wait_for_server(timeout_sec=self.config.server_timeout_s):
                return failed(
                    f"Nav2 action server {action_name} is not available",
                    action=action,
                    backend="nav2",
                    status="timeout",
                    **details,
                )
            goal_handle = self._spin_until_future_complete(
                client.send_goal_async(goal_message),
                timeout_s=self.config.server_timeout_s,
            )
            if goal_handle is None or not goal_handle.accepted:
                return failed(
                    f"Nav2 {label} goal rejected",
                    action=action,
                    backend="nav2",
                    status="rejected",
                    **details,
                )
            with self._goal_lock:
                self._active_goal_handle = goal_handle
            result = self._spin_until_future_complete(
                goal_handle.get_result_async(),
                timeout_s=result_timeout_s,
            )
            if result is None:
                self._cancel_goal_handle(goal_handle)
                return failed(
                    f"Nav2 {label} timed out",
                    action=action,
                    backend="nav2",
                    status="timeout",
                    **details,
                )
            status_code = int(result.status)
            if status_code != NAV2_SUCCEEDED:
                return failed(
                    f"Nav2 {label} did not succeed",
                    action=action,
                    backend="nav2",
                    status="failed",
                    status_code=status_code,
                    **details,
                )
            return succeeded(
                f"Nav2 {label} complete",
                action=action,
                backend="nav2",
                status_code=status_code,
                **details,
            )
        except Exception as exc:
            if goal_handle is not None:
                try:
                    self._cancel_goal_handle(goal_handle)
                except Exception:
                    pass
            return failed(str(exc), action=action, backend="nav2", **details)
        finally:
            with self._goal_lock:
                if self._active_goal_handle is goal_handle:
                    self._active_goal_handle = None

    @staticmethod
    def _navigation_goal(
        navigate_to_pose: Any,
        node: Any,
        pose: dict[str, float],
        frame_id: str,
    ) -> Any:
        goal_message = navigate_to_pose.Goal()
        goal_message.pose.header.frame_id = frame_id
        goal_message.pose.header.stamp = node.get_clock().now().to_msg()
        goal_message.pose.pose.position.x = pose["x"]
        goal_message.pose.pose.position.y = pose["y"]
        goal_message.pose.pose.position.z = pose["z"]
        qz, qw = _yaw_to_quaternion(pose["yaw"])
        goal_message.pose.pose.orientation.z = qz
        goal_message.pose.pose.orientation.w = qw
        return goal_message

    @staticmethod
    def _drive_goal(
        drive_on_heading: Any,
        request: RelativeBaseRequest,
    ) -> Any:
        goal_message = drive_on_heading.Goal()
        goal_message.target.x = request.delta_x_m
        goal_message.target.y = 0.0
        goal_message.target.z = 0.0
        goal_message.speed = math.copysign(
            request.linear_speed_m_s, request.delta_x_m
        )
        _set_duration(goal_message.time_allowance, request.timeout_s)
        return goal_message

    @staticmethod
    def _spin_goal(spin: Any, request: RelativeBaseRequest) -> Any:
        goal_message = spin.Goal()
        goal_message.target_yaw = request.delta_yaw_rad
        _set_duration(goal_message.time_allowance, request.timeout_s)
        return goal_message

    def _navigation_request(
        self, goal: MotionGoal
    ) -> tuple[dict[str, float], str]:
        if not isinstance(goal.pose, dict):
            raise ValueError("nav_to_pose requires pose")
        unknown = set(goal.pose) - {"x", "y", "z", "roll", "pitch", "yaw"}
        if unknown:
            raise ValueError(
                "nav_to_pose contains unsupported pose axes: "
                + ", ".join(sorted(unknown))
            )
        missing = {"x", "y"} - set(goal.pose)
        if missing:
            raise ValueError(
                "nav_to_pose requires x and y; missing "
                + ", ".join(sorted(missing))
            )
        pose = {
            axis: _finite_float(goal.pose.get(axis, 0.0), f"pose {axis}")
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        if abs(pose["roll"]) > ZERO_TOLERANCE or abs(
            pose["pitch"]
        ) > ZERO_TOLERANCE:
            raise ValueError("nav_to_pose is planar; roll and pitch must be zero")
        frame_id = (goal.metadata or {}).get(
            "frame_id", self.config.default_frame
        )
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise ValueError("nav_to_pose requires a non-empty frame_id")
        return pose, frame_id.strip()

    def _relative_request(self, goal: MotionGoal) -> RelativeBaseRequest:
        metadata = goal.metadata or {}
        if not isinstance(metadata, dict):
            raise ValueError("base_move_rel metadata must be an object")
        delta_x_m = _finite_float(
            metadata.get("delta_x_m", 0.0), "delta_x_m"
        )
        delta_y_m = _finite_float(
            metadata.get("delta_y_m", 0.0), "delta_y_m"
        )
        delta_yaw_rad = _finite_float(
            metadata.get("delta_yaw_rad", 0.0), "delta_yaw_rad"
        )
        linear_speed_m_s = _finite_float(
            metadata.get(
                "linear_speed_m_s", self.config.default_linear_speed_m_s
            ),
            "linear_speed_m_s",
        )
        timeout_s = _finite_float(
            metadata.get("timeout_s", self.config.behavior_timeout_s),
            "timeout_s",
        )
        if abs(delta_y_m) > ZERO_TOLERANCE:
            raise ValueError(
                "Nav2 DriveOnHeading does not support lateral delta_y_m motion"
            )
        if abs(delta_x_m) > self.config.max_relative_translation_m:
            raise ValueError("base relative translation exceeds configured limit")
        if abs(delta_yaw_rad) > self.config.max_relative_yaw_rad:
            raise ValueError("base relative yaw exceeds configured limit")
        if linear_speed_m_s <= 0.0:
            raise ValueError("base linear_speed_m_s must be greater than zero")
        if linear_speed_m_s > self.config.max_linear_speed_m_s:
            raise ValueError("base linear_speed_m_s exceeds configured limit")
        if timeout_s <= 0.0:
            raise ValueError("base timeout_s must be greater than zero")
        return RelativeBaseRequest(
            delta_x_m=delta_x_m,
            delta_yaw_rad=delta_yaw_rad,
            linear_speed_m_s=linear_speed_m_s,
            timeout_s=timeout_s,
        )

    @staticmethod
    def _relative_behavior_names(request: RelativeBaseRequest) -> list[str]:
        names: list[str] = []
        if abs(request.delta_x_m) > ZERO_TOLERANCE:
            names.append("drive_on_heading")
        if abs(request.delta_yaw_rad) > ZERO_TOLERANCE:
            names.append("spin")
        return names

    def _behavior_result_timeout(self, requested_timeout_s: float) -> float:
        return min(
            self.config.result_timeout_s,
            requested_timeout_s + self.config.server_timeout_s,
        )

    def _stop_navigation(self, goal: MotionGoal) -> dict[str, Any]:
        if self.dry_run:
            return succeeded(
                "dry-run Nav2 motion cancel",
                action=goal.action,
                backend="nav2_dry_run",
            )
        with self._goal_lock:
            goal_handle = self._active_goal_handle
        if goal_handle is None:
            return succeeded(
                "no active Nav2 goal",
                action=goal.action,
                backend="nav2",
                cancelled=False,
            )
        try:
            if self._cancel_goal_handle(goal_handle):
                return succeeded(
                    "active Nav2 goal cancellation accepted",
                    action=goal.action,
                    backend="nav2",
                    cancelled=True,
                )
            return failed(
                "Nav2 rejected the active goal cancellation",
                action=goal.action,
                backend="nav2",
                status="rejected",
            )
        except Exception as exc:
            return failed(str(exc), action=goal.action, backend="nav2")

    def _cancel_goal_handle(self, goal_handle: Any) -> bool:
        response = self._spin_until_future_complete(
            goal_handle.cancel_goal_async(),
            timeout_s=self.config.server_timeout_s,
        )
        if response is None:
            return False
        return_code = int(getattr(response, "return_code", -1))
        goals_canceling = list(getattr(response, "goals_canceling", []) or [])
        return return_code == 0 and bool(goals_canceling)

    def close(self) -> None:
        with self._goal_lock:
            goal_handle = self._active_goal_handle
        if goal_handle is not None:
            try:
                self._cancel_goal_handle(goal_handle)
            except Exception:
                pass
        super().close()
        self._navigate_client = None
        self._drive_client = None
        self._spin_client = None
        with self._goal_lock:
            self._active_goal_handle = None

    @staticmethod
    def _ensure_navigation_import() -> Any:
        from nav2_msgs.action import NavigateToPose

        return NavigateToPose

    @staticmethod
    def _ensure_behavior_imports() -> tuple[Any, Any]:
        from nav2_msgs.action import DriveOnHeading, Spin

        return DriveOnHeading, Spin


def _set_duration(message: Any, seconds: float) -> None:
    whole_seconds = math.floor(seconds)
    nanoseconds = round((seconds - whole_seconds) * 1_000_000_000)
    if nanoseconds == 1_000_000_000:
        whole_seconds += 1
        nanoseconds = 0
    message.sec = int(whole_seconds)
    message.nanosec = int(nanoseconds)


def _yaw_to_quaternion(yaw: float) -> tuple[float, float]:
    return math.sin(yaw * 0.5), math.cos(yaw * 0.5)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Nav2 {name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Nav2 {name} must be finite") from None
    if not math.isfinite(result):
        raise ValueError(f"Nav2 {name} must be finite")
    return result
