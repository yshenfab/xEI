from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robot_agent.config import load_config_file
from robot_agent.execution.execution_feedback import failed, succeeded
from robot_agent.execution.ros_client import RosExecutorBase
from robot_agent.runtime.skills import MotionGoal


@dataclass(frozen=True)
class MobileBaseExecutorConfig:
    cmd_vel_topic: str
    odom_topic: str
    default_linear_speed_m_s: float
    default_angular_speed_rad_s: float
    max_linear_speed_m_s: float
    max_angular_speed_rad_s: float
    max_relative_translation_m: float
    max_relative_yaw_rad: float
    position_tolerance_m: float
    yaw_tolerance_rad: float
    timeout_s: float
    command_rate_hz: float
    stop_repeat: int

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None) -> "MobileBaseExecutorConfig":
        data = _merge_config(_default_mobile_base_config(), data or {})
        return cls(
            cmd_vel_topic=str(_require(data, "cmd_vel_topic")),
            odom_topic=str(_require(data, "odom_topic")),
            default_linear_speed_m_s=float(_require(data, "default_linear_speed_m_s")),
            default_angular_speed_rad_s=float(_require(data, "default_angular_speed_rad_s")),
            max_linear_speed_m_s=float(_require(data, "max_linear_speed_m_s")),
            max_angular_speed_rad_s=float(_require(data, "max_angular_speed_rad_s")),
            max_relative_translation_m=float(_require(data, "max_relative_translation_m")),
            max_relative_yaw_rad=float(_require(data, "max_relative_yaw_rad")),
            position_tolerance_m=float(_require(data, "position_tolerance_m")),
            yaw_tolerance_rad=float(_require(data, "yaw_tolerance_rad")),
            timeout_s=float(_require(data, "timeout_s")),
            command_rate_hz=float(_require(data, "command_rate_hz")),
            stop_repeat=int(_require(data, "stop_repeat")),
        )


class MobileBaseExecutor(RosExecutorBase):
    """Execute short mobile-base relative moves through cmd_vel with odom feedback."""

    def __init__(self, *, config: MobileBaseExecutorConfig | None = None, dry_run: bool = True):
        super().__init__(node_name="robot_agent_mobile_base_executor")
        self.config = config or MobileBaseExecutorConfig.from_config({})
        self.dry_run = dry_run
        self._publisher = None
        self._subscription = None
        self._latest_odom = None
        self._twist_type = None

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None, *, dry_run: bool | None = None) -> "MobileBaseExecutor":
        data = _merge_config(_default_mobile_base_config(), data or {})
        resolved_dry_run = bool(data.get("dry_run")) if dry_run is None else dry_run
        return cls(config=MobileBaseExecutorConfig.from_config(data), dry_run=resolved_dry_run)

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.action == "base_move_rel":
            return self._move_relative(goal)
        if goal.action == "base_stop":
            return self._stop(goal)
        return failed(f"Unsupported mobile base action: {goal.action}", action=goal.action, backend="mobile_base", status="unsupported")

    def _move_relative(self, goal: MotionGoal) -> dict[str, Any]:
        metadata = goal.metadata or {}
        dx = float(metadata.get("delta_x_m", 0.0))
        dy = float(metadata.get("delta_y_m", 0.0))
        dyaw = float(metadata.get("delta_yaw_rad", 0.0))
        target_distance = math.hypot(dx, dy)
        timeout_s = float(metadata.get("timeout_s", self.config.timeout_s))
        linear_speed = self._bounded_speed(
            float(metadata.get("linear_speed_m_s", self.config.default_linear_speed_m_s)),
            self.config.max_linear_speed_m_s,
        )
        angular_speed = self._bounded_speed(
            float(metadata.get("angular_speed_rad_s", self.config.default_angular_speed_rad_s)),
            self.config.max_angular_speed_rad_s,
        )
        if target_distance > self.config.max_relative_translation_m:
            return failed(
                "mobile base relative translation exceeds configured limit",
                action=goal.action,
                backend="mobile_base",
                delta_x_m=dx,
                delta_y_m=dy,
                max_relative_translation_m=self.config.max_relative_translation_m,
            )
        if abs(dyaw) > self.config.max_relative_yaw_rad:
            return failed(
                "mobile base relative yaw exceeds configured limit",
                action=goal.action,
                backend="mobile_base",
                delta_yaw_rad=dyaw,
                max_relative_yaw_rad=self.config.max_relative_yaw_rad,
            )
        if self.dry_run:
            return succeeded(
                "dry-run mobile base relative move",
                action=goal.action,
                backend="mobile_base_dry_run",
                delta_x_m=dx,
                delta_y_m=dy,
                delta_yaw_rad=dyaw,
            )

        try:
            rclpy = self._ensure_ros()
            if not self._wait_for_odom(rclpy, timeout_s=min(3.0, timeout_s)):
                self._publish_stop(rclpy)
                return failed("mobile base odom was not received", action=goal.action, backend="mobile_base", status="timeout")

            start = self._latest_odom.pose.pose
            start_x = float(start.position.x)
            start_y = float(start.position.y)
            start_yaw = _yaw_from_quaternion(start.orientation)
            started_at = time.monotonic()
            linear_result = self._execute_translation(
                rclpy,
                dx=dx,
                dy=dy,
                target_distance=target_distance,
                speed=linear_speed,
                timeout_s=timeout_s,
                started_at=started_at,
            )
            if not linear_result["ok"]:
                self._publish_stop(rclpy)
                return linear_result

            yaw_result = self._execute_yaw(
                rclpy,
                dyaw=dyaw,
                speed=angular_speed,
                timeout_s=timeout_s,
                started_at=started_at,
                start_yaw=start_yaw,
            )
            self._publish_stop(rclpy)
            self._settle_odom(rclpy)
            current = self._latest_odom.pose.pose
            distance_m = math.hypot(float(current.position.x) - start_x, float(current.position.y) - start_y)
            yaw_delta = _angle_diff(_yaw_from_quaternion(current.orientation), start_yaw)
            if not yaw_result["ok"]:
                yaw_result["details"]["distance_m"] = distance_m
                yaw_result["details"]["yaw_delta_rad"] = yaw_delta
                return yaw_result
            return succeeded(
                "mobile base relative move complete",
                action=goal.action,
                backend="mobile_base",
                delta_x_m=dx,
                delta_y_m=dy,
                delta_yaw_rad=dyaw,
                distance_m=distance_m,
                yaw_delta_rad=yaw_delta,
                elapsed_s=time.monotonic() - started_at,
            )
        except Exception as exc:
            try:
                self._publish_stop(self._import_rclpy())
            except Exception:
                pass
            return failed(str(exc), action=goal.action, backend="mobile_base")

    def _stop(self, goal: MotionGoal) -> dict[str, Any]:
        if self.dry_run:
            return succeeded("dry-run mobile base stop", action=goal.action, backend="mobile_base_dry_run")
        try:
            rclpy = self._ensure_ros()
            self._publish_stop(rclpy)
            return succeeded("mobile base stop command sent", action=goal.action, backend="mobile_base")
        except Exception as exc:
            return failed(str(exc), action=goal.action, backend="mobile_base")

    def _execute_translation(
        self,
        rclpy: Any,
        *,
        dx: float,
        dy: float,
        target_distance: float,
        speed: float,
        timeout_s: float,
        started_at: float,
    ) -> dict[str, Any]:
        if target_distance <= self.config.position_tolerance_m:
            return succeeded("mobile base translation skipped", action="base_move_rel", backend="mobile_base", distance_m=0.0)
        start = self._latest_odom.pose.pose.position
        start_x = float(start.x)
        start_y = float(start.y)
        vx = speed * dx / target_distance
        vy = speed * dy / target_distance
        period_s = 1.0 / max(self.config.command_rate_hz, 1.0)
        while time.monotonic() - started_at < timeout_s:
            self._publish_twist(vx=vx, vy=vy)
            rclpy.spin_once(self._node, timeout_sec=min(period_s, 0.05))
            pos = self._latest_odom.pose.pose.position
            progress = math.hypot(float(pos.x) - start_x, float(pos.y) - start_y)
            if progress >= max(0.0, target_distance - self.config.position_tolerance_m):
                return succeeded("mobile base translation reached", action="base_move_rel", backend="mobile_base", distance_m=progress)
            time.sleep(period_s)
        return failed(
            "mobile base translation timed out",
            action="base_move_rel",
            backend="mobile_base",
            status="timeout",
            target_distance_m=target_distance,
        )

    def _execute_yaw(
        self,
        rclpy: Any,
        *,
        dyaw: float,
        speed: float,
        timeout_s: float,
        started_at: float,
        start_yaw: float,
    ) -> dict[str, Any]:
        if abs(dyaw) <= self.config.yaw_tolerance_rad:
            return succeeded("mobile base yaw skipped", action="base_move_rel", backend="mobile_base", yaw_delta_rad=0.0)
        wz = math.copysign(speed, dyaw)
        period_s = 1.0 / max(self.config.command_rate_hz, 1.0)
        while time.monotonic() - started_at < timeout_s:
            self._publish_twist(wz=wz)
            rclpy.spin_once(self._node, timeout_sec=min(period_s, 0.05))
            yaw = _yaw_from_quaternion(self._latest_odom.pose.pose.orientation)
            progress = abs(_angle_diff(yaw, start_yaw))
            if progress >= max(0.0, abs(dyaw) - self.config.yaw_tolerance_rad):
                return succeeded("mobile base yaw reached", action="base_move_rel", backend="mobile_base", yaw_delta_rad=progress)
            time.sleep(period_s)
        return failed(
            "mobile base yaw timed out",
            action="base_move_rel",
            backend="mobile_base",
            status="timeout",
            target_yaw_rad=dyaw,
        )

    def _ensure_ros(self) -> Any:
        rclpy = self._import_rclpy()
        if self._publisher is not None and self._subscription is not None:
            return rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry

        self._twist_type = Twist
        node = self._ensure_node(rclpy)
        self._publisher = node.create_publisher(Twist, self.config.cmd_vel_topic, 10)
        self._subscription = node.create_subscription(Odometry, self.config.odom_topic, self._on_odom, 10)
        return rclpy

    def _on_odom(self, msg: Any) -> None:
        self._latest_odom = msg

    def _wait_for_odom(self, rclpy: Any, *, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while self._latest_odom is None and time.monotonic() < deadline:
            rclpy.spin_once(self._node, timeout_sec=0.05)
        return self._latest_odom is not None

    def _settle_odom(self, rclpy: Any) -> None:
        for _ in range(6):
            rclpy.spin_once(self._node, timeout_sec=0.03)
            time.sleep(0.02)

    def _publish_twist(self, *, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        msg = self._twist_type()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self._publisher.publish(msg)

    def _publish_stop(self, rclpy: Any) -> None:
        self._ensure_ros()
        for _ in range(max(1, self.config.stop_repeat)):
            self._publish_twist()
            rclpy.spin_once(self._node, timeout_sec=0.03)
            time.sleep(0.03)

    @staticmethod
    def _bounded_speed(speed: float, limit: float) -> float:
        speed = abs(speed)
        if speed <= 0:
            return limit
        return min(speed, limit)

    def close(self) -> None:
        super().close()
        self._publisher = None
        self._subscription = None
        self._latest_odom = None
        self._twist_type = None


def _yaw_from_quaternion(q: Any) -> float:
    siny_cosp = 2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y))
    cosy_cosp = 1.0 - 2.0 * (float(q.y) * float(q.y) + float(q.z) * float(q.z))
    return math.atan2(siny_cosp, cosy_cosp)


def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _default_mobile_base_config() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "configs" / "ros2_config.yaml"
    data = load_config_file(path).get("mobile_base", {})
    if not data:
        raise RuntimeError(f"mobile_base config is missing or empty: {path}")
    return data


def _merge_config(defaults: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    merged.update(override or {})
    return merged


def _require(data: dict[str, Any], key: str) -> Any:
    if key not in data:
        raise ValueError(f"mobile_base config is missing {key}")
    return data[key]
