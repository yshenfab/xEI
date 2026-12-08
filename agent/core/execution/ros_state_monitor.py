from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from open.types import Pose, RobotState


@dataclass(frozen=True)
class RosStateMonitorConfig:
    base_frame: str = "robot_base"
    tool_frame: str = "tool0"
    joint_states_topic: str = "/joint_states"
    gripper_state_topic: str | None = None
    freshness_timeout_s: float = 2.0
    require_joint_state: bool = True
    require_tool_tf: bool = True

    def __post_init__(self) -> None:
        for name in ("base_frame", "tool_frame", "joint_states_topic"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must not be empty")
            object.__setattr__(self, name, value.strip())
        if self.gripper_state_topic is not None:
            topic = str(self.gripper_state_topic).strip()
            object.__setattr__(self, "gripper_state_topic", topic or None)
        object.__setattr__(
            self,
            "freshness_timeout_s",
            _positive_finite(self.freshness_timeout_s, "freshness_timeout_s"),
        )
        if not isinstance(self.require_joint_state, bool):
            raise ValueError("require_joint_state must be boolean")
        if not isinstance(self.require_tool_tf, bool):
            raise ValueError("require_tool_tf must be boolean")


@dataclass
class RosStateSnapshot:
    mode: Literal["idle", "executing", "error"] = "idle"
    arm_pose: Pose = field(
        default_factory=lambda: {
            "x": 0.35,
            "y": 0.0,
            "z": 0.45,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        }
    )
    gripper_open: bool = True
    last_error: str | None = None
    joint_positions: dict[str, float] = field(default_factory=dict)

    def to_robot_state(self) -> RobotState:
        return RobotState(
            mode="error" if self.last_error else self.mode,
            arm_pose=dict(self.arm_pose),
            gripper_open=self.gripper_open,
            last_error=self.last_error,
        )


class RosStateMonitor:
    """Read live joint/TF state without latching transient communication faults."""

    def __init__(
        self,
        *,
        node: Any | None = None,
        tf_buffer: Any | None = None,
        config: RosStateMonitorConfig | None = None,
    ):
        self.node = node
        self.config = config or RosStateMonitorConfig()
        self.snapshot = RosStateSnapshot()
        self.tf_buffer = tf_buffer
        self._tf_listener: Any | None = None
        self._subscriptions: list[Any] = []
        self._setup_errors: list[str] = []
        self._external_error: str | None = None
        self._joint_error: str | None = None
        self._tf_error: str | None = None
        self._last_joint_update: float | None = None
        self._joint_update_times: dict[str, float] = {}
        self._last_tf_update: float | None = None
        if node is not None:
            if self.tf_buffer is None:
                self._try_create_tf_listener(
                    report_error=self.config.require_tool_tf
                )
            self._try_create_subscriptions(
                report_error=self.config.require_joint_state
            )
            self._refresh_health()

    def current_state(self) -> RobotState:
        if self.tf_buffer is not None:
            self._try_update_tool_pose()
        self._refresh_health()
        return self.snapshot.to_robot_state()

    def pose_for_frame(self, tool_frame: str) -> Pose:
        """Return one live end-effector pose in the configured base frame."""

        if not isinstance(tool_frame, str) or not tool_frame.strip():
            raise ValueError("tool_frame must not be empty")
        if self.tf_buffer is None:
            raise RuntimeError("tool TF buffer is unavailable")
        return self._lookup_pose(tool_frame.strip())

    def arm_snapshot(self, arm: str, tool_frame: str) -> dict[str, Any]:
        side = str(arm).strip().lower()
        if side not in {"left", "right"}:
            raise ValueError("arm must be left or right")
        if self._last_joint_update is None:
            raise RuntimeError("joint state has not been received")
        now = time.monotonic()
        joint_age = now - self._last_joint_update
        if joint_age > self.config.freshness_timeout_s:
            raise RuntimeError(f"joint state is stale ({joint_age:.2f}s)")
        prefix = f"openarm_{side}_joint"
        joint_names = [f"{prefix}{index}" for index in range(1, 8)]
        missing = [
            name for name in joint_names if name not in self.snapshot.joint_positions
        ]
        gripper_joint = f"openarm_{side}_finger_joint1"
        if gripper_joint not in self.snapshot.joint_positions:
            missing.append(gripper_joint)
        if missing:
            raise RuntimeError(
                "joint state is missing required joints: " + ", ".join(missing)
            )
        stale = [
            name
            for name in (*joint_names, gripper_joint)
            if now - self._joint_update_times.get(name, 0.0)
            > self.config.freshness_timeout_s
        ]
        if stale:
            raise RuntimeError(
                "joint state is stale for required joints: " + ", ".join(stale)
            )
        gripper_position = self.snapshot.joint_positions[gripper_joint]
        return {
            "arm": side,
            "pose": self.pose_for_frame(tool_frame),
            "joint_names": joint_names,
            "joint_positions": [
                self.snapshot.joint_positions[name] for name in joint_names
            ],
            "gripper_joint": gripper_joint,
            "gripper_position": gripper_position,
            "captured_at_monotonic": time.monotonic(),
        }

    def update_gripper_state(self, *, open_: bool) -> None:
        if not isinstance(open_, bool):
            raise ValueError("gripper state must be boolean")
        self.snapshot.gripper_open = open_

    def update_joint_state(self, names: list[str], positions: list[float]) -> None:
        if not names or len(names) != len(positions):
            raise ValueError(
                "joint state names and positions must be non-empty and equal length"
            )
        normalized_names = [str(name).strip() for name in names]
        if any(not name for name in normalized_names):
            raise ValueError("joint state names must not be empty")
        if len(set(normalized_names)) != len(normalized_names):
            raise ValueError("joint state names must be unique")
        if any(isinstance(position, bool) for position in positions):
            raise ValueError("joint state positions must be numeric")
        try:
            normalized_positions = [float(position) for position in positions]
        except (TypeError, ValueError):
            raise ValueError("joint state positions must be numeric") from None
        if not all(math.isfinite(position) for position in normalized_positions):
            raise ValueError("joint state positions must be finite")
        now = time.monotonic()
        self.snapshot.joint_positions.update(
            zip(normalized_names, normalized_positions)
        )
        self._joint_update_times.update(dict.fromkeys(normalized_names, now))
        self._last_joint_update = now
        self._joint_error = None
        self._refresh_health()

    def set_error(self, message: str | None) -> None:
        self._external_error = str(message).strip() if message else None
        self._refresh_health()

    def _try_create_tf_listener(self, *, report_error: bool) -> None:
        try:
            import tf2_ros
        except ImportError:
            if report_error:
                self._setup_errors.append("tf2_ros is unavailable")
            return
        try:
            self.tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(
                self.tf_buffer, self.node, spin_thread=False
            )
        except Exception as exc:
            self.tf_buffer = None
            if report_error:
                self._setup_errors.append(f"failed to create TF listener: {exc}")

    def _try_create_subscriptions(self, *, report_error: bool) -> None:
        try:
            from sensor_msgs.msg import JointState
        except ImportError:
            if report_error:
                self._setup_errors.append(
                    "sensor_msgs is unavailable; joint state subscription was not created"
                )
            return
        try:
            topics = [self.config.joint_states_topic]
            if (
                self.config.gripper_state_topic
                and self.config.gripper_state_topic not in topics
            ):
                topics.append(self.config.gripper_state_topic)
            subscriptions = [
                self.node.create_subscription(
                    JointState,
                    topic,
                    self._on_joint_state,
                    10,
                )
                for topic in topics
            ]
        except Exception as exc:
            if report_error:
                self._setup_errors.append(
                    f"failed to create joint state subscription: {exc}"
                )
            return
        self._subscriptions.extend(subscriptions)

    def _on_joint_state(self, msg: Any) -> None:
        try:
            self.update_joint_state(list(msg.name), list(msg.position))
        except (TypeError, ValueError) as exc:
            self._joint_error = str(exc)
            self._refresh_health()

    def _try_update_tool_pose(self) -> None:
        try:
            self.snapshot.arm_pose = self._lookup_pose(self.config.tool_frame)
            self._last_tf_update = time.monotonic()
            self._tf_error = None
        except Exception as exc:
            self._tf_error = f"failed to read tool TF: {exc}"

    def _lookup_pose(self, tool_frame: str) -> Pose:
        transform = self.tf_buffer.lookup_transform(
            self.config.base_frame,
            tool_frame,
            _zero_ros_time(),
        )
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        values = (
            float(translation.x),
            float(translation.y),
            float(translation.z),
            float(rotation.x),
            float(rotation.y),
            float(rotation.z),
            float(rotation.w),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("tool TF contains non-finite values")
        roll, pitch, yaw = _rpy_from_quaternion(*values[3:])
        return {
            "x": values[0],
            "y": values[1],
            "z": values[2],
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
        }

    def _refresh_health(self) -> None:
        errors = list(self._setup_errors)
        now = time.monotonic()
        timeout = self.config.freshness_timeout_s
        if self.node is not None and self.config.require_joint_state:
            if self._last_joint_update is None:
                errors.append(self._joint_error or "joint state has not been received")
            elif now - self._last_joint_update > timeout:
                errors.append(
                    self._joint_error
                    or f"joint state is stale ({now - self._last_joint_update:.2f}s)"
                )
        if self.node is not None and self.config.require_tool_tf:
            if self.tf_buffer is None:
                errors.append("tool TF buffer is unavailable")
            elif self._last_tf_update is None:
                errors.append(self._tf_error or "tool TF has not been received")
            elif now - self._last_tf_update > timeout:
                errors.append(
                    self._tf_error
                    or f"tool TF is stale ({now - self._last_tf_update:.2f}s)"
                )
        if self._external_error:
            errors.append(self._external_error)
        self.snapshot.last_error = "; ".join(dict.fromkeys(errors)) or None


def _zero_ros_time() -> Any:
    try:
        from rclpy.time import Time
    except ImportError:
        return None
    return Time()


def _rpy_from_quaternion(
    x: float, y: float, z: float, w: float
) -> tuple[float, float, float]:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("tool TF quaternion is invalid")
    x, y, z, w = (value / norm for value in (x, y, z, w))
    roll = math.atan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y),
    )
    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    return roll, pitch, yaw


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be positive and finite")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be positive and finite") from None
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result
