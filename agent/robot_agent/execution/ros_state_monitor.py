from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from robot_agent.types import Pose, RobotState


@dataclass
class RosStateMonitorConfig:
    base_frame: str = "robot_base"
    tool_frame: str = "tool0"
    joint_states_topic: str = "/joint_states"
    gripper_state_topic: str | None = None


@dataclass
class RosStateSnapshot:
    mode: str = "idle"
    arm_pose: Pose = field(default_factory=lambda: {"x": 0.35, "y": 0.0, "z": 0.45, "roll": 0.0, "pitch": 0.0, "yaw": 0.0})
    gripper_open: bool = True
    last_error: str | None = None
    joint_positions: dict[str, float] = field(default_factory=dict)

    def to_robot_state(self) -> RobotState:
        return RobotState(
            mode="error" if self.last_error else str(self.mode),  # type: ignore[arg-type]
            arm_pose=self.arm_pose,
            gripper_open=self.gripper_open,
            last_error=self.last_error,
        )


class RosStateMonitor:
    """ROS2-ready state monitor shell.

    The constructor can be used in a ROS2 process with rclpy/tf2 available. In a
    non-ROS runtime this class still stores externally supplied snapshots, which
    makes it suitable for tests and for staged integration.
    """

    def __init__(
        self,
        *,
        node: Any | None = None,
        tf_buffer: Any | None = None,
        config: RosStateMonitorConfig | None = None,
    ):
        self.node = node
        self.tf_buffer = tf_buffer
        self.config = config or RosStateMonitorConfig()
        self.snapshot = RosStateSnapshot()
        self._subscriptions: list[Any] = []
        if node is not None:
            self._try_create_subscriptions()

    def current_state(self) -> RobotState:
        if self.tf_buffer is not None:
            self._try_update_tool_pose()
        return self.snapshot.to_robot_state()

    def update_gripper_state(self, *, open_: bool) -> None:
        self.snapshot.gripper_open = open_

    def update_joint_state(self, names: list[str], positions: list[float]) -> None:
        self.snapshot.joint_positions = {name: float(pos) for name, pos in zip(names, positions)}

    def set_error(self, message: str | None) -> None:
        self.snapshot.last_error = message
        self.snapshot.mode = "error" if message else "idle"

    def _try_create_subscriptions(self) -> None:
        try:
            from sensor_msgs.msg import JointState
        except ImportError:
            self.set_error("sensor_msgs is unavailable; ROS state subscriptions were not created")
            return
        self._subscriptions.append(
            self.node.create_subscription(JointState, self.config.joint_states_topic, self._on_joint_state, 10)
        )

    def _on_joint_state(self, msg: Any) -> None:
        self.update_joint_state(list(msg.name), list(msg.position))

    def _try_update_tool_pose(self) -> None:
        try:
            transform = self.tf_buffer.lookup_transform(self.config.base_frame, self.config.tool_frame, None)
            t = transform.transform.translation
            r = transform.transform.rotation
            self.snapshot.arm_pose = {
                "x": float(t.x),
                "y": float(t.y),
                "z": float(t.z),
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": _yaw_from_quaternion(float(r.x), float(r.y), float(r.z), float(r.w)),
            }
        except Exception as exc:
            self.set_error(f"failed to read tool TF: {exc}")


def _yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    from math import atan2

    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
