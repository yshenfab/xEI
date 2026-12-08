"""Dead-man command gate between ROS motion commands and the Ranger driver."""

from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

from core.execution.base_command_policy import (
    DEFAULT_MAX_ANGULAR_SPEED_RAD_S,
    DEFAULT_MAX_LINEAR_SPEED_M_S,
    sanitize_planar_twist,
)


class BaseCommandGate(Node):
    def __init__(self) -> None:
        super().__init__("robot_base_command_gate")
        self.declare_parameter("input_topic", "/cmd_vel")
        self.declare_parameter("output_topic", "/robot_driver/cmd_vel")
        self.declare_parameter("command_timeout", 0.25)
        self.declare_parameter(
            "max_linear_speed_m_s", DEFAULT_MAX_LINEAR_SPEED_M_S
        )
        self.declare_parameter(
            "max_angular_speed_rad_s", DEFAULT_MAX_ANGULAR_SPEED_RAD_S
        )
        self._timeout = float(self.get_parameter("command_timeout").value)
        self._max_linear_speed = float(
            self.get_parameter("max_linear_speed_m_s").value
        )
        self._max_angular_speed = float(
            self.get_parameter("max_angular_speed_rad_s").value
        )
        if not math.isfinite(self._timeout) or self._timeout <= 0.0:
            raise ValueError("command_timeout must be positive and finite")
        input_topic = str(self.get_parameter("input_topic").value)
        output_topic = str(self.get_parameter("output_topic").value)
        if not input_topic.strip() or not output_topic.strip():
            raise ValueError("base command topics must not be empty")
        sanitize_planar_twist(
            0.0,
            0.0,
            0.0,
            max_linear_speed_m_s=self._max_linear_speed,
            max_angular_speed_rad_s=self._max_angular_speed,
        )
        self._last_command_at: float | None = None
        self._stopped = True
        self._publisher = self.create_publisher(
            Twist, output_topic, 10
        )
        self.create_subscription(
            Twist,
            input_topic,
            self._forward,
            10,
        )
        self.create_timer(min(self._timeout / 2.0, 0.05), self._watchdog)
        self._publish_stop()
        self.get_logger().info("底盘控制门已使能；超时自动发送零速度。")

    def _forward(self, message: Twist) -> None:
        try:
            command = sanitize_planar_twist(
                message.linear.x,
                message.linear.y,
                message.angular.z,
                max_linear_speed_m_s=self._max_linear_speed,
                max_angular_speed_rad_s=self._max_angular_speed,
            )
        except ValueError as exc:
            self.get_logger().warn(f"拒绝非法底盘速度命令：{exc}")
            self._publish_stop()
            return
        safe_message = Twist()
        safe_message.linear.x = command.linear_x
        safe_message.linear.y = command.linear_y
        safe_message.angular.z = command.angular_z
        self._last_command_at = time.monotonic()
        self._stopped = False
        self._publisher.publish(safe_message)

    def _watchdog(self) -> None:
        if self._last_command_at is None:
            return
        if time.monotonic() - self._last_command_at <= self._timeout:
            return
        if not self._stopped:
            self._publish_stop()

    def _publish_stop(self) -> None:
        self._publisher.publish(Twist())
        self._stopped = True

    def stop(self) -> None:
        for _ in range(3):
            if not rclpy.ok():
                break
            try:
                self._publish_stop()
            except Exception as exc:
                self.get_logger().warn(f"底盘停止命令未能发布：{exc}")
                break
            time.sleep(0.02)


def main() -> None:
    rclpy.init()
    node = BaseCommandGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
