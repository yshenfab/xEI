from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from robot_agent.execution.execution_feedback import failed, succeeded


@dataclass(frozen=True)
class RosDigitalIOConfig:
    service_name: str = "/openarm/set_digital_output"
    topic_name: str = "/openarm/digital_outputs"
    command_encoding: str = "channel_value"
    timeout_s: float = 2.0


class RosDigitalIOBackend:
    """ROS2 digital-output backend.

    The exact IO message/service varies by controller. This backend supports a
    generic publisher path now and leaves the service client injectable for the
    real hardware package.
    """

    def __init__(
        self,
        *,
        node: Any,
        config: RosDigitalIOConfig | None = None,
        service_client: Any | None = None,
    ):
        self.node = node
        self.config = config or RosDigitalIOConfig()
        self.service_client = service_client
        self.publisher = None
        self._try_create_publisher()

    @classmethod
    def from_config(cls, *, node: Any, data: dict[str, Any]) -> "RosDigitalIOBackend":
        digital_io = data.get("digital_io", data)
        return cls(
            node=node,
            config=RosDigitalIOConfig(
                service_name=str(digital_io.get("service_name", "/openarm/set_digital_output")),
                topic_name=str(digital_io.get("topic_name", "/openarm/digital_outputs")),
                command_encoding=str(digital_io.get("command_encoding", "channel_value")),
                timeout_s=float(digital_io.get("timeout_s", 2.0)),
            ),
        )

    def set_do(self, channel: int, value: int | float | bool) -> bool:
        if self.service_client is not None:
            return self._call_service(channel, value)
        if self.publisher is not None:
            return self._publish_command(channel, value)
        raise RuntimeError("No ROS digital IO publisher or service client is available")

    def execute_set_do(self, channel: int, value: int | float | bool) -> dict[str, Any]:
        try:
            ok = self.set_do(channel, value)
        except Exception as exc:
            return failed(str(exc), action="set_do", backend="ros_digital_io", channel=channel, value=value)
        if ok:
            return succeeded("ROS digital output command sent", action="set_do", backend="ros_digital_io", channel=channel, value=value)
        return failed("ROS digital output command failed", action="set_do", backend="ros_digital_io", channel=channel, value=value)

    def _try_create_publisher(self) -> None:
        try:
            from std_msgs.msg import Int32MultiArray
        except ImportError:
            return
        self.publisher = self.node.create_publisher(Int32MultiArray, self.config.topic_name, 10)

    def _publish_command(self, channel: int, value: int | float | bool) -> bool:
        from std_msgs.msg import Int32MultiArray

        msg = Int32MultiArray()
        msg.data = [int(channel), int(value)]
        self.publisher.publish(msg)
        return True

    def _call_service(self, channel: int, value: int | float | bool) -> bool:
        request = self.service_client.srv_type.Request()
        if hasattr(request, "channel"):
            request.channel = int(channel)
        if hasattr(request, "value"):
            request.value = int(value)
        future = self.service_client.call_async(request)
        return _wait_for_future(self.node, future, self.config.timeout_s)


def _wait_for_future(node: Any, future: Any, timeout_s: float) -> bool:
    try:
        import rclpy
    except ImportError:
        return False
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
    result = future.result()
    if result is None:
        return False
    if hasattr(result, "success"):
        return bool(result.success)
    return True
