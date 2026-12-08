from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

from core.execution.execution_feedback import failed, succeeded
from core.execution.io_adapter import validate_digital_output


@dataclass(frozen=True)
class RosDigitalIOConfig:
    backend: str = "ros_topic"
    service_name: str = "/openarm/set_digital_output"
    topic_name: str = "/openarm/digital_outputs"
    command_encoding: str = "channel_value"
    timeout_s: float = 2.0

    def __post_init__(self) -> None:
        backend = str(self.backend).strip().lower()
        if backend not in {"ros_service", "ros_topic"}:
            raise ValueError("digital_io.backend must be ros_service or ros_topic")
        object.__setattr__(self, "backend", backend)
        for name in ("service_name", "topic_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"digital_io.{name} must not be empty")
            object.__setattr__(self, name, value.strip())
        encoding = str(self.command_encoding).strip()
        if encoding != "channel_value":
            raise ValueError(
                f"unsupported digital IO command_encoding: {encoding}"
            )
        object.__setattr__(self, "command_encoding", encoding)
        if isinstance(self.timeout_s, bool):
            raise ValueError("digital_io.timeout_s must be positive and finite")
        try:
            timeout = float(self.timeout_s)
        except (TypeError, ValueError):
            raise ValueError("digital_io.timeout_s must be positive and finite") from None
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("digital_io.timeout_s must be positive and finite")
        object.__setattr__(self, "timeout_s", timeout)


class RosDigitalIOBackend:
    """ROS2 digital output backend with explicit service/topic semantics."""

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
        if self.config.backend == "ros_topic":
            self._try_create_publisher()

    @classmethod
    def from_config(cls, *, node: Any, data: dict[str, Any]) -> "RosDigitalIOBackend":
        if not isinstance(data, dict):
            raise ValueError("hardware IO config must be an object")
        digital_io = data.get("digital_io", data)
        if not isinstance(digital_io, dict):
            raise ValueError("digital_io config must be an object")
        return cls(
            node=node,
            config=RosDigitalIOConfig(
                backend=digital_io.get("backend", "ros_topic"),
                service_name=digital_io.get(
                    "service_name", "/openarm/set_digital_output"
                ),
                topic_name=digital_io.get(
                    "topic_name", "/openarm/digital_outputs"
                ),
                command_encoding=digital_io.get(
                    "command_encoding", "channel_value"
                ),
                timeout_s=digital_io.get("timeout_s", 2.0),
            ),
        )

    def set_do(self, channel: int, value: int | float | bool) -> bool:
        channel, value = validate_digital_output(channel, value)
        if self.config.backend == "ros_service":
            if self.service_client is None:
                raise RuntimeError(
                    "digital IO is configured for ros_service, but no typed service client is configured"
                )
            return self._call_service(channel, value)
        if self.publisher is None:
            raise RuntimeError("ROS digital IO publisher is unavailable")
        return self._publish_command(channel, value)

    def execute_set_do(
        self, channel: int, value: int | float | bool
    ) -> dict[str, Any]:
        try:
            ok = self.set_do(channel, value)
        except Exception as exc:
            return failed(
                str(exc),
                action="set_do",
                backend="ros_digital_io",
                channel=channel,
                value=value,
            )
        if ok is True:
            return succeeded(
                "ROS digital output command sent",
                action="set_do",
                backend="ros_digital_io",
                channel=channel,
                value=value,
            )
        return failed(
            "ROS digital output command failed",
            action="set_do",
            backend="ros_digital_io",
            channel=channel,
            value=value,
        )

    def _try_create_publisher(self) -> None:
        try:
            from std_msgs.msg import Int32MultiArray
        except ImportError:
            return
        self.publisher = self.node.create_publisher(
            Int32MultiArray, self.config.topic_name, 10
        )

    def _publish_command(self, channel: int, value: int | bool) -> bool:
        from std_msgs.msg import Int32MultiArray

        if hasattr(self.publisher, "get_subscription_count"):
            deadline = time.monotonic() + self.config.timeout_s
            while (
                self.publisher.get_subscription_count() < 1
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            if self.publisher.get_subscription_count() < 1:
                return False
        msg = Int32MultiArray()
        msg.data = [channel, int(value)]
        self.publisher.publish(msg)
        return True

    def _call_service(self, channel: int, value: int | bool) -> bool:
        deadline = time.monotonic() + self.config.timeout_s
        wait_for_service = getattr(self.service_client, "wait_for_service", None)
        if callable(wait_for_service) and not wait_for_service(
            timeout_sec=self.config.timeout_s
        ):
            return False
        request = self.service_client.srv_type.Request()
        if not hasattr(request, "channel") or not hasattr(request, "value"):
            raise RuntimeError(
                "digital IO service request must expose channel and value fields"
            )
        request.channel = channel
        request.value = int(value)
        future = self.service_client.call_async(request)
        remaining = max(0.0, deadline - time.monotonic())
        return _wait_for_future(future, remaining)


def _wait_for_future(future: Any, timeout_s: float) -> bool:
    completed = threading.Event()
    if future.done():
        completed.set()
    else:
        future.add_done_callback(lambda _future: completed.set())
    if not completed.wait(timeout_s):
        return False
    try:
        result = future.result()
    except Exception:
        return False
    if result is None:
        return False
    return getattr(result, "success", None) is True
