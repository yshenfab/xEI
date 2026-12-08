from __future__ import annotations

import json
import math
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any


_CLIENT_LOCK = threading.Lock()


def run_instruction_via_ros(
    instruction: str,
    *,
    feedback: str = "",
    instruction_topic: str = "/robot_agent/instruction",
    result_topic: str = "/robot_agent/result",
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Send one confirmed GUI request to the persistent real-robot ROS node."""

    request = _validated_request(
        instruction=instruction,
        feedback=feedback,
        instruction_topic=instruction_topic,
        result_topic=result_topic,
        timeout_s=timeout_s,
    )
    with _CLIENT_LOCK:
        return _run_request(request)


def run_debug_command_via_ros(
    command: dict[str, Any],
    *,
    command_topic: str = "/robot_agent/debug_command",
    result_topic: str = "/robot_agent/debug_result",
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Execute one deterministic state or motion request on the ROS agent."""

    if not isinstance(command, dict):
        raise ValueError("debug command must be an object")
    operation = command.get("operation")
    if operation not in {"state", "motion"}:
        raise ValueError("debug command operation must be state or motion")
    with _CLIENT_LOCK:
        return _exchange_json(
            payload=dict(command),
            request_topic=_non_empty_topic(command_topic, "command_topic"),
            result_topic=_non_empty_topic(result_topic, "result_topic"),
            timeout_s=_positive_timeout(timeout_s),
            unavailable_message="机器人调试接口未上线；请先进入自主模式。",
        )


@dataclass(frozen=True)
class _InstructionRequest:
    instruction: str
    feedback: str
    instruction_topic: str
    result_topic: str
    timeout_s: float


@dataclass
class _ResultInbox:
    request_id: str
    result: dict[str, Any] | None = None

    def receive(self, message: Any) -> None:
        try:
            payload = json.loads(str(message.data))
        except (TypeError, json.JSONDecodeError):
            return
        if isinstance(payload, dict) and payload.get("request_id") == self.request_id:
            self.result = payload


def _validated_request(
    *,
    instruction: str,
    feedback: str,
    instruction_topic: str,
    result_topic: str,
    timeout_s: float,
) -> _InstructionRequest:
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must not be empty")
    if not isinstance(feedback, str):
        raise ValueError("feedback must be a string")
    return _InstructionRequest(
        instruction=instruction.strip(),
        feedback=feedback,
        instruction_topic=_non_empty_topic(instruction_topic, "instruction_topic"),
        result_topic=_non_empty_topic(result_topic, "result_topic"),
        timeout_s=_positive_timeout(timeout_s),
    )


def _run_request(request: _InstructionRequest) -> dict[str, Any]:
    return _exchange_json(
        payload={
            "instruction": request.instruction,
            "feedback": request.feedback,
        },
        request_topic=request.instruction_topic,
        result_topic=request.result_topic,
        timeout_s=request.timeout_s,
        unavailable_message="机器人执行节点未上线；请先在 GUI 中启动自主模式。",
    )


def _exchange_json(
    *,
    payload: dict[str, Any],
    request_topic: str,
    result_topic: str,
    timeout_s: float,
    unavailable_message: str,
) -> dict[str, Any]:
    rclpy, message_type = _ros_interfaces()
    owns_context = not rclpy.ok()
    if owns_context:
        rclpy.init()
    node = rclpy.create_node(f"robot_gui_client_{uuid.uuid4().hex[:8]}")
    try:
        inbox = _ResultInbox(uuid.uuid4().hex)
        publisher = node.create_publisher(
            message_type, request_topic, 10
        )
        subscription = node.create_subscription(
            message_type, result_topic, inbox.receive, 10
        )
        node._robot_gui_result_subscription = subscription
        _wait_for_agent(
            rclpy,
            node,
            publisher,
            timeout_s,
            unavailable_message=unavailable_message,
        )
        message = message_type()
        message.data = json.dumps(
            {**payload, "request_id": inbox.request_id}, ensure_ascii=False
        )
        publisher.publish(message)
        _wait_for_result(rclpy, node, inbox, timeout_s)
        if inbox.result is None:
            raise RuntimeError(
                f"等待机器人请求结果超时（{timeout_s:.0f} 秒）。"
            )
        return inbox.result
    finally:
        node.destroy_node()
        if owns_context and rclpy.ok():
            rclpy.shutdown()


def _ros_interfaces() -> tuple[Any, Any]:
    try:
        import rclpy
        from std_msgs.msg import String
    except ImportError as exc:
        raise RuntimeError("工控机缺少 rclpy/std_msgs，无法连接机器人执行节点。") from exc
    return rclpy, String


def _wait_for_agent(
    rclpy: Any,
    node: Any,
    publisher: Any,
    timeout_s: float,
    *,
    unavailable_message: str,
) -> None:
    deadline = time.monotonic() + min(8.0, timeout_s)
    while publisher.get_subscription_count() < 1 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if publisher.get_subscription_count() < 1:
        raise RuntimeError(unavailable_message)


def _wait_for_result(
    rclpy: Any,
    node: Any,
    inbox: _ResultInbox,
    timeout_s: float,
) -> None:
    deadline = time.monotonic() + timeout_s
    while inbox.result is None and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)


def _positive_timeout(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("timeout_s must be positive and finite")
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        raise ValueError("timeout_s must be positive and finite") from None
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout_s must be positive and finite")
    return timeout


def _non_empty_topic(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value.strip()
