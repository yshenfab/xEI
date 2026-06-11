from __future__ import annotations

from time import monotonic
from typing import Any

from robot_agent.config import AgentConfig
from robot_agent.calibration.verifier import StaticCalibrationProbe


class Ros2CalibrationProbeError(RuntimeError):
    """Raised when a live ROS2 calibration probe cannot be created."""


def collect_ros2_calibration_probe(
    config: AgentConfig,
    *,
    timeout_s: float = 2.0,
) -> StaticCalibrationProbe:
    """Collect lightweight ROS2 observations for calibration verification."""

    try:
        import rclpy
        from tf2_ros import Buffer, TransformListener
    except ImportError as exc:
        raise Ros2CalibrationProbeError("ROS2 runtime is unavailable") from exc

    created_context = not rclpy.ok()
    if created_context:
        rclpy.init()
    node = rclpy.create_node("calibration_check_probe")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    observed_tag_ids: set[int] = set()
    subscriptions: list[Any] = []

    try:
        tag_topic = _tag_detection_topic(config)
        try:
            from apriltag_msgs.msg import AprilTagDetectionArray
        except ImportError:
            AprilTagDetectionArray = None  # type: ignore[assignment]
        if AprilTagDetectionArray is not None:
            subscriptions.append(
                node.create_subscription(
                    AprilTagDetectionArray,
                    tag_topic,
                    lambda msg: observed_tag_ids.update(_tag_ids_from_detection_array(msg)),
                    10,
                )
            )

        deadline = monotonic() + max(0.0, timeout_s)
        while monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

        topics = {name for name, _types in node.get_topic_names_and_types()}
        frames = _frames_from_tf_text(tf_buffer.all_frames_as_string())
        return StaticCalibrationProbe(
            topic_names=topics,
            frame_names=frames,
            tag_ids=observed_tag_ids,
        )
    finally:
        for subscription in subscriptions:
            node.destroy_subscription(subscription)
        node.destroy_node()
        if created_context:
            rclpy.shutdown()


def _tag_detection_topic(config: AgentConfig) -> str:
    table = config.calibration.get("table", {}).get("primary_table", {})
    return str(table.get("tag_detection_topic", "/tag_detections"))


def _tag_ids_from_detection_array(msg: Any) -> set[int]:
    ids: set[int] = set()
    for detection in getattr(msg, "detections", []):
        raw_id = getattr(detection, "id", None)
        if isinstance(raw_id, (list, tuple)):
            if raw_id:
                ids.add(int(raw_id[0]))
        elif raw_id is not None:
            ids.add(int(raw_id))
    return ids


def _frames_from_tf_text(text: str) -> set[str]:
    frames: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Frame "):
            parts = stripped.split()
            if len(parts) >= 2:
                frames.add(parts[1].strip(":"))
    return frames
