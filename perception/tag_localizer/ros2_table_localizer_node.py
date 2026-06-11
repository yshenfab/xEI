from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .table_localizer import TagObservation, TableLocalizer, TableLocalizerConfig
from .transforms import RigidTransform


class RosImportError(RuntimeError):
    """Raised when the ROS2 runtime dependencies are unavailable."""


def main() -> None:
    try:
        import rclpy
    except ImportError as exc:
        raise RosImportError("ros2_table_localizer_node requires rclpy in a ROS2 environment") from exc

    rclpy.init()
    node = TableLocalizerRosNode()
    try:
        rclpy.spin(node.node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


class TableLocalizerRosNode:
    """ROS2 bridge from apriltag detections to a table_frame TF."""

    def __init__(self):
        try:
            import rclpy
            from apriltag_msgs.msg import AprilTagDetectionArray
            from geometry_msgs.msg import PoseStamped
            from tf2_ros import Buffer, TransformBroadcaster, TransformListener
        except ImportError as exc:
            raise RosImportError(
                "TableLocalizerRosNode requires rclpy, apriltag_msgs, geometry_msgs, and tf2_ros"
            ) from exc

        self._rclpy = rclpy
        self._pose_msg_type = PoseStamped
        self.node = rclpy.create_node("table_localizer")
        self.node.declare_parameter("config_path", "")

        config_path = str(self.node.get_parameter("config_path").value or "")
        self.config = _load_config(config_path) if config_path else TableLocalizerConfig()
        self.localizer = TableLocalizer(self.config)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node)
        self.tf_broadcaster = TransformBroadcaster(self.node)
        self.pose_publisher = self.node.create_publisher(PoseStamped, "/table_pose", 10)
        self.subscription = self.node.create_subscription(
            AprilTagDetectionArray,
            self.config.tag_detection_topic,
            self._on_detections,
            10,
        )
        self.node.get_logger().info(
            "table_localizer subscribed to "
            f"{self.config.tag_detection_topic}; configured tags: "
            f"{[item.tag_id for item in self.config.tags]}"
        )

    def destroy_node(self) -> None:
        self.node.destroy_node()

    def _on_detections(self, msg: Any) -> None:
        detections = list(getattr(msg, "detections", []))
        if not detections:
            return
        for detection in detections:
            tag_id = _tag_id_from_detection(detection)
            tag_config = self.config.tag_config(tag_id)
            if tag_config is None:
                continue
            try:
                camera_to_tag = _camera_to_tag_from_detection(
                    detection,
                    fallback_camera_frame=self.config.camera_frame,
                    fallback_tag_frame=tag_config.tag_frame,
                )
                reference_to_camera = self._lookup_reference_to_camera(camera_to_tag.parent_frame)
                reference_to_table = self.localizer.estimate(
                    reference_to_camera=reference_to_camera,
                    observation=TagObservation(tag_id=tag_id, camera_to_tag=camera_to_tag),
                )
            except Exception as exc:
                self.node.get_logger().warn(f"Failed to localize table from tag {tag_id}: {exc}")
                continue
            self._publish_table_pose(reference_to_table, getattr(getattr(msg, "header", None), "stamp", None))
            if self.config.publish_tf:
                self._broadcast_table_tf(reference_to_table, getattr(getattr(msg, "header", None), "stamp", None))
            return

    def _lookup_reference_to_camera(self, camera_frame: str) -> RigidTransform:
        transform = self.tf_buffer.lookup_transform(
            self.config.reference_frame,
            camera_frame,
            self._rclpy.time.Time(),
        )
        return _transform_stamped_to_rigid(transform)

    def _publish_table_pose(self, transform: RigidTransform, stamp: Any | None) -> None:
        msg = self._pose_msg_type()
        msg.header.frame_id = transform.parent_frame
        if stamp is not None:
            msg.header.stamp = stamp
        msg.pose.position.x = transform.translation[0]
        msg.pose.position.y = transform.translation[1]
        msg.pose.position.z = transform.translation[2]
        msg.pose.orientation.x = transform.rotation_xyzw[0]
        msg.pose.orientation.y = transform.rotation_xyzw[1]
        msg.pose.orientation.z = transform.rotation_xyzw[2]
        msg.pose.orientation.w = transform.rotation_xyzw[3]
        self.pose_publisher.publish(msg)

    def _broadcast_table_tf(self, transform: RigidTransform, stamp: Any | None) -> None:
        try:
            from geometry_msgs.msg import TransformStamped
        except ImportError as exc:
            raise RosImportError("Broadcasting table TF requires geometry_msgs") from exc
        msg = TransformStamped()
        msg.header.frame_id = transform.parent_frame
        if stamp is not None:
            msg.header.stamp = stamp
        else:
            msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.child_frame_id = transform.child_frame
        msg.transform.translation.x = transform.translation[0]
        msg.transform.translation.y = transform.translation[1]
        msg.transform.translation.z = transform.translation[2]
        msg.transform.rotation.x = transform.rotation_xyzw[0]
        msg.transform.rotation.y = transform.rotation_xyzw[1]
        msg.transform.rotation.z = transform.rotation_xyzw[2]
        msg.transform.rotation.w = transform.rotation_xyzw[3]
        self.tf_broadcaster.sendTransform(msg)


def _load_config(config_path: str) -> TableLocalizerConfig:
    path = Path(config_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return TableLocalizerConfig.from_dict(data)


def _tag_id_from_detection(detection: Any) -> int:
    raw_id = getattr(detection, "id", None)
    if isinstance(raw_id, (list, tuple)):
        if not raw_id:
            raise ValueError("AprilTag detection id list is empty")
        return int(raw_id[0])
    return int(raw_id)


def _camera_to_tag_from_detection(
    detection: Any,
    *,
    fallback_camera_frame: str,
    fallback_tag_frame: str,
) -> RigidTransform:
    pose_holder = getattr(detection, "pose", None)
    pose = _extract_pose(pose_holder)
    frame_id = _extract_frame_id(pose_holder) or fallback_camera_frame
    return RigidTransform(
        parent_frame=frame_id,
        child_frame=fallback_tag_frame,
        translation=(
            float(pose.position.x),
            float(pose.position.y),
            float(pose.position.z),
        ),
        rotation_xyzw=(
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
            float(pose.orientation.w),
        ),
    )


def _extract_pose(value: Any) -> Any:
    current = value
    for _ in range(6):
        if hasattr(current, "position") and hasattr(current, "orientation"):
            return current
        if hasattr(current, "pose"):
            current = current.pose
            continue
        break
    raise ValueError("AprilTag detection does not contain a pose")


def _extract_frame_id(value: Any) -> str | None:
    current = value
    for _ in range(6):
        header = getattr(current, "header", None)
        frame_id = getattr(header, "frame_id", None)
        if frame_id:
            return str(frame_id)
        if hasattr(current, "pose"):
            current = current.pose
            continue
        break
    return None


def _transform_stamped_to_rigid(msg: Any) -> RigidTransform:
    translation = msg.transform.translation
    rotation = msg.transform.rotation
    return RigidTransform(
        parent_frame=str(msg.header.frame_id),
        child_frame=str(msg.child_frame_id),
        translation=(
            float(translation.x),
            float(translation.y),
            float(translation.z),
        ),
        rotation_xyzw=(
            float(rotation.x),
            float(rotation.y),
            float(rotation.z),
            float(rotation.w),
        ),
    )


if __name__ == "__main__":
    main()
