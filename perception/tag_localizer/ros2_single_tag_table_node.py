"""ROS 2 single-AprilTag table-frame localizer for a moving camera base."""

from __future__ import annotations

from collections import deque
import json
import math
import time

import cv2
import numpy as np

from .single_tag_core import (
    PoseAggregate,
    PoseEstimate,
    detect_single_tag_pose,
    quaternion_xyzw_from_rotation_matrix,
    robust_average_pose,
    rotation_distance_rad,
)


def main() -> None:
    import rclpy

    rclpy.init()
    node = SingleTagTableLocalizerNode()
    try:
        rclpy.spin(node.node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


class SingleTagTableLocalizerNode:
    """Detect one fixed tag and publish a validity-gated live table TF."""

    def __init__(self) -> None:
        import rclpy
        from cv_bridge import CvBridge
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import Bool, String
        from tf2_ros import TransformBroadcaster
        from rclpy.qos import qos_profile_sensor_data

        self._rclpy = rclpy
        self._pose_type = PoseStamped
        self._bool_type = Bool
        self._string_type = String
        self.node = rclpy.create_node("single_tag_table_localizer")
        self._declare_parameters()

        self.tag_id = int(self._parameter("tag_id"))
        self.tag_size_m = float(self._parameter("tag_size_m"))
        self.tag_family = str(self._parameter("tag_family"))
        self.image_topic = str(self._parameter("image_topic"))
        self.camera_info_topic = str(self._parameter("camera_info_topic"))
        self.configured_camera_frame = str(self._parameter("camera_frame"))
        self.table_frame = str(self._parameter("table_frame"))
        self.window_size = int(self._parameter("window_size"))
        self.minimum_inlier_fraction = float(self._parameter("minimum_inlier_fraction"))
        self.max_reprojection_rms_px = float(self._parameter("max_reprojection_rms_px"))
        self.stable_translation_rms_m = float(self._parameter("stable_translation_rms_m"))
        self.stable_rotation_rms_rad = math.radians(float(self._parameter("stable_rotation_rms_deg")))
        self.reset_translation_m = float(self._parameter("reset_translation_m"))
        self.reset_rotation_rad = math.radians(float(self._parameter("reset_rotation_deg")))
        self.tag_lost_timeout_s = float(self._parameter("tag_lost_timeout_s"))
        publish_rate_hz = float(self._parameter("publish_rate_hz"))

        if self.window_size < 4:
            raise ValueError("window_size must be at least 4")
        if self.tag_size_m <= 0.0:
            raise ValueError("tag_size_m must be positive")

        self.bridge = CvBridge()
        self.camera_matrix: np.ndarray | None = None
        self.distortion = np.zeros(5, dtype=np.float64)
        self.camera_frame = self.configured_camera_frame
        self.samples: deque[PoseEstimate] = deque(maxlen=self.window_size)
        self.locked_pose: PoseAggregate | None = None
        self.valid = False
        self.state = "waiting_for_camera_info"
        self.last_seen_monotonic: float | None = None
        self.last_reprojection_rms_px: float | None = None
        self.frames_seen = 0
        self.detections_seen = 0
        self.unstable_windows = 0
        self.last_status_publish_monotonic = 0.0

        self.tf_broadcaster = TransformBroadcaster(self.node)
        self.pose_publisher = self.node.create_publisher(PoseStamped, "/table_pose", 10)
        self.valid_publisher = self.node.create_publisher(Bool, "/table_localization/valid", 10)
        self.status_publisher = self.node.create_publisher(String, "/table_localization/status", 10)
        self.info_subscription = self.node.create_subscription(
            CameraInfo, self.camera_info_topic, self._on_camera_info, qos_profile_sensor_data
        )
        self.image_subscription = self.node.create_subscription(
            Image, self.image_topic, self._on_image, qos_profile_sensor_data
        )
        self.timer = self.node.create_timer(1.0 / publish_rate_hz, self._on_timer)
        self.node.get_logger().info(
            f"single-tag table localizer: family={self.tag_family}, id={self.tag_id}, "
            f"size={self.tag_size_m:.3f} m, window={self.window_size}, "
            f"image={self.image_topic}, table_frame={self.table_frame}"
        )

    def destroy_node(self) -> None:
        self.node.destroy_node()

    def _declare_parameters(self) -> None:
        defaults = {
            "tag_id": 1,
            "tag_size_m": 0.056,
            "tag_family": "tag36h11",
            "image_topic": "/camera/camera/color/image_raw",
            "camera_info_topic": "/camera/camera/color/camera_info",
            "camera_frame": "camera_color_optical_frame",
            "table_frame": "table_frame",
            "window_size": 30,
            "minimum_inlier_fraction": 0.8,
            "max_reprojection_rms_px": 1.0,
            "stable_translation_rms_m": 0.004,
            "stable_rotation_rms_deg": 1.5,
            "reset_translation_m": 0.015,
            "reset_rotation_deg": 2.0,
            "tag_lost_timeout_s": 0.75,
            "publish_rate_hz": 10.0,
        }
        for name, value in defaults.items():
            self.node.declare_parameter(name, value)

    def _parameter(self, name: str):
        return self.node.get_parameter(name).value

    def _on_camera_info(self, message) -> None:
        matrix = np.asarray(message.k, dtype=np.float64).reshape(3, 3)
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            self.node.get_logger().warn("ignoring invalid camera matrix")
            return
        self.camera_matrix = matrix
        self.distortion = np.asarray(message.d, dtype=np.float64).reshape(-1)
        if message.header.frame_id:
            self.camera_frame = str(message.header.frame_id)
        if self.state == "waiting_for_camera_info":
            self.state = "acquiring"

    def _on_image(self, message) -> None:
        self.frames_seen += 1
        if self.camera_matrix is None:
            return
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            estimate = detect_single_tag_pose(
                image,
                self.camera_matrix,
                self.distortion,
                tag_id=self.tag_id,
                tag_size_m=self.tag_size_m,
                family=self.tag_family,
            )
        except (cv2.error, RuntimeError, ValueError) as exc:
            self.node.get_logger().warn(f"AprilTag pose estimation failed: {exc}")
            return
        if estimate is None or estimate.reprojection_rms_px > self.max_reprojection_rms_px:
            return

        now = time.monotonic()
        self.last_seen_monotonic = now
        self.last_reprojection_rms_px = estimate.reprojection_rms_px
        self.detections_seen += 1

        if self.locked_pose is not None:
            translation_change = float(
                np.linalg.norm(estimate.translation_m - self.locked_pose.translation_m)
            )
            rotation_change = rotation_distance_rad(
                self.locked_pose.rotation_matrix, estimate.rotation_matrix
            )
            if (
                translation_change > self.reset_translation_m
                or rotation_change > self.reset_rotation_rad
            ):
                self._invalidate("motion_detected")
                self.samples.append(estimate)
                return

        self.samples.append(estimate)
        if len(self.samples) < self.window_size:
            if not self.valid:
                self.state = "acquiring"
            return

        aggregate = robust_average_pose(tuple(self.samples))
        minimum_inliers = math.ceil(self.window_size * self.minimum_inlier_fraction)
        stable = (
            aggregate.inlier_count >= minimum_inliers
            and aggregate.translation_rms_m <= self.stable_translation_rms_m
            and aggregate.rotation_rms_rad <= self.stable_rotation_rms_rad
        )
        if stable:
            was_valid = self.valid
            self.unstable_windows = 0
            self.locked_pose = aggregate
            self.valid = True
            self.state = "tracking"
            if not was_valid:
                x, y, z = aggregate.translation_m
                self.node.get_logger().info(
                    "table_frame locked after "
                    f"{self.window_size} frames: xyz=({x:.4f}, {y:.4f}, {z:.4f}) m, "
                    f"translation_rms={aggregate.translation_rms_m * 1000.0:.2f} mm, "
                    f"rotation_rms={math.degrees(aggregate.rotation_rms_rad):.3f} deg"
                )
        elif self.valid:
            # A single marginal window is common with a small, oblique tag.
            # Pose jumps still invalidate immediately above; this hysteresis
            # only prevents validity chatter from isolated noisy windows.
            self.unstable_windows += 1
            if self.unstable_windows >= 5:
                self._invalidate("unstable_observations")

    def _on_timer(self) -> None:
        now = time.monotonic()
        if self.last_seen_monotonic is None or now - self.last_seen_monotonic > self.tag_lost_timeout_s:
            if self.valid or self.samples:
                self._invalidate("tag_lost")
            elif self.camera_matrix is not None:
                self.state = "tag_not_visible"

        valid_message = self._bool_type()
        valid_message.data = bool(self.valid)
        self.valid_publisher.publish(valid_message)
        if self.valid and self.locked_pose is not None:
            self._publish_pose_and_tf(self.locked_pose)
        if now - self.last_status_publish_monotonic >= 1.0:
            self._publish_status()
            self.last_status_publish_monotonic = now

    def _invalidate(self, reason: str) -> None:
        if self.valid:
            self.node.get_logger().warn(f"table_frame invalidated: {reason}; reacquiring")
        self.valid = False
        self.state = reason
        self.locked_pose = None
        self.unstable_windows = 0
        self.samples.clear()

    def _publish_pose_and_tf(self, pose: PoseAggregate) -> None:
        from geometry_msgs.msg import TransformStamped

        stamp = self.node.get_clock().now().to_msg()
        quaternion = quaternion_xyzw_from_rotation_matrix(pose.rotation_matrix)

        pose_message = self._pose_type()
        pose_message.header.stamp = stamp
        pose_message.header.frame_id = self.camera_frame
        pose_message.pose.position.x = float(pose.translation_m[0])
        pose_message.pose.position.y = float(pose.translation_m[1])
        pose_message.pose.position.z = float(pose.translation_m[2])
        pose_message.pose.orientation.x = quaternion[0]
        pose_message.pose.orientation.y = quaternion[1]
        pose_message.pose.orientation.z = quaternion[2]
        pose_message.pose.orientation.w = quaternion[3]
        self.pose_publisher.publish(pose_message)

        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = self.camera_frame
        transform.child_frame_id = self.table_frame
        transform.transform.translation.x = float(pose.translation_m[0])
        transform.transform.translation.y = float(pose.translation_m[1])
        transform.transform.translation.z = float(pose.translation_m[2])
        transform.transform.rotation.x = quaternion[0]
        transform.transform.rotation.y = quaternion[1]
        transform.transform.rotation.z = quaternion[2]
        transform.transform.rotation.w = quaternion[3]
        self.tf_broadcaster.sendTransform(transform)

    def _publish_status(self) -> None:
        pose = self.locked_pose
        payload = {
            "state": self.state,
            "valid": self.valid,
            "tag_family": self.tag_family,
            "tag_id": self.tag_id,
            "tag_size_m": self.tag_size_m,
            "samples": len(self.samples),
            "window_size": self.window_size,
            "frames_seen": self.frames_seen,
            "detections_seen": self.detections_seen,
            "camera_frame": self.camera_frame,
            "table_frame": self.table_frame,
            "last_reprojection_rms_px": self.last_reprojection_rms_px,
            "translation_rms_m": None if pose is None else pose.translation_rms_m,
            "rotation_rms_deg": None
            if pose is None
            else math.degrees(pose.rotation_rms_rad),
        }
        message = self._string_type()
        message.data = json.dumps(payload, sort_keys=True)
        self.status_publisher.publish(message)


if __name__ == "__main__":
    main()
