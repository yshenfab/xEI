from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import time
from typing import Any

from core.perception.world_grounding.schemas import CameraInfo, RGBDFrame


@dataclass(frozen=True)
class RGBDSubscriberConfig:
    rgb_topic: str = "/camera/color/image_raw"
    depth_topic: str = "/camera/aligned_depth_to_color/image_raw"
    camera_info_topic: str = "/camera/color/camera_info"
    depth_scale: float = 1.0
    sync_queue_size: int = 10
    sync_slop_s: float = 0.05

    def __post_init__(self) -> None:
        for name in ("rgb_topic", "depth_topic", "camera_info_topic"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"RGB-D {name} must not be empty")
        if isinstance(self.depth_scale, bool):
            raise ValueError("RGB-D depth_scale must be positive and finite")
        if isinstance(self.sync_slop_s, bool):
            raise ValueError("RGB-D sync_slop_s must be finite and non-negative")
        depth_scale = float(self.depth_scale)
        sync_slop_s = float(self.sync_slop_s)
        if not isfinite(depth_scale) or depth_scale <= 0.0:
            raise ValueError("RGB-D depth_scale must be positive and finite")
        if not isfinite(sync_slop_s) or sync_slop_s < 0.0:
            raise ValueError("RGB-D sync_slop_s must be finite and non-negative")
        if isinstance(self.sync_queue_size, bool):
            raise ValueError("RGB-D sync_queue_size must be a positive integer")
        queue_size = float(self.sync_queue_size)
        if not isfinite(queue_size) or not queue_size.is_integer() or queue_size < 1.0:
            raise ValueError("RGB-D sync_queue_size must be a positive integer")
        object.__setattr__(self, "depth_scale", depth_scale)
        object.__setattr__(self, "sync_slop_s", sync_slop_s)
        object.__setattr__(self, "sync_queue_size", int(queue_size))


class RGBDSubscriber:
    """ROS2 RGB-D subscription skeleton.

    In a ROS2 runtime, create this with an rclpy node. In tests or early
    integration, call ``set_latest_frame`` directly with a prepared RGBDFrame.
    """

    def __init__(self, *, node: Any | None = None, config: RGBDSubscriberConfig | None = None):
        self.node = node
        self.config = config or RGBDSubscriberConfig()
        self._latest_frame: RGBDFrame | None = None
        self._latest_rgb: Any | None = None
        self._latest_depth: Any | None = None
        self._latest_camera_info: CameraInfo | None = None
        self._latest_rgb_stamp: float | None = None
        self._latest_depth_stamp: float | None = None
        self._subscriptions: list[Any] = []
        self._sync: Any | None = None
        self._bridge: Any | None = None
        if node is not None:
            self._try_create_subscriptions()

    @classmethod
    def from_config(cls, *, node: Any | None, data: dict[str, Any]) -> "RGBDSubscriber":
        if not isinstance(data, dict):
            raise ValueError("RGB-D config must be an object")
        camera = data.get("camera", data)
        if not isinstance(camera, dict):
            raise ValueError("RGB-D camera config must be an object")
        return cls(
            node=node,
            config=RGBDSubscriberConfig(
                rgb_topic=camera.get("rgb_topic", "/camera/color/image_raw"),
                depth_topic=camera.get(
                    "depth_topic", "/camera/aligned_depth_to_color/image_raw"
                ),
                camera_info_topic=camera.get(
                    "camera_info_topic", "/camera/color/camera_info"
                ),
                depth_scale=camera.get("depth_scale", 1.0),
                sync_queue_size=camera.get("sync_queue_size", 10),
                sync_slop_s=camera.get("sync_slop_s", 0.05),
            ),
        )

    def latest_frame(self) -> RGBDFrame | None:
        return self._latest_frame

    def set_latest_frame(self, frame: RGBDFrame) -> None:
        self._latest_frame = frame

    def _try_create_subscriptions(self) -> None:
        try:
            from cv_bridge import CvBridge
            from sensor_msgs.msg import CameraInfo as CameraInfoMsg
            from sensor_msgs.msg import Image
        except ImportError:
            self._log_warn("RGBDSubscriber requires cv_bridge and sensor_msgs in ROS2 runtime.")
            return
        self._bridge = CvBridge()
        try:
            from message_filters import ApproximateTimeSynchronizer, Subscriber
        except ImportError:
            self._log_warn("message_filters is unavailable; falling back to timestamp-checked latest RGB-D frames.")
            self._subscriptions.extend(
                [
                    self.node.create_subscription(
                        Image, self.config.rgb_topic, self._on_rgb, self.config.sync_queue_size
                    ),
                    self.node.create_subscription(
                        Image, self.config.depth_topic, self._on_depth, self.config.sync_queue_size
                    ),
                    self.node.create_subscription(
                        CameraInfoMsg,
                        self.config.camera_info_topic,
                        self._on_camera_info,
                        self.config.sync_queue_size,
                    ),
                ]
            )
            return
        rgb_sub = Subscriber(self.node, Image, self.config.rgb_topic)
        depth_sub = Subscriber(self.node, Image, self.config.depth_topic)
        camera_info_sub = Subscriber(self.node, CameraInfoMsg, self.config.camera_info_topic)
        self._subscriptions.extend([rgb_sub, depth_sub, camera_info_sub])
        self._sync = ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub, camera_info_sub],
            queue_size=self.config.sync_queue_size,
            slop=self.config.sync_slop_s,
        )
        self._sync.registerCallback(self._on_synced_rgbd)

    def _on_synced_rgbd(self, rgb_msg: Any, depth_msg: Any, camera_info_msg: Any) -> None:
        rgb_stamp = _message_stamp_s(rgb_msg)
        depth_stamp = _message_stamp_s(depth_msg)
        self._latest_rgb = self._bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
        self._latest_depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        self._latest_camera_info = _camera_info_from_msg(camera_info_msg, self.config.depth_scale)
        self._latest_rgb_stamp = rgb_stamp
        self._latest_depth_stamp = depth_stamp
        self._latest_frame = RGBDFrame(
            rgb=self._latest_rgb,
            depth=self._latest_depth,
            camera_info=self._latest_camera_info,
            timestamp=max(rgb_stamp, depth_stamp),
        )

    def _on_rgb(self, msg: Any) -> None:
        self._latest_rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        self._latest_rgb_stamp = _message_stamp_s(msg)
        self._try_build_frame()

    def _on_depth(self, msg: Any) -> None:
        self._latest_depth = self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self._latest_depth_stamp = _message_stamp_s(msg)
        self._try_build_frame()

    def _on_camera_info(self, msg: Any) -> None:
        self._latest_camera_info = _camera_info_from_msg(msg, self.config.depth_scale)
        self._try_build_frame()

    def _try_build_frame(self) -> None:
        if self._latest_rgb is None or self._latest_depth is None or self._latest_camera_info is None:
            return
        if self._latest_rgb_stamp is None or self._latest_depth_stamp is None:
            return
        frame_delta = abs(self._latest_rgb_stamp - self._latest_depth_stamp)
        if frame_delta > self.config.sync_slop_s:
            self._log_warn(
                f"RGB-D frame timestamps differ by {frame_delta:.3f}s; "
                f"waiting for frames within sync_slop_s={self.config.sync_slop_s:.3f}s."
            )
            return
        self._latest_frame = RGBDFrame(
            rgb=self._latest_rgb,
            depth=self._latest_depth,
            camera_info=self._latest_camera_info,
            timestamp=max(self._latest_rgb_stamp, self._latest_depth_stamp),
        )

    def _log_warn(self, message: str) -> None:
        if self.node is not None and hasattr(self.node, "get_logger"):
            self.node.get_logger().warn(message)


def _message_stamp_s(msg: Any) -> float:
    stamp = getattr(getattr(msg, "header", None), "stamp", None)
    if stamp is None:
        return time()
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is None or nanosec is None:
        return time()
    return float(sec) + float(nanosec) * 1e-9


def _camera_info_from_msg(msg: Any, depth_scale: float) -> CameraInfo:
    return CameraInfo(
        frame_id=str(msg.header.frame_id),
        width=int(msg.width),
        height=int(msg.height),
        fx=float(msg.k[0]),
        fy=float(msg.k[4]),
        cx=float(msg.k[2]),
        cy=float(msg.k[5]),
        depth_scale=depth_scale,
    )
