#!/usr/bin/env python3
"""Capture one synchronized RGB-D frame and camera intrinsics from ROS 2."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


def _stamp_seconds(message) -> float:
    stamp = message.header.stamp
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class RGBDCapture(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("foundationpose_rgbd_capture")
        self.args = args
        self.bridge = CvBridge()
        self.rgb_message = None
        self.depth_message = None
        self.info_message = None
        self.completed = False
        self.create_subscription(Image, args.rgb_topic, self._on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, args.depth_topic, self._on_depth, qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, args.camera_info_topic, self._on_info, qos_profile_sensor_data
        )
        self.create_timer(0.02, self._try_save)

    def _on_rgb(self, message: Image) -> None:
        self.rgb_message = message

    def _on_depth(self, message: Image) -> None:
        self.depth_message = message

    def _on_info(self, message: CameraInfo) -> None:
        self.info_message = message

    def _try_save(self) -> None:
        if self.completed or not all(
            (self.rgb_message, self.depth_message, self.info_message)
        ):
            return
        rgb_stamp = _stamp_seconds(self.rgb_message)
        depth_stamp = _stamp_seconds(self.depth_message)
        if abs(rgb_stamp - depth_stamp) > self.args.max_timestamp_delta:
            return

        rgb = self.bridge.imgmsg_to_cv2(self.rgb_message, desired_encoding="rgb8")
        depth = self.bridge.imgmsg_to_cv2(
            self.depth_message, desired_encoding="passthrough"
        )
        if rgb.shape[:2] != depth.shape[:2]:
            raise RuntimeError(
                f"RGB/depth shapes do not match: {rgb.shape} versus {depth.shape}"
            )

        output_dir = Path(self.args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "rgb.npy", rgb, allow_pickle=False)
        np.save(output_dir / "depth.npy", depth, allow_pickle=False)
        cv2.imwrite(str(output_dir / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        valid = depth[depth > 0]
        if valid.size:
            lower, upper = np.percentile(valid.astype(np.float32), [2.0, 98.0])
            scale = max(float(upper - lower), 1.0)
            preview = np.clip((depth.astype(np.float32) - lower) / scale, 0.0, 1.0)
            preview = cv2.applyColorMap((preview * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            preview[depth == 0] = 0
            cv2.imwrite(str(output_dir / "depth_preview.png"), preview)

        info = self.info_message
        metadata = {
            "rgb_topic": self.args.rgb_topic,
            "depth_topic": self.args.depth_topic,
            "camera_info_topic": self.args.camera_info_topic,
            "rgb_timestamp": rgb_stamp,
            "depth_timestamp": depth_stamp,
            "timestamp_delta_seconds": abs(rgb_stamp - depth_stamp),
            "frame_id": str(info.header.frame_id),
            "width": int(info.width),
            "height": int(info.height),
            "fx": float(info.k[0]),
            "fy": float(info.k[4]),
            "cx": float(info.k[2]),
            "cy": float(info.k[5]),
            "distortion_model": str(info.distortion_model),
            "distortion_coefficients": [float(value) for value in info.d],
            "depth_scale": float(self.args.depth_scale),
            "rgb_dtype": str(rgb.dtype),
            "rgb_shape": list(rgb.shape),
            "depth_dtype": str(depth.dtype),
            "depth_shape": list(depth.shape),
            "valid_depth_fraction": float(np.count_nonzero(depth) / depth.size),
        }
        (output_dir / "camera_info.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(metadata, ensure_ascii=False))
        self.completed = True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rgb-topic", default="/camera/camera/color/image_raw")
    parser.add_argument(
        "--depth-topic", default="/camera/camera/aligned_depth_to_color/image_raw"
    )
    parser.add_argument(
        "--camera-info-topic", default="/camera/camera/color/camera_info"
    )
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument("--max-timestamp-delta", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()

    rclpy.init()
    node = RGBDCapture(args)
    deadline = time.monotonic() + args.timeout
    try:
        while rclpy.ok() and not node.completed and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not node.completed:
        raise RuntimeError("Timed out waiting for a synchronized RGB-D frame")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
