"""Coordinate-frame transform helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Tuple

from .schemas import Pose, Quaternion, Vector3


@dataclass(frozen=True)
class Transform:
    """Rigid transform from source_frame to target_frame.

    The current lightweight implementation applies translation and preserves
    orientation. It is intentionally simple for early integration; ROS tf2 can
    replace it through RosTfTransformer below.
    """

    source_frame: str
    target_frame: str
    translation: Vector3 = Vector3(0.0, 0.0, 0.0)
    rotation: Quaternion = Quaternion.identity()


class FrameTransformer(ABC):
    @abstractmethod
    def transform_pose(self, pose: Pose, target_frame: str) -> Pose:
        raise NotImplementedError


class IdentityTransformer(FrameTransformer):
    """Return poses unchanged unless only the frame label needs normalizing."""

    def transform_pose(self, pose: Pose, target_frame: str) -> Pose:
        if pose.frame_id == target_frame:
            return pose
        return Pose(
            frame_id=target_frame,
            position=pose.position,
            orientation=pose.orientation,
        )


class StaticFrameTransformer(FrameTransformer):
    """Small transform registry for tests, demos, and non-ROS usage."""

    def __init__(self):
        self._transforms: Dict[Tuple[str, str], Transform] = {}

    def add_transform(self, transform: Transform) -> None:
        self._transforms[(transform.source_frame, transform.target_frame)] = transform

    def transform_pose(self, pose: Pose, target_frame: str) -> Pose:
        if pose.frame_id == target_frame:
            return pose

        transform = self._transforms.get((pose.frame_id, target_frame))
        if transform is None:
            raise KeyError(f"No transform from {pose.frame_id} to {target_frame}")

        return Pose(
            frame_id=target_frame,
            position=Vector3(
                pose.position.x + transform.translation.x,
                pose.position.y + transform.translation.y,
                pose.position.z + transform.translation.z,
            ),
            orientation=pose.orientation,
        )


class RosTfTransformer(FrameTransformer):
    """Adapter around a ROS2 tf buffer.

    This class is intentionally small because ROS message imports are only
    available inside a ROS environment.
    """

    def __init__(self, tf_buffer):
        self._tf_buffer = tf_buffer

    def transform_pose(self, pose: Pose, target_frame: str) -> Pose:
        try:
            from geometry_msgs.msg import PoseStamped
        except ImportError as exc:
            raise RuntimeError("RosTfTransformer requires geometry_msgs") from exc

        msg = PoseStamped()
        msg.header.frame_id = pose.frame_id
        msg.pose.position.x = pose.position.x
        msg.pose.position.y = pose.position.y
        msg.pose.position.z = pose.position.z
        msg.pose.orientation.x = pose.orientation.x
        msg.pose.orientation.y = pose.orientation.y
        msg.pose.orientation.z = pose.orientation.z
        msg.pose.orientation.w = pose.orientation.w

        transformed = self._tf_buffer.transform(msg, target_frame)
        return Pose(
            frame_id=target_frame,
            position=Vector3(
                transformed.pose.position.x,
                transformed.pose.position.y,
                transformed.pose.position.z,
            ),
            orientation=Quaternion(
                transformed.pose.orientation.x,
                transformed.pose.orientation.y,
                transformed.pose.orientation.z,
                transformed.pose.orientation.w,
            ),
        )
