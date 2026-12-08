from __future__ import annotations

from dataclasses import replace
from math import asin, atan2, cos, isfinite, pi, sin
from typing import Any

from open.types import Pose, WorldObject


_POSE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def normalize_pose(pose: Pose | None) -> Pose:
    if pose is None:
        pose = {}
    if not isinstance(pose, dict):
        raise ValueError("pose must be an object")
    unknown_axes = set(pose) - set(_POSE_AXES)
    if unknown_axes:
        raise ValueError(f"pose contains unsupported axes: {sorted(unknown_axes)}")

    normalized: Pose = {}
    for axis in _POSE_AXES:
        value = pose.get(axis, 0.0)
        if isinstance(value, bool):
            raise ValueError(f"pose {axis} must be a finite number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"pose {axis} must be a finite number") from None
        if not isfinite(number):
            raise ValueError(f"pose {axis} must be a finite number")
        normalized[axis] = number
    return normalized


def compose_pose(parent: Pose, child: Pose) -> Pose:
    """Compose two 6D poses using the ROS fixed-axis roll/pitch/yaw convention."""

    parent_pose = normalize_pose(parent)
    child_pose = normalize_pose(child)
    parent_rotation = _rotation_matrix(parent_pose)
    child_rotation = _rotation_matrix(child_pose)
    rotation = _matrix_multiply(parent_rotation, child_rotation)
    translated_child = _matrix_vector_multiply(
        parent_rotation,
        (child_pose["x"], child_pose["y"], child_pose["z"]),
    )
    roll, pitch, yaw = _matrix_to_rpy(rotation)
    return {
        "x": parent_pose["x"] + translated_child[0],
        "y": parent_pose["y"] + translated_child[1],
        "z": parent_pose["z"] + translated_child[2],
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
    }


class FrameTransformer:
    def __init__(self, target_frame: str = "robot_base"):
        self.target_frame = _frame_name(target_frame, "target_frame")
        self._transforms: dict[tuple[str, str], Pose] = {}

    def add_static_transform(self, source_frame: str, target_frame: str, transform: Pose) -> None:
        source = _frame_name(source_frame, "source_frame")
        target = _frame_name(target_frame, "target_frame")
        self._transforms[(source, target)] = normalize_pose(transform)

    def transform_pose(self, pose: Pose, source_frame: str, target_frame: str | None = None) -> Pose:
        source = _frame_name(source_frame, "source_frame")
        target = (
            self.target_frame
            if target_frame is None
            else _frame_name(target_frame, "target_frame")
        )
        if source == target:
            return normalize_pose(pose)
        transform = self._transforms.get((source, target))
        if transform is None:
            raise ValueError(f"No transform registered from {source!r} to {target!r}")
        return compose_pose(transform, pose)

    def transform_object(self, obj: WorldObject, target_frame: str | None = None) -> WorldObject:
        target = (
            self.target_frame
            if target_frame is None
            else _frame_name(target_frame, "target_frame")
        )
        pose = self.transform_pose(obj.pose, obj.frame_id, target)
        metadata = dict(obj.metadata)
        metadata.setdefault("source_frame", obj.frame_id)
        return replace(obj, pose=pose, frame_id=target, metadata=metadata)


def _rotation_matrix(pose: Pose) -> tuple[tuple[float, float, float], ...]:
    roll, pitch, yaw = pose["roll"], pose["pitch"], pose["yaw"]
    cr, sr = cos(roll), sin(roll)
    cp, sp = cos(pitch), sin(pitch)
    cy, sy = cos(yaw), sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _matrix_multiply(
    left: tuple[tuple[float, float, float], ...],
    right: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        tuple(sum(left[row][k] * right[k][column] for k in range(3)) for column in range(3))
        for row in range(3)
    )


def _matrix_vector_multiply(
    matrix: tuple[tuple[float, float, float], ...],
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    return tuple(sum(matrix[row][column] * vector[column] for column in range(3)) for row in range(3))


def _matrix_to_rpy(matrix: tuple[tuple[float, float, float], ...]) -> tuple[float, float, float]:
    pitch = asin(max(-1.0, min(1.0, -matrix[2][0])))
    if abs(cos(pitch)) > 1e-9:
        return atan2(matrix[2][1], matrix[2][2]), pitch, atan2(matrix[1][0], matrix[0][0])
    if pitch > 0.0:
        return atan2(matrix[0][1], matrix[1][1]), pi / 2.0, 0.0
    return atan2(-matrix[0][1], matrix[1][1]), -pi / 2.0, 0.0


def _frame_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be empty")
    if value != value.strip():
        raise ValueError(f"{name} must not contain surrounding whitespace")
    return value
