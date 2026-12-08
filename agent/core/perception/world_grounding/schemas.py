"""Minimal RGB-D types shared by the robot camera and perception service client."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class CameraInfo:
    frame_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("camera frame_id must not be empty")
        width = _positive_integer(self.width, "camera width")
        height = _positive_integer(self.height, "camera height")
        fx = _positive_number(self.fx, "camera fx")
        fy = _positive_number(self.fy, "camera fy")
        cx = _finite_number(self.cx, "camera cx")
        cy = _finite_number(self.cy, "camera cy")
        depth_scale = _positive_number(self.depth_scale, "camera depth_scale")
        object.__setattr__(self, "frame_id", self.frame_id.strip())
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "fx", fx)
        object.__setattr__(self, "fy", fy)
        object.__setattr__(self, "cx", cx)
        object.__setattr__(self, "cy", cy)
        object.__setattr__(self, "depth_scale", depth_scale)


@dataclass(frozen=True)
class RGBDFrame:
    rgb: Any
    depth: Any
    camera_info: CameraInfo
    timestamp: float
    masks: dict[str, Any] = field(default_factory=dict)
    detection_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rgb is None or self.depth is None:
            raise ValueError("RGB-D frame requires both rgb and depth data")
        if not isinstance(self.camera_info, CameraInfo):
            raise ValueError("RGB-D frame camera_info must be CameraInfo")
        timestamp = _finite_number(self.timestamp, "RGB-D timestamp")
        if timestamp < 0.0:
            raise ValueError("RGB-D timestamp must be non-negative")
        if not isinstance(self.masks, dict) or not isinstance(
            self.detection_metadata, dict
        ):
            raise ValueError("RGB-D masks and detection_metadata must be objects")
        object.__setattr__(self, "timestamp", timestamp)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _positive_number(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _positive_integer(value: Any, name: str) -> int:
    number = _finite_number(value, name)
    if not number.is_integer() or number < 1.0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)
