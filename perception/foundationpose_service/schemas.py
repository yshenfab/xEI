from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .image_codec import decode_array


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraInfo":
        return cls(
            frame_id=str(data.get("frame_id", "camera_color_optical_frame")),
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            depth_scale=float(data.get("depth_scale", 1.0)),
        )


@dataclass(frozen=True)
class RGBDRequest:
    rgb: Any
    depth: Any
    camera_info: CameraInfo
    timestamp: float | None = None
    masks: dict[str, Any] = field(default_factory=dict)
    detection_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RGBDRequest":
        return cls(
            rgb=decode_array(data["rgb"]),
            depth=decode_array(data["depth"]),
            camera_info=CameraInfo.from_dict(data["camera_info"]),
            timestamp=float(data["timestamp"]) if data.get("timestamp") is not None else None,
            masks={
                str(name): decode_array(mask_payload)
                for name, mask_payload in dict(data.get("masks", {})).items()
            },
            detection_metadata={
                str(name): dict(metadata)
                for name, metadata in dict(data.get("detection_metadata", {})).items()
                if isinstance(metadata, dict)
            },
        )


@dataclass(frozen=True)
class EstimateRequest:
    target_queries: list[str] = field(default_factory=list)
    scene_id: str | None = None
    rgbd: RGBDRequest | None = None
    output_frame: str = "robot_base"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EstimateRequest":
        rgbd = RGBDRequest.from_dict(data["rgbd"]) if isinstance(data.get("rgbd"), dict) else None
        return cls(
            target_queries=[str(item) for item in data.get("target_queries", [])],
            scene_id=data.get("scene_id"),
            rgbd=rgbd,
            output_frame=str(data.get("output_frame", "robot_base")),
        )


@dataclass(frozen=True)
class ServiceObject:
    name: str
    frame_id: str
    confidence: float
    pose: dict[str, float]
    skills: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "frame_id": self.frame_id,
            "confidence": self.confidence,
            "pose": self.pose,
            "skills": self.skills,
            "roles": self.roles,
            "metadata": self.metadata,
        }
