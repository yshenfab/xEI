from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .transforms import RigidTransform


@dataclass(frozen=True)
class TagObservation:
    """Runtime tag pose estimated from an image."""

    tag_id: int
    camera_to_tag: RigidTransform
    confidence: float | None = None
    timestamp: float | None = None


@dataclass(frozen=True)
class TableTagConfig:
    """Fixed relationship between one physical tag and the table frame."""

    tag_id: int
    tag_frame: str
    tag_to_table: RigidTransform
    size_m: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, table_frame: str) -> "TableTagConfig":
        tag_id = int(data["id"])
        tag_frame = str(data.get("frame_id", f"tag_{tag_id}"))
        tag_to_table = RigidTransform.from_dict(
            data.get("tag_to_table", {}),
            parent_frame=tag_frame,
            child_frame=table_frame,
        )
        size_m = float(data["size_m"]) if data.get("size_m") is not None else None
        return cls(tag_id=tag_id, tag_frame=tag_frame, tag_to_table=tag_to_table, size_m=size_m)


@dataclass(frozen=True)
class TableLocalizerConfig:
    """Configuration for converting tag detections into a table frame."""

    reference_frame: str = "robot_base"
    camera_frame: str = "camera_color_optical_frame"
    table_frame: str = "table_frame"
    tags: tuple[TableTagConfig, ...] = ()
    tag_detection_topic: str = "/tag_detections"
    publish_tf: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TableLocalizerConfig":
        table_frame = str(data.get("table_frame", "table_frame"))
        return cls(
            reference_frame=str(data.get("reference_frame", "robot_base")),
            camera_frame=str(data.get("camera_frame", "camera_color_optical_frame")),
            table_frame=table_frame,
            tags=tuple(TableTagConfig.from_dict(item, table_frame=table_frame) for item in data.get("tags", [])),
            tag_detection_topic=str(data.get("tag_detection_topic", "/tag_detections")),
            publish_tf=bool(data.get("publish_tf", True)),
        )

    def tag_config(self, tag_id: int) -> TableTagConfig | None:
        for item in self.tags:
            if item.tag_id == tag_id:
                return item
        return None


class TableLocalizer:
    """Estimate the current table frame from configured tag observations."""

    def __init__(self, config: TableLocalizerConfig):
        self.config = config

    def estimate(
        self,
        *,
        reference_to_camera: RigidTransform,
        observation: TagObservation,
    ) -> RigidTransform:
        tag_config = self.config.tag_config(observation.tag_id)
        if tag_config is None:
            known = ", ".join(str(item.tag_id) for item in self.config.tags) or "none"
            raise KeyError(f"Tag id {observation.tag_id} is not configured; known ids: {known}")
        camera_to_tag = observation.camera_to_tag
        if camera_to_tag.child_frame != tag_config.tag_frame:
            camera_to_tag = RigidTransform(
                parent_frame=camera_to_tag.parent_frame,
                child_frame=tag_config.tag_frame,
                translation=camera_to_tag.translation,
                rotation_xyzw=camera_to_tag.rotation_xyzw,
            )
        return estimate_reference_to_table(
            reference_to_camera=reference_to_camera,
            camera_to_tag=camera_to_tag,
            tag_to_table=tag_config.tag_to_table,
        )


def estimate_reference_to_table(
    *,
    reference_to_camera: RigidTransform,
    camera_to_tag: RigidTransform,
    tag_to_table: RigidTransform,
) -> RigidTransform:
    """Apply ``T_ref_table = T_ref_camera * T_camera_tag * T_tag_table``."""

    return reference_to_camera.compose(camera_to_tag).compose(tag_to_table)
