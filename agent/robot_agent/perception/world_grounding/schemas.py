"""Shared data structures for the world grounding module.

The grounding layer translates sensor observations into a structured
WorldState that can be consumed by skill planning and embodied runtime code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class ObjectStatus(str, Enum):
    """Visibility and tracking state of an object instance."""

    VISIBLE = "visible"
    OCCLUDED = "occluded"
    LOST = "lost"
    UNKNOWN = "unknown"


class RiskLevel(str, Enum):
    """Coarse safety risk level for downstream execution."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Vector3:
    x: float
    y: float
    z: float

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass(frozen=True)
class Quaternion:
    x: float
    y: float
    z: float
    w: float

    @staticmethod
    def identity() -> "Quaternion":
        return Quaternion(0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Pose:
    """A 6D pose expressed in a named coordinate frame."""

    frame_id: str
    position: Vector3
    orientation: Quaternion = field(default_factory=Quaternion.identity)


@dataclass(frozen=True)
class BoundingBox2D:
    """Pixel-space bounding box in xyxy format."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return max(0, self.x_max - self.x_min)

    @property
    def height(self) -> int:
        return max(0, self.y_max - self.y_min)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    def clamp(self, image_width: int, image_height: int) -> "BoundingBox2D":
        return BoundingBox2D(
            x_min=max(0, min(self.x_min, image_width - 1)),
            y_min=max(0, min(self.y_min, image_height - 1)),
            x_max=max(0, min(self.x_max, image_width)),
            y_max=max(0, min(self.y_max, image_height)),
        )


@dataclass(frozen=True)
class BoundingBox3D:
    size: Vector3


@dataclass(frozen=True)
class CameraInfo:
    """Minimal pinhole camera model required for RGB-D backprojection."""

    frame_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 1.0


@dataclass(frozen=True)
class RGBDFrame:
    """Synchronized RGB-D observation.

    rgb and depth are intentionally typed as Any so the module can work with
    numpy arrays, ROS image conversions, or test doubles without forcing one
    runtime dependency at schema level.
    """

    rgb: Any
    depth: Any
    camera_info: CameraInfo
    timestamp: float
    masks: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox_2d: BoundingBox2D
    mask: Optional[Any] = None


@dataclass(frozen=True)
class ObjectTemplate:
    """Known object prior used by pose estimation and skill grounding."""

    label: str
    point_cloud_path: Optional[str] = None
    mesh_path: Optional[str] = None
    default_size: Optional[Vector3] = None
    skills: List[str] = field(default_factory=list)
    roles: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def matches(self, query: str) -> bool:
        q = query.strip().lower()
        return q == self.label.lower()


@dataclass(frozen=True)
class ObjectInstance:
    id: str
    label: str
    confidence: float
    pose: Pose
    skills: List[str] = field(default_factory=list)
    roles: List[str] = field(default_factory=list)
    bbox_2d: Optional[BoundingBox2D] = None
    bbox_3d: Optional[BoundingBox3D] = None
    point_cloud_ref: Optional[str] = None
    graspable: bool = False
    reachable: bool = False
    status: ObjectStatus = ObjectStatus.VISIBLE
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpatialRelation:
    subject: str
    relation: str
    object: str
    confidence: float = 1.0


@dataclass(frozen=True)
class SafetyState:
    inside_workspace: bool
    collision_risk: RiskLevel = RiskLevel.UNKNOWN
    notes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class WorldState:
    scene_id: str
    timestamp: float
    frame_id: str
    objects: List[ObjectInstance] = field(default_factory=list)
    relations: List[SpatialRelation] = field(default_factory=list)
    safety: SafetyState = field(
        default_factory=lambda: SafetyState(
            inside_workspace=False,
            collision_risk=RiskLevel.UNKNOWN,
        )
    )
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_object(self, object_id_or_label: str) -> Optional[ObjectInstance]:
        needle = object_id_or_label.strip().lower()
        for obj in self.objects:
            names = [obj.id, obj.label]
            if any(needle == name.lower() for name in names):
                return obj
        return None

    def require_object(self, object_id_or_label: str) -> ObjectInstance:
        obj = self.get_object(object_id_or_label)
        if obj is None:
            raise KeyError(f"Object not found in WorldState: {object_id_or_label}")
        return obj

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def find_template(
    templates: Iterable[ObjectTemplate],
    label_or_query: str,
) -> Optional[ObjectTemplate]:
    for template in templates:
        if template.matches(label_or_query):
            return template
    return None


def normalize_queries(queries: Optional[Sequence[str]]) -> List[str]:
    if not queries:
        return []
    return [q.strip() for q in queries if q and q.strip()]
