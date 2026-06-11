"""6D pose estimation interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from .pointcloud import extract_object_points, summarize_points
from .schemas import (
    BoundingBox3D,
    Detection,
    ObjectTemplate,
    Pose,
    Quaternion,
    RGBDFrame,
    Vector3,
)


@dataclass(frozen=True)
class PoseEstimate:
    pose: Pose
    confidence: float
    bbox_3d: Optional[BoundingBox3D] = None
    point_count: int = 0


class PoseEstimator(ABC):
    """Abstract 6D pose estimator."""

    @abstractmethod
    def estimate(
        self,
        frame: RGBDFrame,
        detection: Detection,
        template: Optional[ObjectTemplate] = None,
    ) -> PoseEstimate:
        raise NotImplementedError


class CentroidPoseEstimator(PoseEstimator):
    """Dependency-light RGB-D pose estimator.

    It estimates object translation from the centroid of the depth points inside
    the detection mask/bbox. Orientation is identity, so this is a coarse MVP
    suitable for early runtime integration, not precise manipulation.
    """

    def estimate(
        self,
        frame: RGBDFrame,
        detection: Detection,
        template: Optional[ObjectTemplate] = None,
    ) -> PoseEstimate:
        points = extract_object_points(
            depth=frame.depth,
            camera_info=frame.camera_info,
            bbox=detection.bbox_2d,
            mask=detection.mask,
        )
        summary = summarize_points(points)

        if summary is None:
            fallback = self._fallback_pose_from_bbox(frame, detection)
            return PoseEstimate(
                pose=fallback,
                confidence=min(0.2, detection.confidence),
                point_count=0,
            )

        bbox_size = template.default_size if template and template.default_size else summary.size
        return PoseEstimate(
            pose=Pose(
                frame_id=frame.camera_info.frame_id,
                position=summary.centroid,
                orientation=Quaternion.identity(),
            ),
            confidence=min(0.85, detection.confidence),
            bbox_3d=BoundingBox3D(size=bbox_size),
            point_count=summary.point_count,
        )

    def _fallback_pose_from_bbox(self, frame: RGBDFrame, detection: Detection) -> Pose:
        cx, cy = detection.bbox_2d.center
        z = 1.0
        x = (cx - frame.camera_info.cx) * z / frame.camera_info.fx
        y = (cy - frame.camera_info.cy) * z / frame.camera_info.fy
        return Pose(
            frame_id=frame.camera_info.frame_id,
            position=Vector3(float(x), float(y), float(z)),
            orientation=Quaternion.identity(),
        )


class FoundationPoseEstimator(PoseEstimator):
    """Adapter shell for FoundationPose or similar 6D pose models.

    The real model integration can be provided as a callable so this module
    stays independent from GPU/model-specific dependencies.
    """

    def __init__(self, estimate_fn):
        self._estimate_fn = estimate_fn

    def estimate(
        self,
        frame: RGBDFrame,
        detection: Detection,
        template: Optional[ObjectTemplate] = None,
    ) -> PoseEstimate:
        result = self._estimate_fn(frame, detection, template)
        if isinstance(result, PoseEstimate):
            return result
        if not isinstance(result, dict):
            raise TypeError("FoundationPose adapter must return PoseEstimate or dict")
        return PoseEstimate(**result)


class ExternalPoseEstimator(PoseEstimator):
    """Generic adapter for any external pose backend."""

    def __init__(self, estimate_fn):
        self._estimate_fn = estimate_fn

    def estimate(
        self,
        frame: RGBDFrame,
        detection: Detection,
        template: Optional[ObjectTemplate] = None,
    ) -> PoseEstimate:
        return self._estimate_fn(frame, detection, template)
