"""RGB-D point cloud helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .schemas import BoundingBox2D, CameraInfo, Vector3


@dataclass(frozen=True)
class PointCloudSummary:
    """Compact point-cloud statistics for a detected object."""

    centroid: Vector3
    size: Vector3
    point_count: int


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Point cloud operations require numpy") from exc
    return np


def depth_to_points(depth, camera_info: CameraInfo, mask: Optional[object] = None):
    """Backproject a depth image to XYZ camera-frame points.

    Depth values are multiplied by ``camera_info.depth_scale`` so callers can
    pass meters directly or millimeters with scale=0.001.
    """

    np = _require_numpy()
    depth_arr = np.asarray(depth).astype(float)
    if depth_arr.ndim != 2:
        raise ValueError("Depth image must have shape HxW")

    valid = np.isfinite(depth_arr) & (depth_arr > 0)
    if mask is not None:
        valid &= np.asarray(mask).astype(bool)

    vs, us = np.where(valid)
    if len(us) == 0:
        return np.empty((0, 3), dtype=float)

    z = depth_arr[vs, us] * camera_info.depth_scale
    x = (us - camera_info.cx) * z / camera_info.fx
    y = (vs - camera_info.cy) * z / camera_info.fy
    return np.stack([x, y, z], axis=1)


def bbox_mask(
    image_width: int,
    image_height: int,
    bbox: BoundingBox2D,
):
    """Create a boolean mask for a bounding box."""

    np = _require_numpy()
    box = bbox.clamp(image_width, image_height)
    mask = np.zeros((image_height, image_width), dtype=bool)
    mask[box.y_min : box.y_max, box.x_min : box.x_max] = True
    return mask


def extract_object_points(depth, camera_info: CameraInfo, bbox: BoundingBox2D, mask=None):
    """Extract object candidate points from depth using a mask or bbox."""

    if mask is None:
        mask = bbox_mask(camera_info.width, camera_info.height, bbox)
    return depth_to_points(depth, camera_info, mask=mask)


def summarize_points(points) -> Optional[PointCloudSummary]:
    """Return centroid and axis-aligned extent of a point cloud."""

    np = _require_numpy()
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return None
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("Point cloud must have shape Nx3")

    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    centroid = pts.mean(axis=0)
    size = maxs - mins
    return PointCloudSummary(
        centroid=Vector3(float(centroid[0]), float(centroid[1]), float(centroid[2])),
        size=Vector3(float(size[0]), float(size[1]), float(size[2])),
        point_count=int(pts.shape[0]),
    )
