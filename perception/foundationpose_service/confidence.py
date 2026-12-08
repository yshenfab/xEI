from __future__ import annotations

import math
from typing import Any

import numpy as np


def clamp01(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if not math.isfinite(number):
        number = default
    return float(min(1.0, max(0.0, number)))


def rotation_delta_degrees(first_pose, second_pose) -> float:
    first = np.asarray(first_pose, dtype=np.float64)
    second = np.asarray(second_pose, dtype=np.float64)
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def temporal_quality(
    previous_pose,
    current_pose,
    diameter_m: float,
    config: dict[str, Any],
) -> dict[str, float | bool | None]:
    if previous_pose is None:
        return {
            "available": False,
            "score": None,
            "translation_score": None,
            "orientation_score": None,
            "translation_delta_m": None,
            "rotation_delta_deg": None,
        }

    previous = np.asarray(previous_pose, dtype=np.float64)
    current = np.asarray(current_pose, dtype=np.float64)
    translation_delta = float(np.linalg.norm(current[:3, 3] - previous[:3, 3]))
    rotation_delta = rotation_delta_degrees(previous, current)
    translation_tolerance = max(
        float(config.get("temporal_translation_floor_m", 0.003)),
        float(config.get("temporal_translation_fraction_of_diameter", 0.05))
        * max(float(diameter_m), 0.0),
    )
    rotation_tolerance = max(float(config.get("temporal_rotation_tolerance_deg", 15.0)), 1e-6)
    translation_score = math.exp(-0.5 * (translation_delta / translation_tolerance) ** 2)
    orientation_score = math.exp(-0.5 * (rotation_delta / rotation_tolerance) ** 2)
    return {
        "available": True,
        "score": clamp01(math.sqrt(translation_score * orientation_score)),
        "translation_score": clamp01(translation_score),
        "orientation_score": clamp01(orientation_score),
        "translation_delta_m": translation_delta,
        "rotation_delta_deg": rotation_delta,
    }


def render_mesh_depth(vertices, faces, pose, camera_matrix, image_shape) -> np.ndarray:
    """Small CPU z-buffer used only for post-estimation quality checks.

    Each triangle uses its mean camera-space depth. This approximation is
    sufficient for silhouette IoU and robust median-depth residuals without
    adding another CUDA renderer to the service protocol.
    """

    import cv2

    height, width = int(image_shape[0]), int(image_shape[1])
    output = np.full((height, width), np.inf, dtype=np.float32)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    pose = np.asarray(pose, dtype=np.float64)
    K = np.asarray(camera_matrix, dtype=np.float64)
    if not vertices.size or not faces.size:
        return output

    camera_vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
    z = camera_vertices[:, 2]
    projected = np.zeros((len(vertices), 2), dtype=np.float64)
    valid_vertices = z > 1e-6
    projected[valid_vertices, 0] = (
        K[0, 0] * camera_vertices[valid_vertices, 0] / z[valid_vertices] + K[0, 2]
    )
    projected[valid_vertices, 1] = (
        K[1, 1] * camera_vertices[valid_vertices, 1] / z[valid_vertices] + K[1, 2]
    )

    for face in faces:
        if face.shape != (3,) or not valid_vertices[face].all():
            continue
        triangle = projected[face]
        if not np.isfinite(triangle).all():
            continue
        x1 = max(0, int(math.floor(float(triangle[:, 0].min()))))
        y1 = max(0, int(math.floor(float(triangle[:, 1].min()))))
        x2 = min(width - 1, int(math.ceil(float(triangle[:, 0].max()))))
        y2 = min(height - 1, int(math.ceil(float(triangle[:, 1].max()))))
        if x2 < x1 or y2 < y1:
            continue
        local = np.rint(triangle - [x1, y1]).astype(np.int32)
        triangle_mask = np.zeros((y2 - y1 + 1, x2 - x1 + 1), dtype=np.uint8)
        cv2.fillConvexPoly(triangle_mask, local, 1)
        region = output[y1 : y2 + 1, x1 : x2 + 1]
        face_depth = float(np.mean(z[face]))
        update = (triangle_mask != 0) & (face_depth < region)
        region[update] = face_depth
    return output


def geometric_quality(
    vertices,
    faces,
    pose,
    camera_matrix,
    observed_mask,
    observed_depth_m,
    diameter_m: float,
    config: dict[str, Any],
) -> dict[str, float | int | None]:
    rendered_depth = render_mesh_depth(vertices, faces, pose, camera_matrix, observed_depth_m.shape)
    rendered_mask = np.isfinite(rendered_depth)
    observed_mask = np.asarray(observed_mask, dtype=bool)
    intersection = rendered_mask & observed_mask
    union = rendered_mask | observed_mask
    silhouette_iou = float(intersection.sum() / union.sum()) if union.any() else 0.0

    observed_depth = np.asarray(observed_depth_m, dtype=np.float32)
    comparable = intersection & np.isfinite(observed_depth) & (observed_depth > 0.0)
    comparable_count = int(comparable.sum())
    rendered_count = int(rendered_mask.sum())
    visible_depth_fraction = comparable_count / max(int(intersection.sum()), 1)
    if comparable_count:
        residuals = np.abs(observed_depth[comparable] - rendered_depth[comparable])
        median_error = float(np.median(residuals))
        tolerance = max(
            float(config.get("depth_error_floor_m", 0.005)),
            float(config.get("depth_error_fraction_of_diameter", 0.05))
            * max(float(diameter_m), 0.0),
        )
        depth_score = math.exp(-0.5 * (median_error / tolerance) ** 2)
        depth_inlier_fraction = float(np.mean(residuals <= tolerance))
        depth_score = clamp01(0.7 * depth_score + 0.3 * depth_inlier_fraction)
    else:
        median_error = None
        depth_score = None
        depth_inlier_fraction = None
    return {
        "silhouette_iou": clamp01(silhouette_iou),
        "depth_score": depth_score,
        "depth_median_abs_error_m": median_error,
        "depth_inlier_fraction": depth_inlier_fraction,
        "visible_depth_fraction": clamp01(visible_depth_fraction),
        "rendered_pixels": rendered_count,
        "intersection_pixels": int(intersection.sum()),
    }


def combine_confidence(
    detection_confidence: float,
    geometry: dict[str, Any],
    temporal: dict[str, Any],
    config: dict[str, Any],
    *,
    geometry_valid: bool | None = None,
    depth_reliability: float = 1.0,
    orientation_reliability: float = 1.0,
) -> dict[str, Any]:
    detection = clamp01(detection_confidence)
    silhouette = clamp01(geometry.get("silhouette_iou"))
    depth = geometry.get("depth_score")
    temporal_score = temporal.get("score")
    depth_reliability = clamp01(depth_reliability, 1.0)
    orientation_reliability = clamp01(orientation_reliability, 1.0)

    components: list[tuple[float, float]] = [
        (float(config.get("silhouette_weight", 0.5)), silhouette),
    ]
    if depth is not None and depth_reliability > 0.0:
        components.append(
            (float(config.get("depth_weight", 0.3)) * depth_reliability, clamp01(depth))
        )
    if temporal_score is not None:
        components.append((float(config.get("temporal_weight", 0.2)), clamp01(temporal_score)))
    weight_sum = sum(max(weight, 0.0) for weight, _ in components)
    pose_fit = (
        sum(max(weight, 0.0) * value for weight, value in components) / weight_sum
        if weight_sum > 0.0
        else 0.0
    )
    confidence = detection * pose_fit
    if geometry_valid is False:
        confidence = 0.0

    translation_temporal = temporal.get("translation_score")
    orientation_temporal = temporal.get("orientation_score")
    translation_confidence = pose_fit * (
        clamp01(translation_temporal) if translation_temporal is not None else 1.0
    )
    orientation_confidence = pose_fit * (
        clamp01(orientation_temporal) if orientation_temporal is not None else 1.0
    ) * orientation_reliability
    threshold = clamp01(config.get("accept_threshold", 0.7), 0.7)
    confidence = clamp01(confidence)
    return {
        "confidence": confidence,
        "confidence_kind": "heuristic_not_calibrated",
        "detection_confidence": detection,
        "pose_fit_confidence": clamp01(pose_fit),
        "translation_confidence": clamp01(translation_confidence),
        "orientation_confidence": clamp01(orientation_confidence),
        "quality_threshold": threshold,
        "quality_accepted": bool(confidence >= threshold),
        "geometry_valid": geometry_valid,
        "depth_reliability": depth_reliability,
        "orientation_reliability": orientation_reliability,
    }
