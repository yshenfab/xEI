"""Direct AprilTag pose estimation and robust temporal filtering.

This module deliberately has no ROS imports so the geometry can be tested off
the robot.  Transforms follow the OpenCV convention used by solvePnP:
``X_camera = R_camera_tag * X_tag + t_camera_tag``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class PoseEstimate:
    """Pose of the tag/table frame expressed in the camera optical frame."""

    translation_m: np.ndarray
    rotation_matrix: np.ndarray
    reprojection_rms_px: float
    corners_px: np.ndarray | None = None


@dataclass(frozen=True)
class PoseAggregate:
    """Robust average and its observed frame-to-frame dispersion."""

    translation_m: np.ndarray
    rotation_matrix: np.ndarray
    translation_rms_m: float
    rotation_rms_rad: float
    inlier_count: int
    sample_count: int
    mean_reprojection_rms_px: float


def detect_single_tag_pose(
    image_bgr: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    *,
    tag_id: int,
    tag_size_m: float,
    family: str = "tag36h11",
) -> PoseEstimate | None:
    """Detect one configured AprilTag and return its best positive-depth pose."""

    dictionary_id = _dictionary_id(family)
    dictionary = _get_dictionary(dictionary_id)
    parameters = _detector_parameters()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
    if ids is None:
        return None
    flattened = [int(value) for value in ids.reshape(-1)]
    if tag_id not in flattened:
        return None
    index = flattened.index(tag_id)
    return estimate_tag_pose_from_corners(
        np.asarray(corners[index], dtype=np.float64).reshape(4, 2),
        camera_matrix,
        distortion,
        tag_size_m=tag_size_m,
    )


def estimate_tag_pose_from_corners(
    corners_px: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    *,
    tag_size_m: float,
) -> PoseEstimate:
    """Estimate a square pose using OpenCV's planar IPPE solver."""

    if tag_size_m <= 0.0:
        raise ValueError("tag_size_m must be positive")
    corners = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    camera = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    coefficients = np.asarray(distortion, dtype=np.float64).reshape(-1)
    half = tag_size_m / 2.0
    # Required order for SOLVEPNP_IPPE_SQUARE. The resulting tag +Z axis is
    # normal to the printed face and points out of the tabletop.
    object_points = np.asarray(
        [
            (-half, half, 0.0),
            (half, half, 0.0),
            (half, -half, 0.0),
            (-half, -half, 0.0),
        ],
        dtype=np.float64,
    )
    result = cv2.solvePnPGeneric(
        object_points,
        corners,
        camera,
        coefficients,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not result or not bool(result[0]):
        raise RuntimeError("solvePnPGeneric failed")
    rvecs, tvecs = result[1], result[2]
    candidates: list[PoseEstimate] = []
    for rvec, tvec in zip(rvecs, tvecs):
        translation = np.asarray(tvec, dtype=np.float64).reshape(3)
        if translation[2] <= 0.0:
            continue
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera, coefficients)
        residual = projected.reshape(4, 2) - corners
        reprojection_rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        candidates.append(
            PoseEstimate(
                translation_m=translation,
                rotation_matrix=np.asarray(rotation, dtype=np.float64),
                reprojection_rms_px=reprojection_rms,
                corners_px=corners.copy(),
            )
        )
    if not candidates:
        raise RuntimeError("solvePnP produced no positive-depth solution")
    return min(candidates, key=lambda item: item.reprojection_rms_px)


def robust_average_pose(
    samples: Sequence[PoseEstimate],
    *,
    translation_inlier_m: float = 0.012,
    rotation_inlier_rad: float = math.radians(3.0),
) -> PoseAggregate:
    """Reject isolated pose outliers, then average translation and rotation."""

    if not samples:
        raise ValueError("at least one pose sample is required")
    translations = np.stack([item.translation_m for item in samples], axis=0)
    rotations = np.stack([item.rotation_matrix for item in samples], axis=0)

    translation_seed = np.median(translations, axis=0)
    translation_errors = np.linalg.norm(translations - translation_seed, axis=1)
    translation_mask = translation_errors <= float(translation_inlier_m)
    if not np.any(translation_mask):
        translation_mask[int(np.argmin(translation_errors))] = True

    rotation_seed = average_rotation_matrices(rotations[translation_mask])
    rotation_errors = np.asarray(
        [rotation_distance_rad(rotation_seed, rotation) for rotation in rotations],
        dtype=np.float64,
    )
    mask = translation_mask & (rotation_errors <= float(rotation_inlier_rad))
    if not np.any(mask):
        mask[int(np.argmin(translation_errors + rotation_errors))] = True

    inlier_translations = translations[mask]
    inlier_rotations = rotations[mask]
    translation = np.mean(inlier_translations, axis=0)
    rotation = average_rotation_matrices(inlier_rotations)
    translation_residuals = np.linalg.norm(inlier_translations - translation, axis=1)
    rotation_residuals = np.asarray(
        [rotation_distance_rad(rotation, item) for item in inlier_rotations],
        dtype=np.float64,
    )
    reprojection = np.asarray(
        [sample.reprojection_rms_px for sample, keep in zip(samples, mask) if keep],
        dtype=np.float64,
    )
    return PoseAggregate(
        translation_m=translation,
        rotation_matrix=rotation,
        translation_rms_m=float(np.sqrt(np.mean(translation_residuals**2))),
        rotation_rms_rad=float(np.sqrt(np.mean(rotation_residuals**2))),
        inlier_count=int(np.count_nonzero(mask)),
        sample_count=len(samples),
        mean_reprojection_rms_px=float(np.mean(reprojection)),
    )


def average_rotation_matrices(rotations: Iterable[np.ndarray]) -> np.ndarray:
    """Project the arithmetic matrix mean back onto SO(3)."""

    matrices = np.stack([np.asarray(item, dtype=np.float64).reshape(3, 3) for item in rotations])
    u_matrix, _, vt_matrix = np.linalg.svd(np.sum(matrices, axis=0))
    correction = np.eye(3, dtype=np.float64)
    correction[2, 2] = np.linalg.det(u_matrix @ vt_matrix)
    return u_matrix @ correction @ vt_matrix


def rotation_distance_rad(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.asarray(left, dtype=np.float64).reshape(3, 3).T @ np.asarray(
        right, dtype=np.float64
    ).reshape(3, 3)
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return math.acos(cosine)


def quaternion_xyzw_from_rotation_matrix(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a proper rotation matrix to a normalized ROS-order quaternion."""

    rotation = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            w = (rotation[2, 1] - rotation[1, 2]) / scale
            x = 0.25 * scale
            y = (rotation[0, 1] + rotation[1, 0]) / scale
            z = (rotation[0, 2] + rotation[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            w = (rotation[0, 2] - rotation[2, 0]) / scale
            x = (rotation[0, 1] + rotation[1, 0]) / scale
            y = 0.25 * scale
            z = (rotation[1, 2] + rotation[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            w = (rotation[1, 0] - rotation[0, 1]) / scale
            x = (rotation[0, 2] + rotation[2, 0]) / scale
            y = (rotation[1, 2] + rotation[2, 1]) / scale
            z = 0.25 * scale
    quaternion = np.asarray((x, y, z, w), dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0.0:
        quaternion *= -1.0
    return tuple(float(value) for value in quaternion)


def _dictionary_id(family: str) -> int:
    normalized = family.lower().replace("_", "").replace("-", "")
    if normalized in {"tag36h11", "apriltag36h11"}:
        for name in ("DICT_APRILTAG_36h11", "DICT_APRILTAG_36H11"):
            if hasattr(cv2.aruco, name):
                return int(getattr(cv2.aruco, name))
    raise ValueError(f"unsupported AprilTag family: {family}")


def _get_dictionary(dictionary_id: int):
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(dictionary_id)
    return cv2.aruco.Dictionary_get(dictionary_id)


def _detector_parameters():
    if hasattr(cv2.aruco, "DetectorParameters"):
        return cv2.aruco.DetectorParameters()
    return cv2.aruco.DetectorParameters_create()
