"""AprilTag modeling-mat detection, alignment, and object-area cropping."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ply_utils import PointCloud


@dataclass
class MatTag:
    tag_id: int
    family: str
    marker_x_mm: float
    marker_y_mm: float
    marker_size_mm: float
    center_x_mm: float
    center_y_mm: float


@dataclass
class MatManifest:
    path: str
    page_size: str
    theme: str
    width_mm: float
    height_mm: float
    origin_x_mm: float
    origin_y_mm: float
    object_area_x_mm: float
    object_area_y_mm: float
    object_area_width_mm: float
    object_area_height_mm: float
    tags: List[MatTag]


@dataclass
class TagFrameDetection:
    image_name: str
    detected_tag_ids: List[int]
    used_corner_count: int
    camera_center_reconstruction: List[float]
    camera_center_mat_mm: List[float]
    pnp_reprojection_error_px: float


@dataclass
class SimilarityTransform:
    scale: float
    rotation: List[List[float]]
    translation: List[float]
    residual_mean_mm: float
    residual_median_mm: float
    residual_max_mm: float
    inlier_count: int
    total_pair_count: int


@dataclass
class MatAlignmentReport:
    manifest_path: str
    detected_frame_count: int
    used_frame_count: int
    tag_ids_seen: List[int]
    transform: Optional[SimilarityTransform]
    detections: List[TagFrameDetection]
    aligned_point_cloud: Optional[str]
    cropped_point_cloud: Optional[str]
    cropped_summary: Optional[dict]
    object_area_crop_bounds_mm: Optional[dict]
    alignment_basis: str = "camera_centers"
    pnp_filter: Optional[dict] = None
    effective_plane_exclusion_mm: Optional[float] = None

    def to_dict(self) -> dict:
        data = asdict(self)
        return data


@dataclass
class MatCameraConditioning:
    """Metric pinhole calibration and reliable camera-to-mat poses."""

    intrinsics: np.ndarray
    camera_poses_by_image: Dict[str, np.ndarray]
    tag_observations_by_image: Dict[str, Tuple[np.ndarray, np.ndarray]]
    report: dict


def load_mat_manifest(path: Path) -> MatManifest:
    data = json.loads(path.read_text(encoding="utf-8"))
    object_area = data["object_area"]
    tags = [
        MatTag(
            tag_id=int(tag["id"]),
            family=str(tag.get("family", "tag36h11")),
            marker_x_mm=float(tag["marker_x_mm"]),
            marker_y_mm=float(tag["marker_y_mm"]),
            marker_size_mm=float(tag["marker_size_mm"]),
            center_x_mm=float(tag["center_x_mm"]),
            center_y_mm=float(tag["center_y_mm"]),
        )
        for tag in data["tags"]
    ]
    origin_x = float(object_area["x_mm"]) + float(object_area["width_mm"]) / 2.0
    origin_y = float(object_area["y_mm"]) + float(object_area["height_mm"]) / 2.0
    return MatManifest(
        path=str(path),
        page_size=str(data.get("page_size", "unknown")),
        theme=str(data.get("theme", "unknown")),
        width_mm=float(data["width_mm"]),
        height_mm=float(data["height_mm"]),
        origin_x_mm=origin_x,
        origin_y_mm=origin_y,
        object_area_x_mm=float(object_area["x_mm"]),
        object_area_y_mm=float(object_area["y_mm"]),
        object_area_width_mm=float(object_area["width_mm"]),
        object_area_height_mm=float(object_area["height_mm"]),
        tags=tags,
    )


def _require_aruco_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV with AprilTag/Aruco support is required for mat alignment.") from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "The installed OpenCV build does not include cv2.aruco. "
            "Install opencv-contrib-python-headless."
        )
    return cv2


def _dictionary_for_family(cv2, family: str):
    normalized = family.lower().replace("_", "")
    candidates = []
    if normalized in ("tag36h11", "apriltag36h11"):
        candidates = ["DICT_APRILTAG_36h11", "DICT_APRILTAG_36H11"]
    elif normalized in ("tag36h10", "apriltag36h10"):
        candidates = ["DICT_APRILTAG_36h10", "DICT_APRILTAG_36H10"]
    elif normalized in ("tag25h9", "apriltag25h9"):
        candidates = ["DICT_APRILTAG_25h9", "DICT_APRILTAG_25H9"]
    elif normalized in ("tag16h5", "apriltag16h5"):
        candidates = ["DICT_APRILTAG_16h5", "DICT_APRILTAG_16H5"]
    else:
        raise ValueError("Unsupported AprilTag family in mat manifest: %s" % family)
    for candidate in candidates:
        if hasattr(cv2.aruco, candidate):
            return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, candidate))
    raise RuntimeError("OpenCV does not provide an AprilTag dictionary for %s" % family)


def _detect_markers(gray: np.ndarray, dictionary, cv2):
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            params.cornerRefinementWinSize = 5
            params.cornerRefinementMaxIterations = 50
            params.cornerRefinementMinAccuracy = 0.01
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return detector.detectMarkers(gray)
    params = cv2.aruco.DetectorParameters_create()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def _select_unique_mat_markers(
    corners: Sequence[np.ndarray],
    ids: Optional[np.ndarray],
    tag_by_id: Dict[int, MatTag],
    manifest: MatManifest,
    image_shape: Tuple[int, int],
    cv2,
) -> List[Tuple[np.ndarray, int]]:
    """Choose one geometrically coherent detection per manifest tag id.

    A second printed mat or a reflection can expose the same tag ids twice in
    one frame. Treating all duplicates as corners of one physical mat corrupts
    calibration and PnP. Candidate combinations are ranked by planar homography
    consistency, with a small preference for the mat nearest the image centre.
    """

    if ids is None:
        return []
    grouped: Dict[int, List[np.ndarray]] = {}
    for marker_corners, marker_id_value in zip(corners, ids.reshape(-1)):
        marker_id = int(marker_id_value)
        if marker_id not in tag_by_id:
            continue
        grouped.setdefault(marker_id, []).append(np.asarray(marker_corners))
    if not grouped:
        return []
    if all(len(candidates) == 1 for candidates in grouped.values()):
        return [(candidates[0], marker_id) for marker_id, candidates in sorted(grouped.items())]

    marker_ids = sorted(grouped)
    candidate_groups = []
    for marker_id in marker_ids:
        candidates = sorted(
            grouped[marker_id],
            key=lambda item: abs(
                float(cv2.contourArea(item.reshape(4, 2).astype(np.float32)))
            ),
            reverse=True,
        )
        candidate_groups.append(candidates[:4])

    height, width = image_shape
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float64)
    image_diagonal = max(float(np.hypot(width, height)), 1.0)
    best_score = None
    best_selection = None
    for selection in product(*candidate_groups):
        object_xy = np.concatenate(
            [_tag_corners_mat_mm(tag_by_id[tag_id], manifest)[:, :2] for tag_id in marker_ids],
            axis=0,
        ).astype(np.float64)
        image_xy = np.concatenate(
            [item.reshape(4, 2) for item in selection], axis=0
        ).astype(np.float64)
        homography, _mask = cv2.findHomography(object_xy, image_xy, method=0)
        if homography is None or not np.isfinite(homography).all():
            continue
        projected = cv2.perspectiveTransform(
            object_xy.reshape(1, -1, 2), homography
        ).reshape(-1, 2)
        reprojection_rms = float(
            np.sqrt(np.mean(np.sum((projected - image_xy) ** 2, axis=1)))
        )
        projected_origin = cv2.perspectiveTransform(
            np.zeros((1, 1, 2), dtype=np.float64), homography
        ).reshape(2)
        centre_distance = float(
            np.linalg.norm(projected_origin - image_center) / image_diagonal
        )
        total_marker_area = sum(
            abs(float(cv2.contourArea(item.reshape(4, 2).astype(np.float32))))
            for item in selection
        )
        score = (reprojection_rms + 5.0 * centre_distance, -total_marker_area)
        if best_score is None or score < best_score:
            best_score = score
            best_selection = selection

    if best_selection is None:
        best_selection = tuple(candidates[0] for candidates in candidate_groups)
    return list(zip(best_selection, marker_ids))


def _tag_corners_mat_mm(tag: MatTag, manifest: MatManifest) -> np.ndarray:
    x0 = tag.marker_x_mm - manifest.origin_x_mm
    y0 = tag.marker_y_mm - manifest.origin_y_mm
    size = tag.marker_size_mm
    return np.array(
        [
            [x0, y0, 0.0],
            [x0 + size, y0, 0.0],
            [x0 + size, y0 + size, 0.0],
            [x0, y0 + size, 0.0],
        ],
        dtype=np.float64,
    )


def _solve_similarity(
    source: np.ndarray,
    target: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    if source.shape != target.shape or source.shape[0] < 3:
        raise ValueError("At least 3 paired camera centers are required for similarity alignment")
    if weights is None:
        normalized_weights = np.full(source.shape[0], 1.0 / source.shape[0])
    else:
        normalized_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(normalized_weights) != source.shape[0] or not np.isfinite(normalized_weights).all():
            raise ValueError("Similarity weights must be finite and match the paired points")
        normalized_weights = np.maximum(normalized_weights, 0.0)
        weight_sum = float(np.sum(normalized_weights))
        if weight_sum <= 0:
            raise ValueError("Similarity weights must contain at least one positive value")
        normalized_weights /= weight_sum
    src_mean = np.sum(source * normalized_weights[:, None], axis=0)
    dst_mean = np.sum(target * normalized_weights[:, None], axis=0)
    src_centered = source - src_mean
    dst_centered = target - dst_mean
    covariance = (dst_centered * normalized_weights[:, None]).T.dot(src_centered)
    u_mat, singular_values, vt_mat = np.linalg.svd(covariance)
    det = np.linalg.det(u_mat.dot(vt_mat))
    correction = np.eye(3, dtype=np.float64)
    if det < 0:
        correction[-1, -1] = -1
    rotation = u_mat.dot(correction).dot(vt_mat)
    variance = float(np.sum(normalized_weights * np.sum(src_centered * src_centered, axis=1)))
    if variance <= 0:
        raise ValueError("Cannot estimate similarity transform from degenerate camera centers")
    scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    translation = dst_mean - scale * rotation.dot(src_mean)
    return scale, rotation, translation


def _sample_points3d(points3d: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Bilinearly sample a world-coordinate point map at image pixel locations."""

    height, width = points3d.shape[:2]
    x = np.clip(pixels[:, 0], 0.0, width - 1.0)
    y = np.clip(pixels[:, 1], 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]
    top = points3d[y0, x0] * (1.0 - wx) + points3d[y0, x1] * wx
    bottom = points3d[y1, x0] * (1.0 - wx) + points3d[y1, x1] * wx
    return top * (1.0 - wy) + bottom * wy


def _robust_similarity(
    source: np.ndarray,
    target: np.ndarray,
    min_pairs: int,
    residual_floor_mm: float,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base_weights = (
        np.ones(len(source), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).reshape(-1)
    )
    if len(base_weights) != len(source):
        raise ValueError("Robust similarity weights must match the paired points")
    base_weights = np.maximum(base_weights, 1e-9)
    inliers = np.ones(len(source), dtype=bool)
    robust_weights = base_weights.copy()
    for _ in range(8):
        scale, rotation, translation = _solve_similarity(
            source[inliers], target[inliers], robust_weights[inliers]
        )
        residuals = np.linalg.norm(
            (scale * source.dot(rotation.T) + translation) - target, axis=1
        )
        active = residuals[inliers]
        median = float(np.median(active))
        mad = float(np.median(np.abs(active - median)))
        threshold = max(residual_floor_mm, median + 3.0 * max(1.4826 * mad, 1e-6))
        next_inliers = residuals <= threshold
        if int(np.sum(next_inliers)) < min_pairs:
            break
        huber_delta = max(residual_floor_mm * 0.5, median + 1.4826 * mad)
        next_weights = base_weights * np.minimum(
            1.0, huber_delta / np.maximum(residuals, 1e-9)
        )
        converged = np.array_equal(next_inliers, inliers) and np.allclose(
            next_weights, robust_weights, rtol=1e-3, atol=1e-6
        )
        inliers = next_inliers
        robust_weights = next_weights
        if converged:
            break
    scale, rotation, translation = _solve_similarity(
        source[inliers], target[inliers], robust_weights[inliers]
    )
    residuals = np.linalg.norm(
        (scale * source.dot(rotation.T) + translation) - target, axis=1
    )
    return scale, rotation, translation, residuals, inliers


def _camera_center_from_pnp(object_points: np.ndarray, image_points: np.ndarray, camera_matrix, dist_coeffs, cv2):
    flags = getattr(cv2, "SOLVEPNP_IPPE", getattr(cv2, "SOLVEPNP_ITERATIVE", 0))
    candidates = []
    if hasattr(cv2, "solvePnPGeneric"):
        try:
            result = cv2.solvePnPGeneric(
                object_points, image_points, camera_matrix, dist_coeffs, flags=flags
            )
            if result and bool(result[0]):
                candidates.extend(zip(result[1], result[2]))
        except Exception:
            pass
    if not candidates:
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=flags,
        )
        if ok:
            candidates.append((rvec, tvec))
    if not candidates and flags != getattr(cv2, "SOLVEPNP_ITERATIVE", 0):
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=getattr(cv2, "SOLVEPNP_ITERATIVE", 0),
        )
        if ok:
            candidates.append((rvec, tvec))
    if not candidates:
        raise RuntimeError("solvePnP failed for AprilTag detections")

    scored = []
    for candidate_rvec, candidate_tvec in candidates:
        projected, _ = cv2.projectPoints(
            object_points,
            candidate_rvec,
            candidate_tvec,
            camera_matrix,
            dist_coeffs,
        )
        error = float(
            np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1))
        )
        candidate_rotation, _ = cv2.Rodrigues(candidate_rvec)
        depths = (
            candidate_rotation.dot(object_points.T)
            + np.asarray(candidate_tvec).reshape(3, 1)
        )[2]
        if np.all(depths > 0):
            scored.append((error, candidate_rvec, candidate_tvec))
    if not scored:
        raise RuntimeError("solvePnP placed the modeling mat behind the camera")
    _candidate_error, rvec, tvec = min(scored, key=lambda item: item[0])
    if hasattr(cv2, "solvePnPRefineLM"):
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
            )
        except Exception:
            pass
    rot, _ = cv2.Rodrigues(rvec)
    center = -rot.T.dot(tvec.reshape(3))
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    projected = projected.reshape(-1, 2)
    reprojection = float(np.mean(np.linalg.norm(projected - image_points, axis=1)))
    return center.astype(np.float64), reprojection


def _cam2world_pose_from_pnp(rvec: np.ndarray, tvec: np.ndarray, cv2) -> np.ndarray:
    """Convert OpenCV world-to-camera PnP output to metric cam-to-world pose."""

    world_to_camera_rotation, _ = cv2.Rodrigues(rvec)
    camera_to_world_rotation = world_to_camera_rotation.T
    camera_center_mm = -camera_to_world_rotation.dot(tvec.reshape(3))
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = camera_to_world_rotation
    pose[:3, 3] = camera_center_mm / 1000.0
    return pose


def _rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a normalized wxyz quaternion."""

    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        diagonal_index = int(np.argmax(np.diag(matrix)))
        if diagonal_index == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = np.array(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif diagonal_index == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = np.array(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = np.array(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    return quaternion / np.linalg.norm(quaternion)


def _quaternion_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    w_value, x_value, y_value, z_value = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [
                1.0 - 2.0 * (y_value * y_value + z_value * z_value),
                2.0 * (x_value * y_value - z_value * w_value),
                2.0 * (x_value * z_value + y_value * w_value),
            ],
            [
                2.0 * (x_value * y_value + z_value * w_value),
                1.0 - 2.0 * (x_value * x_value + z_value * z_value),
                2.0 * (y_value * z_value - x_value * w_value),
            ],
            [
                2.0 * (x_value * z_value - y_value * w_value),
                2.0 * (y_value * z_value + x_value * w_value),
                1.0 - 2.0 * (x_value * x_value + y_value * y_value),
            ],
        ],
        dtype=np.float64,
    )


def _interpolate_rotation(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    left_quaternion = _rotation_matrix_to_quaternion(left)
    right_quaternion = _rotation_matrix_to_quaternion(right)
    dot_product = float(np.dot(left_quaternion, right_quaternion))
    if dot_product < 0.0:
        right_quaternion = -right_quaternion
        dot_product = -dot_product
    if dot_product > 0.9995:
        result = left_quaternion + fraction * (right_quaternion - left_quaternion)
        result /= np.linalg.norm(result)
    else:
        angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
        result = (
            np.sin((1.0 - fraction) * angle) * left_quaternion
            + np.sin(fraction * angle) * right_quaternion
        ) / np.sin(angle)
    return _quaternion_to_rotation_matrix(result)


def _complete_orbit_camera_poses(
    image_names: Sequence[str], direct_poses_by_image: Dict[str, np.ndarray]
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Fill pose gaps along a phone orbit using polar centers and rotation slerp."""

    if not direct_poses_by_image:
        return {}, {}
    direct_indices = [
        index for index, name in enumerate(image_names) if name in direct_poses_by_image
    ]
    direct_angles = np.unwrap(
        np.array(
            [
                np.arctan2(
                    direct_poses_by_image[image_names[index]][1, 3],
                    direct_poses_by_image[image_names[index]][0, 3],
                )
                for index in direct_indices
            ]
        )
    )
    completed = dict(direct_poses_by_image)
    sources = {name: "apriltag_pnp" for name in direct_poses_by_image}
    for index, name in enumerate(image_names):
        if name in completed:
            continue
        left_positions = [position for position, value in enumerate(direct_indices) if value < index]
        right_positions = [position for position, value in enumerate(direct_indices) if value > index]
        if not left_positions:
            completed[name] = direct_poses_by_image[image_names[direct_indices[0]]].copy()
            sources[name] = "nearest_apriltag_pose"
            continue
        if not right_positions:
            completed[name] = direct_poses_by_image[image_names[direct_indices[-1]]].copy()
            sources[name] = "nearest_apriltag_pose"
            continue
        left_position = left_positions[-1]
        right_position = right_positions[0]
        left_index = direct_indices[left_position]
        right_index = direct_indices[right_position]
        fraction = float(index - left_index) / float(right_index - left_index)
        left_pose = direct_poses_by_image[image_names[left_index]]
        right_pose = direct_poses_by_image[image_names[right_index]]
        left_center = left_pose[:3, 3]
        right_center = right_pose[:3, 3]
        left_radius = float(np.linalg.norm(left_center[:2]))
        right_radius = float(np.linalg.norm(right_center[:2]))
        radius = (1.0 - fraction) * left_radius + fraction * right_radius
        angle = (1.0 - fraction) * direct_angles[left_position] + fraction * direct_angles[right_position]
        center = np.array(
            [
                radius * np.cos(angle),
                radius * np.sin(angle),
                (1.0 - fraction) * left_center[2] + fraction * right_center[2],
            ],
            dtype=np.float64,
        )
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = _interpolate_rotation(
            left_pose[:3, :3], right_pose[:3, :3], fraction
        )
        pose[:3, 3] = center
        completed[name] = pose
        sources[name] = "orbit_interpolation"
    return completed, sources


def estimate_mat_camera_conditioning(
    image_paths: Sequence[Path],
    manifest_path: Path,
    min_calibration_frames: int = 4,
    min_pose_tags: int = 2,
    max_pose_reprojection_error_px: float = 5.0,
) -> MatCameraConditioning:
    """Estimate shared phone intrinsics and reliable metric poses from mat tags.

    Phone video is normally already distortion-corrected, so this intentionally
    estimates a pinhole camera with zero distortion. Only frames containing at
    least two tags are used as pose conditions; a single planar tag has a more
    ambiguous pose and is excluded from direct pose estimation.
    """

    cv2 = _require_aruco_cv2()
    manifest = load_mat_manifest(manifest_path)
    if not manifest.tags:
        raise ValueError("Mat manifest contains no tags: %s" % manifest_path)
    dictionary = _dictionary_for_family(cv2, manifest.tags[0].family)
    tag_by_id = {tag.tag_id: tag for tag in manifest.tags}
    observations = []
    image_size = None

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        height, width = image.shape[:2]
        if image_size is None:
            image_size = (width, height)
        elif image_size != (width, height):
            raise ValueError("Mat camera calibration requires equal-sized frames")
        corners, ids, _rejected = _detect_markers(image, dictionary, cv2)
        object_points = []
        image_points = []
        used_ids = []
        selected_markers = _select_unique_mat_markers(
            corners, ids, tag_by_id, manifest, image.shape[:2], cv2
        )
        for marker_corners, marker_id in selected_markers:
            object_points.append(_tag_corners_mat_mm(tag_by_id[marker_id], manifest))
            image_points.append(marker_corners.reshape(4, 2).astype(np.float64))
            used_ids.append(marker_id)
        if object_points:
            observations.append(
                {
                    "image_name": image_path.name,
                    "object_points": np.concatenate(object_points, axis=0).astype(np.float32),
                    "image_points": np.concatenate(image_points, axis=0).astype(np.float32),
                    "tag_ids": sorted(set(used_ids)),
                }
            )

    if image_size is None:
        raise RuntimeError("No readable frames were available for mat camera calibration")
    calibration_observations = [
        item for item in observations if len(item["tag_ids"]) >= min_pose_tags
    ]
    if len(calibration_observations) < min_calibration_frames:
        raise RuntimeError(
            "Only %d frames contain at least %d mat tags; need %d for camera calibration"
            % (len(calibration_observations), min_pose_tags, min_calibration_frames)
        )

    object_point_sets = [item["object_points"] for item in calibration_observations]
    image_point_sets = [item["image_points"] for item in calibration_observations]
    camera_matrix = cv2.initCameraMatrix2D(
        object_point_sets, image_point_sets, image_size, aspectRatio=1.0
    ).astype(np.float64)
    camera_matrix[0, 2] = (image_size[0] - 1.0) / 2.0
    camera_matrix[1, 2] = (image_size[1] - 1.0) / 2.0
    camera_matrix[1, 1] = camera_matrix[0, 0]
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K1
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
    )
    for index in (4, 5, 6):
        flags |= int(getattr(cv2, "CALIB_FIX_K%d" % index, 0))
    rms_error, camera_matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
        object_point_sets,
        image_point_sets,
        image_size,
        camera_matrix,
        np.zeros(8, dtype=np.float64),
        flags=flags,
    )

    direct_poses_by_image: Dict[str, np.ndarray] = {}
    frame_reports = []
    for item in observations:
        pose_used = False
        reprojection = None
        pose = None
        if len(item["tag_ids"]) >= min_pose_tags:
            ok, rvec, tvec = cv2.solvePnP(
                item["object_points"],
                item["image_points"],
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok:
                projected, _ = cv2.projectPoints(
                    item["object_points"], rvec, tvec, camera_matrix, distortion
                )
                reprojection = float(
                    np.mean(
                        np.linalg.norm(
                            projected.reshape(-1, 2) - item["image_points"], axis=1
                        )
                    )
                )
                if reprojection <= max_pose_reprojection_error_px:
                    pose = _cam2world_pose_from_pnp(rvec, tvec, cv2)
                    direct_poses_by_image[item["image_name"]] = pose
                    pose_used = True
        frame_reports.append(
            {
                "image_name": item["image_name"],
                "detected_tag_ids": item["tag_ids"],
                "used_corner_count": int(len(item["object_points"])),
                "pnp_reprojection_error_px": reprojection,
                "pose_used": pose_used,
                "pose_source": "apriltag_pnp" if pose_used else None,
                "camera_center_mat_m": (
                    np.round(pose[:3, 3], 6).tolist() if pose is not None else None
                ),
            }
        )

    if len(direct_poses_by_image) < min_calibration_frames:
        raise RuntimeError(
            "Only %d reliable mat poses remain after reprojection filtering; need %d"
            % (len(direct_poses_by_image), min_calibration_frames)
        )
    image_names = [path.name for path in image_paths]
    poses_by_image, pose_sources = _complete_orbit_camera_poses(
        image_names, direct_poses_by_image
    )
    report_by_name = {item["image_name"]: item for item in frame_reports}
    for image_name in image_names:
        pose = poses_by_image[image_name]
        if image_name not in report_by_name:
            frame_report = {
                "image_name": image_name,
                "detected_tag_ids": [],
                "used_corner_count": 0,
                "pnp_reprojection_error_px": None,
                "pose_used": True,
            }
            frame_reports.append(frame_report)
            report_by_name[image_name] = frame_report
        frame_report = report_by_name[image_name]
        frame_report["pose_used"] = True
        frame_report["pose_source"] = pose_sources[image_name]
        frame_report["camera_center_mat_m"] = np.round(pose[:3, 3], 6).tolist()
    frame_reports.sort(key=lambda item: image_names.index(item["image_name"]))
    report = {
        "status": "enabled",
        "basis": "opencv_multiframe_apriltag_calibration",
        "manifest_path": str(manifest_path),
        "image_size_px": [int(image_size[0]), int(image_size[1])],
        "intrinsics": np.round(camera_matrix, 8).tolist(),
        "distortion_assumption": "zero_phone_video_distortion",
        "calibration_rms_error_px": float(rms_error),
        "detected_frame_count": int(len(observations)),
        "calibration_frame_count": int(len(calibration_observations)),
        "direct_pose_frame_count": int(len(direct_poses_by_image)),
        "interpolated_pose_frame_count": int(len(poses_by_image) - len(direct_poses_by_image)),
        "conditioned_pose_frame_count": int(len(poses_by_image)),
        "max_pose_reprojection_error_px": float(max_pose_reprojection_error_px),
        "frames": frame_reports,
    }
    tag_observations_by_image = {
        item["image_name"]: (
            item["object_points"].astype(np.float64) / 1000.0,
            item["image_points"].astype(np.float64),
        )
        for item in observations
    }
    return MatCameraConditioning(
        intrinsics=camera_matrix,
        camera_poses_by_image=poses_by_image,
        tag_observations_by_image=tag_observations_by_image,
        report=report,
    )


def _transform_cloud(cloud: PointCloud, scale: float, rotation: np.ndarray, translation: np.ndarray) -> PointCloud:
    points = (scale * cloud.points.astype(np.float64).dot(rotation.T) + translation).astype(np.float32)
    return PointCloud(points=points, colors=cloud.colors)


def _object_area_bounds(manifest: MatManifest, margin_mm: float) -> Dict[str, float]:
    x0 = manifest.object_area_x_mm - manifest.origin_x_mm - margin_mm
    x1 = manifest.object_area_x_mm - manifest.origin_x_mm + manifest.object_area_width_mm + margin_mm
    y0 = manifest.object_area_y_mm - manifest.origin_y_mm - margin_mm
    y1 = manifest.object_area_y_mm - manifest.origin_y_mm + manifest.object_area_height_mm + margin_mm
    return {"x_min_mm": x0, "x_max_mm": x1, "y_min_mm": y0, "y_max_mm": y1}


def object_area_bounds(manifest: MatManifest, margin_mm: float) -> Dict[str, float]:
    return _object_area_bounds(manifest, margin_mm=margin_mm)


def crop_to_object_area(
    cloud: PointCloud,
    manifest: MatManifest,
    margin_mm: float = 10.0,
    plane_exclusion_mm: float = 0.0,
    z_abs_max_mm: Optional[float] = None,
) -> Tuple[PointCloud, Dict[str, float]]:
    bounds = _object_area_bounds(manifest, margin_mm=margin_mm)
    mask = (
        (cloud.points[:, 0] >= bounds["x_min_mm"])
        & (cloud.points[:, 0] <= bounds["x_max_mm"])
        & (cloud.points[:, 1] >= bounds["y_min_mm"])
        & (cloud.points[:, 1] <= bounds["y_max_mm"])
    )
    if plane_exclusion_mm > 0:
        mask &= np.abs(cloud.points[:, 2]) > float(plane_exclusion_mm)
    if z_abs_max_mm is not None and z_abs_max_mm > 0:
        mask &= np.abs(cloud.points[:, 2]) <= float(z_abs_max_mm)
    colors = cloud.colors[mask] if cloud.colors is not None else None
    return PointCloud(points=cloud.points[mask], colors=colors), bounds


def align_cloud_to_mat_from_predictions(
    cloud: PointCloud,
    image_dir: Path,
    camera_predictions_path: Path,
    manifest_path: Path,
    output_dir: Path,
    auto_crop: bool = False,
    crop_margin_mm: float = 10.0,
    plane_exclusion_mm: float = 0.0,
    z_abs_max_mm: Optional[float] = None,
    min_tagged_frames: int = 3,
    min_tags_per_frame: int = 2,
    max_pnp_reprojection_error_px: float = 4.0,
) -> Tuple[PointCloud, MatAlignmentReport]:
    """Align a reconstruction using predicted cameras and tag PnP poses."""

    cv2 = _require_aruco_cv2()
    manifest = load_mat_manifest(manifest_path)
    if not manifest.tags:
        raise ValueError("Mat manifest contains no tags: %s" % manifest_path)
    dictionary = _dictionary_for_family(cv2, manifest.tags[0].family)
    tag_by_id = {tag.tag_id: tag for tag in manifest.tags}
    with np.load(camera_predictions_path, allow_pickle=False) as predictions:
        image_names = [str(name) for name in predictions["image_names"].tolist()]
        intrinsics = np.asarray(predictions["intrinsics"], dtype=np.float64)
        camera_poses = np.asarray(predictions["camera_poses"], dtype=np.float64)
        points3d_maps = (
            np.asarray(predictions["points3d"], dtype=np.float64)
            if "points3d" in predictions.files
            else None
        )
    if len(image_names) != len(intrinsics) or len(image_names) != len(camera_poses):
        raise ValueError("Camera prediction arrays have inconsistent lengths")

    detections: List[TagFrameDetection] = []
    tag_ids_seen = set()
    reconstruction_centers = []
    mat_centers = []
    reconstruction_tag_corners = []
    mat_tag_corners = []
    pair_weights = []
    rejected_too_few_tags = 0
    rejected_pnp = 0
    rejected_reprojection = 0
    for index, image_name in enumerate(image_names):
        image_path = image_dir / image_name
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        corners, ids, _rejected = _detect_markers(image, dictionary, cv2)
        if ids is None or len(ids) == 0:
            continue
        object_points = []
        image_points = []
        used_ids = []
        selected_markers = _select_unique_mat_markers(
            corners, ids, tag_by_id, manifest, image.shape[:2], cv2
        )
        for marker_corners, marker_id in selected_markers:
            used_ids.append(marker_id)
            tag_ids_seen.add(marker_id)
            tag_corners = _tag_corners_mat_mm(tag_by_id[marker_id], manifest)
            marker_pixels = marker_corners.reshape(4, 2).astype(np.float64)
            object_points.append(tag_corners)
            image_points.append(marker_pixels)
            if points3d_maps is not None:
                sampled = _sample_points3d(points3d_maps[index], marker_pixels)
                valid = np.isfinite(sampled).all(axis=1)
                reconstruction_tag_corners.extend(sampled[valid])
                mat_tag_corners.extend(tag_corners[valid])
        if not object_points or len(set(used_ids)) < min_tags_per_frame:
            rejected_too_few_tags += 1
            continue
        object_array = np.concatenate(object_points, axis=0)
        image_array = np.concatenate(image_points, axis=0)
        try:
            mat_center, reprojection = _camera_center_from_pnp(
                object_array,
                image_array,
                intrinsics[index],
                np.zeros(5, dtype=np.float64),
                cv2,
            )
        except Exception:
            rejected_pnp += 1
            continue
        if reprojection > max_pnp_reprojection_error_px:
            rejected_reprojection += 1
            continue
        reconstruction_center = camera_poses[index, :3, 3].astype(np.float64)
        reconstruction_centers.append(reconstruction_center)
        mat_centers.append(mat_center)
        pair_weights.append(
            float(object_array.shape[0]) / (1.0 + float(reprojection) ** 2)
        )
        detections.append(
            TagFrameDetection(
                image_name=image_name,
                detected_tag_ids=sorted(set(used_ids)),
                used_corner_count=int(object_array.shape[0]),
                camera_center_reconstruction=np.round(
                    reconstruction_center, 6
                ).tolist(),
                camera_center_mat_mm=np.round(mat_center, 6).tolist(),
                pnp_reprojection_error_px=float(round(reprojection, 6)),
            )
        )

    if len(reconstruction_centers) < min_tagged_frames:
        raise RuntimeError(
            "Only %d frames with usable AprilTag detections were found; need at least %d. "
            "Keep the printed mat tags visible while recording."
            % (len(reconstruction_centers), min_tagged_frames)
        )

    if len(reconstruction_tag_corners) >= 12:
        source = np.vstack(reconstruction_tag_corners)
        target = np.vstack(mat_tag_corners)
        alignment_basis = "predicted_tag_corner_points3d"
        min_pairs = 12
        residual_floor_mm = 3.0
    else:
        source = np.vstack(reconstruction_centers)
        target = np.vstack(mat_centers)
        alignment_basis = "predicted_camera_centers"
        min_pairs = min_tagged_frames
        residual_floor_mm = 5.0
    similarity_weights = (
        None
        if alignment_basis == "predicted_tag_corner_points3d"
        else np.asarray(pair_weights, dtype=np.float64)
    )
    scale, rotation, translation, residuals, inlier_mask = _robust_similarity(
        source,
        target,
        min_pairs=min_pairs,
        residual_floor_mm=residual_floor_mm,
        weights=similarity_weights,
    )
    inlier_count = int(np.sum(inlier_mask))
    accepted_residuals = residuals[inlier_mask]
    transform = SimilarityTransform(
        scale=float(scale),
        rotation=np.round(rotation, 10).tolist(),
        translation=np.round(translation, 6).tolist(),
        residual_mean_mm=float(np.mean(accepted_residuals)),
        residual_median_mm=float(np.median(accepted_residuals)),
        residual_max_mm=float(np.max(accepted_residuals)),
        inlier_count=inlier_count,
        total_pair_count=int(len(residuals)),
    )

    aligned = _transform_cloud(cloud, scale=scale, rotation=rotation, translation=translation)
    aligned_path = output_dir / "scene_mat_aligned.ply"
    cropped_path = None
    cropped_summary = None
    crop_bounds = None
    from .ply_utils import summarize_cloud, write_ply

    write_ply(
        aligned_path,
        aligned,
        comments=[
            "Object cloud aligned to printed modeling mat coordinates in millimetres",
            "Mat manifest: %s" % manifest_path,
        ],
    )
    effective_plane_exclusion_mm = float(plane_exclusion_mm)
    if plane_exclusion_mm > 0:
        effective_plane_exclusion_mm = min(
            float(plane_exclusion_mm),
            max(3.0, float(np.median(accepted_residuals)) + 1.0),
        )
    final_cloud = aligned
    if auto_crop:
        final_cloud, crop_bounds = crop_to_object_area(
            aligned,
            manifest,
            margin_mm=crop_margin_mm,
            plane_exclusion_mm=effective_plane_exclusion_mm,
            z_abs_max_mm=z_abs_max_mm,
        )
        cropped_summary = summarize_cloud(final_cloud)
        cropped_path = output_dir / "object_mat_cropped.ply"
        write_ply(
            cropped_path,
            final_cloud,
            comments=[
                "Object-area safety crop from mat-aligned object cloud",
                "Mat manifest: %s" % manifest_path,
            ],
        )
    report = MatAlignmentReport(
        manifest_path=str(manifest_path),
        detected_frame_count=len(detections),
        used_frame_count=len(reconstruction_centers),
        tag_ids_seen=sorted(tag_ids_seen),
        transform=transform,
        detections=detections,
        aligned_point_cloud=str(aligned_path),
        cropped_point_cloud=str(cropped_path) if cropped_path else None,
        cropped_summary=cropped_summary,
        object_area_crop_bounds_mm=crop_bounds,
        alignment_basis=alignment_basis,
        pnp_filter={
            "min_tags_per_frame": int(min_tags_per_frame),
            "max_reprojection_error_px": float(max_pnp_reprojection_error_px),
            "accepted_frames": int(len(detections)),
            "rejected_too_few_tags": int(rejected_too_few_tags),
            "rejected_pnp": int(rejected_pnp),
            "rejected_reprojection": int(rejected_reprojection),
            "weighted_similarity": True,
        },
        effective_plane_exclusion_mm=effective_plane_exclusion_mm,
    )
    return final_cloud, report
