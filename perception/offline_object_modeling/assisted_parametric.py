"""Human-reviewed, calibrated silhouette measurements for transparent vessels.

This module implements a recoverable three-stage workflow:

1. prepare a session from one to three calibrated photographs;
2. let a human draw and approve the pixel contours;
3. convert approved contours to millimetres and generate a parametric model.

Annotations intentionally remain in source-image pixels.  Re-running the metric
solver after a calibration change therefore does not require another review.
"""

from __future__ import annotations

import json
import hashlib
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .mat_alignment import load_mat_manifest
from .parametric_pipeline import generate_parametric_model
from .parametric_templates import TEMPLATES


ASSISTED_SESSION_SCHEMA_VERSION = 1
ASSISTED_SPEC_SCHEMA_VERSION = 1
VIEW_ROLES = {"axisymmetric_profile", "top", "front", "side"}
ANNOTATION_ROLES = {
    "object_outer",
    "body_outer",
    "handle_outer",
    "handle_inner",
    "tube_outer",
    "tip_outer",
    "collar_outer",
    "bulb_outer",
    "hole",
}

_AXISYMMETRIC_PRIMARY_FIELDS: Dict[str, tuple[str, str]] = {
    "beaker": ("height", "outer_diameter"),
    "test_tube": ("height", "outer_diameter"),
    "centrifuge_tube": ("height", "outer_diameter"),
    "erlenmeyer_flask": ("height", "body_diameter"),
    "graduated_cylinder": ("height", "base_diameter"),
    "reagent_bottle": ("body_height", "body_diameter"),
    "vial": ("height", "outer_diameter"),
    "petri_dish": ("diameter", "dish_height"),
    "glass_rod": ("length", "diameter"),
    "screw_cap": ("outer_diameter", "height"),
    "stopper": ("height", "top_diameter"),
}

_TOP_DIAMETER_FIELDS: Dict[str, str] = {
    "beaker": "outer_diameter",
    "test_tube": "outer_diameter",
    "centrifuge_tube": "outer_diameter",
    "erlenmeyer_flask": "body_diameter",
    "round_bottom_flask": "body_diameter",
    "flat_bottom_flask": "body_diameter",
    "volumetric_flask": "body_diameter",
    "graduated_cylinder": "outer_diameter",
    "reagent_bottle": "body_diameter",
    "vial": "outer_diameter",
    "petri_dish": "diameter",
    "funnel": "mouth_diameter",
    "glass_rod": "diameter",
    "screw_cap": "outer_diameter",
    "stopper": "top_diameter",
}

_CORE_FIELDS: Dict[str, tuple[str, ...]] = {
    "beaker": ("outer_diameter", "height"),
    "handled_beaker": (
        "outer_diameter",
        "height",
        "handle_projection",
        "handle_lower_z",
        "handle_upper_z",
        "handle_width",
        "handle_depth",
    ),
    "test_tube": ("outer_diameter", "height"),
    "centrifuge_tube": ("outer_diameter", "height", "cone_height"),
    "erlenmeyer_flask": ("body_diameter", "height", "neck_diameter"),
    "round_bottom_flask": ("body_diameter", "neck_diameter", "neck_length"),
    "flat_bottom_flask": (
        "body_diameter",
        "body_height",
        "neck_diameter",
        "neck_length",
    ),
    "volumetric_flask": (
        "body_diameter",
        "body_height",
        "neck_diameter",
        "neck_length",
    ),
    "graduated_cylinder": ("outer_diameter", "height", "base_diameter"),
    "reagent_bottle": (
        "body_diameter",
        "body_height",
        "neck_diameter",
        "neck_height",
    ),
    "vial": ("outer_diameter", "height", "neck_diameter", "neck_height"),
    "petri_dish": ("diameter", "dish_height"),
    "cuvette": ("width", "depth", "height"),
    "funnel": ("mouth_diameter", "cone_height", "tube_length"),
    "pipette": ("shaft_diameter", "bulb_diameter", "bulb_length"),
    "glass_rod": ("diameter", "length"),
    "screw_cap": ("outer_diameter", "height"),
    "rubber_bulb_dropper": (
        "tube_diameter",
        "tube_length",
        "collar_diameter",
        "collar_length",
        "bulb_diameter",
        "bulb_length",
    ),
    "stopper": ("top_diameter", "bottom_diameter", "height"),
    "test_tube_rack": ("width", "depth", "height"),
}


def _cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency check covers this
        raise RuntimeError("OpenCV is required for assisted contour modeling") from exc
    return cv2


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON in %s: %s" % (path, exc)) from exc
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object in %s" % path)
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _safe_id(value: str, field: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_-")
    if not normalized:
        raise ValueError("%s must contain a letter or digit" % field)
    return normalized.lower()


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_image(source: Path, destination_dir: Path, stem: str) -> Path:
    if not source.is_file():
        raise FileNotFoundError("Image does not exist: %s" % source)
    suffix = source.suffix.lower()
    if suffix not in {
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff",
        ".bmp",
        ".heic",
        ".heif",
    }:
        raise ValueError("Unsupported assisted-modeling image type: %s" % source)
    destination_dir.mkdir(parents=True, exist_ok=True)
    if suffix in {".jpg", ".jpeg", ".png"}:
        destination = destination_dir / ("%s%s" % (stem, suffix))
        shutil.copy2(source, destination)
        return destination

    destination = destination_dir / ("%s.jpg" % stem)
    cv2 = _cv2()
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is not None:
        if not cv2.imwrite(
            str(destination), image, [int(cv2.IMWRITE_JPEG_QUALITY), 97]
        ):
            raise RuntimeError("Could not convert image: %s" % source)
        return destination

    sips = shutil.which("sips")
    if sips:
        result = subprocess.run(
            [sips, "-s", "format", "jpeg", str(source), "--out", str(destination)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if result.returncode == 0 and destination.is_file():
            return destination
    raise RuntimeError(
        "Could not decode %s. Convert it to JPEG/PNG or install a HEIC decoder."
        % source
    )


def _detect_image_to_mat_homography(
    image: np.ndarray, manifest_path: Path
) -> tuple[np.ndarray, dict]:
    """Detect at least two mat tags and return image-pixel -> centred-mat-mm."""

    cv2 = _cv2()
    from .mat_alignment import (  # private primitives kept in one implementation
        _detect_markers,
        _dictionary_for_family,
        _select_unique_mat_markers,
        _tag_corners_mat_mm,
    )

    manifest = load_mat_manifest(manifest_path)
    if not manifest.tags:
        raise ValueError("Mat manifest contains no tags: %s" % manifest_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = _dictionary_for_family(cv2, manifest.tags[0].family)
    corners, ids, _rejected = _detect_markers(gray, dictionary, cv2)
    tag_by_id = {tag.tag_id: tag for tag in manifest.tags}
    selected = _select_unique_mat_markers(
        corners, ids, tag_by_id, manifest, gray.shape[:2], cv2
    )
    if len(selected) < 2:
        raise RuntimeError(
            "Only %d modeling-mat tags were detected; at least two are required"
            % len(selected)
        )
    mat_points = []
    image_points = []
    tag_ids = []
    for marker_corners, marker_id in selected:
        mat_points.append(_tag_corners_mat_mm(tag_by_id[marker_id], manifest)[:, :2])
        image_points.append(marker_corners.reshape(4, 2))
        tag_ids.append(int(marker_id))
    mat_xy = np.concatenate(mat_points, axis=0).astype(np.float64)
    image_xy = np.concatenate(image_points, axis=0).astype(np.float64)
    homography, inliers = cv2.findHomography(
        image_xy, mat_xy, method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if homography is None or not np.isfinite(homography).all():
        raise RuntimeError("Could not estimate the modeling-mat homography")
    projected = cv2.perspectiveTransform(
        image_xy.reshape(1, -1, 2), homography
    ).reshape(-1, 2)
    residuals = np.linalg.norm(projected - mat_xy, axis=1)
    return homography.astype(np.float64), {
        "source": "detected_apriltag_homography",
        "detected_tag_ids": sorted(set(tag_ids)),
        "used_corner_count": int(len(image_xy)),
        "inlier_corner_count": int(np.count_nonzero(inliers)) if inliers is not None else int(len(image_xy)),
        "reprojection_rms_mm": float(np.sqrt(np.mean(residuals**2))),
        "reprojection_max_mm": float(np.max(residuals)),
    }


def _calibration_from_view(
    view_spec: Mapping[str, Any],
    image: np.ndarray,
    manifest_path: Path,
    *,
    prefix: str = "",
) -> tuple[np.ndarray, dict]:
    calibration = view_spec.get("%scalibration" % prefix)
    if calibration is not None:
        if not isinstance(calibration, Mapping):
            raise ValueError("%scalibration must be a JSON object" % prefix)
        matrix = np.asarray(
            calibration.get("image_to_mat_homography"), dtype=np.float64
        )
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError(
                "%scalibration.image_to_mat_homography must be a finite 3x3 matrix"
                % prefix
            )
        return matrix, {
            "source": "session_spec",
            "reprojection_rms_mm": calibration.get("reprojection_rms_mm"),
        }
    return _detect_image_to_mat_homography(image, manifest_path)


def _validate_view_spec(view: Mapping[str, Any], seen_ids: set[str]) -> tuple[str, str]:
    view_id = _safe_id(str(view.get("id", "")), "view.id")
    if view_id in seen_ids:
        raise ValueError("Duplicate assisted view id: %s" % view_id)
    role = str(view.get("role", "")).strip().lower()
    if role not in VIEW_ROLES:
        raise ValueError(
            "View %s has unsupported role %r; choose one of: %s"
            % (view_id, role, ", ".join(sorted(VIEW_ROLES)))
        )
    if not view.get("image"):
        raise ValueError("View %s requires image" % view_id)
    return view_id, role


def prepare_assisted_session(
    *,
    spec_path: Path,
    session_dir: Path,
    overwrite: bool = False,
) -> dict:
    """Prepare one to three calibrated photographs for manual contour drawing."""

    cv2 = _cv2()
    spec_path = spec_path.expanduser().resolve()
    session_dir = session_dir.expanduser().resolve()
    spec = _read_json(spec_path)
    if int(spec.get("schema_version", 1)) != ASSISTED_SPEC_SCHEMA_VERSION:
        raise ValueError("Unsupported assisted specification schema_version")
    template_id = str(spec.get("template", "")).strip().lower()
    if template_id not in TEMPLATES:
        raise ValueError(
            "Unknown template %r; choose one of: %s"
            % (template_id, ", ".join(sorted(TEMPLATES)))
        )
    object_name = _safe_id(
        str(spec.get("object_name") or template_id), "object_name"
    )
    manifest_path = _resolve_path(str(spec.get("mat_manifest", "")), spec_path.parent)
    if not manifest_path.is_file():
        raise FileNotFoundError("Mat manifest does not exist: %s" % manifest_path)
    views_spec = spec.get("views")
    if not isinstance(views_spec, list) or not views_spec:
        raise ValueError("Assisted specification requires a non-empty views list")
    capture_mode = str(spec.get("capture_mode", "legacy_compatible"))
    if capture_mode == "manual_three_view":
        roles = [str(view.get("role", "")).strip().lower() for view in views_spec]
        allowed_roles = {"front", "side", "top"}
        if len(roles) > 3 or any(role not in allowed_roles for role in roles):
            raise ValueError(
                "manual_three_view accepts one to three top, front or side views"
            )
        if len(set(roles)) != len(roles):
            raise ValueError(
                "manual_three_view does not accept duplicate view roles"
            )
    if session_dir.exists() and any(session_dir.iterdir()):
        if not overwrite:
            raise RuntimeError(
                "Session directory is not empty. Use --overwrite: %s" % session_dir
            )
        shutil.rmtree(session_dir)
    image_dir = session_dir / "images"
    session_dir.mkdir(parents=True, exist_ok=True)

    prepared_views = []
    seen_ids: set[str] = set()
    for view_index, raw_view in enumerate(views_spec):
        if not isinstance(raw_view, Mapping):
            raise ValueError("Each assisted view must be a JSON object")
        view_id, role = _validate_view_spec(raw_view, seen_ids)
        seen_ids.add(view_id)
        source_image = _resolve_path(str(raw_view["image"]), spec_path.parent)
        copied_image = _copy_image(source_image, image_dir, view_id)
        image = cv2.imread(str(copied_image), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("Could not read image: %s" % copied_image)
        image_to_mat, calibration_report = _calibration_from_view(
            raw_view, image, manifest_path
        )

        prepared_views.append(
            {
                "id": view_id,
                "role": role,
                "title": str(raw_view.get("title") or view_id),
                "plane": str(
                    raw_view.get(
                        "plane",
                        "horizontal"
                        if role in {"axisymmetric_profile", "top"}
                        else "vertical",
                    )
                ),
                "perspective": (
                    dict(raw_view.get("perspective", {}))
                    if isinstance(raw_view.get("perspective", {}), Mapping)
                    else {}
                ),
                "image": str(copied_image.relative_to(session_dir)),
                "source_image": str(source_image),
                "source_image_sha256": _sha256(source_image),
                "image_size_px": [int(image.shape[1]), int(image.shape[0])],
                "image_to_mat_homography": np.round(image_to_mat, 12).tolist(),
                "calibration": calibration_report,
                "annotations": [],
                "approved": False,
                "review_notes": "",
                "view_order": view_index,
            }
        )

    session = {
        "schema_version": ASSISTED_SESSION_SCHEMA_VERSION,
        "workflow": "manual_contour_transparent_parametric",
        "capture_mode": capture_mode,
        "status": "awaiting_annotation",
        "annotation_mode": "manual_only",
        "object_name": object_name,
        "template": template_id,
        "source_spec": str(spec_path),
        "mat_manifest": str(manifest_path),
        "annotation_roles": ["object_outer"]
        + sorted(ANNOTATION_ROLES - {"object_outer"}),
        "views": prepared_views,
        "review": {
            "completed": False,
            "approved_view_count": 0,
            "total_view_count": len(prepared_views),
        },
    }
    _write_json(session_dir / "session.json", session)
    return session


def load_assisted_session(session_dir: Path) -> dict:
    session_dir = session_dir.expanduser().resolve()
    path = session_dir / "session.json"
    if not path.is_file():
        raise FileNotFoundError("Assisted session does not exist: %s" % path)
    payload = _read_json(path)
    if int(payload.get("schema_version", 0)) != ASSISTED_SESSION_SCHEMA_VERSION:
        raise ValueError("Unsupported assisted session schema_version")
    return payload


def _validate_annotation(annotation: Mapping[str, Any], image_size: Sequence[int]) -> dict:
    role = str(annotation.get("role", "")).strip()
    if not role:
        raise ValueError("Each contour requires a role")
    points = np.asarray(annotation.get("points_px"), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Each contour requires at least three [x, y] points")
    if not np.isfinite(points).all():
        raise ValueError("Contour points must be finite")
    width, height = int(image_size[0]), int(image_size[1])
    if (
        np.min(points[:, 0]) < -1
        or np.max(points[:, 0]) > width
        or np.min(points[:, 1]) < -1
        or np.max(points[:, 1]) > height
    ):
        raise ValueError("Contour points lie outside the source image")
    return {
        "id": _safe_id(
            str(annotation.get("id") or "contour"), "annotation.id"
        ),
        "role": role,
        "points_px": np.round(points, 3).tolist(),
    }


def update_assisted_view(
    session_dir: Path,
    view_id: str,
    *,
    annotations: Sequence[Mapping[str, Any]],
    approved: bool,
    review_notes: str = "",
) -> dict:
    """Validate and atomically persist one browser review result."""

    session_dir = session_dir.expanduser().resolve()
    session = load_assisted_session(session_dir)
    target = None
    for view in session["views"]:
        if view["id"] == view_id:
            target = view
            break
    if target is None:
        raise KeyError("Unknown assisted view: %s" % view_id)
    validated = [
        _validate_annotation(item, target["image_size_px"]) for item in annotations
    ]
    if approved and not validated:
        raise ValueError("An approved view requires at least one contour")
    target["annotations"] = validated
    target["approved"] = bool(approved)
    target["review_notes"] = str(review_notes)
    approved_count = sum(bool(view.get("approved")) for view in session["views"])
    session["review"]["approved_view_count"] = approved_count
    session["review"]["completed"] = approved_count == len(session["views"])
    session["status"] = (
        "annotation_complete"
        if session["review"]["completed"]
        else "awaiting_annotation"
    )
    temporary = session_dir / "session.json.tmp"
    _write_json(temporary, session)
    temporary.replace(session_dir / "session.json")
    return target


def _transform_points(points_px: Sequence[Sequence[float]], homography: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    points = np.asarray(points_px, dtype=np.float64)
    return cv2.perspectiveTransform(
        points.reshape(1, -1, 2), homography
    ).reshape(-1, 2)


def _points_for_role(
    contours: Sequence[Mapping[str, Any]], role: str, fallback: bool = False
) -> Optional[np.ndarray]:
    selected = [
        np.asarray(item["points_mm"], dtype=np.float64)
        for item in contours
        if item["role"] == role
    ]
    if not selected and fallback:
        selected = [
            np.asarray(item["points_mm"], dtype=np.float64)
            for item in contours
            if item["role"] == "object_outer"
        ]
    if not selected:
        return None
    return np.concatenate(selected, axis=0)


def _outer_union(contours: Sequence[Mapping[str, Any]]) -> Optional[np.ndarray]:
    selected = [
        np.asarray(item["points_mm"], dtype=np.float64)
        for item in contours
        if item["role"] not in {"hole", "handle_inner"}
    ]
    if not selected:
        return None
    return np.concatenate(selected, axis=0)


def _axis_aligned_extents(points: np.ndarray) -> tuple[float, float]:
    spans = np.ptp(points, axis=0)
    return float(spans[0]), float(spans[1])


def _principal_coordinates(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = points - np.mean(points, axis=0)
    covariance = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, int(np.argmax(eigenvalues))]
    minor = np.array([-major[1], major[0]], dtype=np.float64)
    coordinates = np.column_stack((centered.dot(major), centered.dot(minor)))
    return coordinates, np.column_stack((major, minor))


def _principal_extents(points: np.ndarray) -> tuple[float, float]:
    coordinates, _basis = _principal_coordinates(points)
    spans = np.ptp(coordinates, axis=0)
    major = float(max(spans))
    minor = float(min(spans))
    return major, minor


def _smooth_metric_contour(points: np.ndarray) -> tuple[np.ndarray, dict]:
    """Densely resample and gently smooth a reviewed closed contour in millimetres.

    Smoothing is deliberately performed only on the temporary measurement
    contour.  The reviewed source-pixel control points remain untouched.  A
    final principal-axis scale compensation keeps the approved overall length
    and width from shrinking as rounded corners are introduced.
    """

    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        return points.copy(), {
            "method": "none",
            "reason": "fewer_than_three_points",
            "input_point_count": int(len(points)),
        }

    consecutive = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    points = points[consecutive > 1e-9]
    if len(points) < 3:
        return points.copy(), {
            "method": "none",
            "reason": "degenerate_contour",
            "input_point_count": int(len(points)),
        }

    closed = np.vstack((points, points[0]))
    segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    perimeter = float(np.sum(segment_lengths))
    if perimeter <= 1e-6:
        return points.copy(), {
            "method": "none",
            "reason": "zero_perimeter",
            "input_point_count": int(len(points)),
        }

    sample_count = int(np.clip(math.ceil(perimeter / 0.35), 96, 2048))
    distances = np.linspace(0.0, perimeter, sample_count, endpoint=False)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    segment_indices = np.searchsorted(cumulative, distances, side="right") - 1
    segment_indices = np.clip(segment_indices, 0, len(segment_lengths) - 1)
    fractions = (distances - cumulative[segment_indices]) / np.maximum(
        segment_lengths[segment_indices], 1e-12
    )
    resampled = (
        closed[segment_indices]
        + fractions[:, None]
        * (closed[segment_indices + 1] - closed[segment_indices])
    )

    major, _minor = _principal_extents(resampled)
    sigma_mm = float(np.clip(0.003 * major, 0.35, 1.0))
    spacing_mm = perimeter / sample_count
    sigma_samples = max(0.75, sigma_mm / max(spacing_mm, 1e-12))
    radius = min(
        max(2, int(math.ceil(3.0 * sigma_samples))),
        max(2, sample_count // 8),
    )
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    kernel = np.exp(-0.5 * (offsets.astype(np.float64) / sigma_samples) ** 2)
    kernel /= np.sum(kernel)
    smoothed = np.zeros_like(resampled)
    for offset, weight in zip(offsets, kernel):
        smoothed += weight * np.roll(resampled, int(offset), axis=0)

    raw_center = np.mean(resampled, axis=0)
    smooth_center = np.mean(smoothed, axis=0)
    raw_centered = resampled - raw_center
    covariance = np.cov(raw_centered.T)
    _eigenvalues, basis = np.linalg.eigh(covariance)
    raw_coordinates = raw_centered.dot(basis)
    smooth_coordinates = (smoothed - smooth_center).dot(basis)
    raw_spans = np.ptp(raw_coordinates, axis=0)
    smooth_spans = np.ptp(smooth_coordinates, axis=0)
    scales = np.divide(
        raw_spans,
        smooth_spans,
        out=np.ones_like(raw_spans),
        where=smooth_spans > 1e-12,
    )
    smoothed = (smooth_coordinates * scales).dot(basis.T) + raw_center

    return smoothed, {
        "method": "closed_arc_length_gaussian",
        "input_point_count": int(len(points)),
        "measurement_point_count": int(sample_count),
        "sigma_mm": round(sigma_mm, 6),
        "extent_preservation": "principal_axes",
    }


def _profile_width_samples(points: np.ndarray, sample_count: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Sample silhouette width normal to its PCA major axis."""

    coordinates, _basis = _principal_coordinates(points)
    if np.ptp(coordinates[:, 1]) > np.ptp(coordinates[:, 0]):
        coordinates = coordinates[:, ::-1]
    polygon = coordinates
    u_min, u_max = float(np.min(polygon[:, 0])), float(np.max(polygon[:, 0]))
    samples = np.linspace(u_min, u_max, sample_count)
    widths = np.full(sample_count, np.nan, dtype=np.float64)
    closed = np.vstack((polygon, polygon[0]))
    for sample_index, u_value in enumerate(samples):
        intersections = []
        for left, right in zip(closed[:-1], closed[1:]):
            left_u, right_u = float(left[0]), float(right[0])
            if (left_u <= u_value < right_u) or (right_u <= u_value < left_u):
                fraction = (u_value - left_u) / (right_u - left_u)
                intersections.append(float(left[1] + fraction * (right[1] - left[1])))
        if len(intersections) >= 2:
            widths[sample_index] = max(intersections) - min(intersections)
    return samples, widths


def _set_dimension(
    dimensions: dict,
    sources: dict,
    field: str,
    value: float,
    source: str,
) -> None:
    parameter = TEMPLATES[str(dimensions["_template"])].parameters.get(field)
    if parameter is None or not np.isfinite(value) or value <= 0:
        return
    clipped = float(value)
    if parameter.minimum is not None:
        clipped = max(clipped, float(parameter.minimum))
    if parameter.maximum is not None:
        clipped = min(clipped, float(parameter.maximum))
    dimensions[field] = round(clipped, 3)
    sources[field] = source


def _infer_axisymmetric_profile(
    template_id: str,
    points: np.ndarray,
    dimensions: dict,
    sources: dict,
) -> dict:
    major, minor = _principal_extents(points)
    profile_report: Dict[str, Any] = {
        "major_extent_mm": major,
        "minor_extent_mm": minor,
    }
    primary = _AXISYMMETRIC_PRIMARY_FIELDS.get(template_id)
    if primary:
        long_field, diameter_field = primary
        _set_dimension(dimensions, sources, long_field, major, "profile_major_extent")
        _set_dimension(dimensions, sources, diameter_field, minor, "profile_minor_extent")

    samples, widths = _profile_width_samples(points)
    valid = np.isfinite(widths) & (widths > 0)
    if np.count_nonzero(valid) < 12:
        return profile_report
    valid_widths = widths[valid]
    robust_body_width = float(np.percentile(valid_widths, 85))
    profile_report["robust_body_width_mm"] = robust_body_width

    if template_id == "beaker":
        _set_dimension(
            dimensions, sources, "outer_diameter", robust_body_width, "profile_width_85pct"
        )
    elif template_id in {"reagent_bottle", "vial"}:
        edge_count = max(5, len(widths) // 6)
        left = float(np.nanmedian(widths[2:edge_count]))
        right = float(np.nanmedian(widths[-edge_count:-2]))
        neck_on_left = left < right
        oriented = widths if neck_on_left else widths[::-1]
        threshold = 0.68 * robust_body_width
        candidates = np.flatnonzero(np.isfinite(oriented) & (oriented >= threshold))
        transition_index = int(candidates[0]) if len(candidates) else edge_count
        neck_height = major * transition_index / max(len(oriented) - 1, 1)
        neck_slice = oriented[2:max(transition_index, edge_count)]
        neck_width = float(np.nanmedian(neck_slice))
        if template_id == "reagent_bottle":
            _set_dimension(dimensions, sources, "body_diameter", robust_body_width, "profile_width_85pct")
            _set_dimension(dimensions, sources, "neck_diameter", neck_width, "profile_neck_region")
            _set_dimension(dimensions, sources, "neck_height", neck_height, "profile_transition")
            _set_dimension(dimensions, sources, "body_height", major - neck_height, "profile_total_minus_neck")
        else:
            _set_dimension(dimensions, sources, "outer_diameter", robust_body_width, "profile_width_85pct")
            _set_dimension(dimensions, sources, "neck_diameter", neck_width, "profile_neck_region")
            _set_dimension(dimensions, sources, "neck_height", neck_height, "profile_transition")
            _set_dimension(dimensions, sources, "height", major, "profile_major_extent")
        profile_report.update(
            {
                "neck_end": "left" if neck_on_left else "right",
                "neck_transition_fraction": transition_index / max(len(oriented) - 1, 1),
            }
        )
    elif template_id in {
        "erlenmeyer_flask",
        "round_bottom_flask",
        "flat_bottom_flask",
        "volumetric_flask",
    }:
        edge_count = max(5, len(widths) // 6)
        left = float(np.nanmedian(widths[2:edge_count]))
        right = float(np.nanmedian(widths[-edge_count:-2]))
        neck_on_left = left < right
        oriented = widths if neck_on_left else widths[::-1]
        threshold = 0.68 * robust_body_width
        candidates = np.flatnonzero(
            np.isfinite(oriented) & (oriented >= threshold)
        )
        transition_index = int(candidates[0]) if len(candidates) else edge_count
        neck_region = oriented[2:max(transition_index, edge_count)]
        neck_width = float(np.nanmedian(neck_region))
        transition_length = major * transition_index / max(len(oriented) - 1, 1)
        _set_dimension(
            dimensions, sources, "body_diameter", robust_body_width, "profile_width_85pct"
        )
        _set_dimension(
            dimensions, sources, "neck_diameter", neck_width, "profile_neck_region"
        )
        if template_id == "erlenmeyer_flask":
            _set_dimension(dimensions, sources, "height", major, "profile_major_extent")
            _set_dimension(
                dimensions,
                sources,
                "shoulder_z",
                major - transition_length,
                "profile_neck_transition",
            )
        elif template_id == "flat_bottom_flask":
            _set_dimension(
                dimensions, sources, "neck_length", transition_length, "profile_neck_transition"
            )
            _set_dimension(
                dimensions, sources, "body_height", major - transition_length, "profile_total_minus_neck"
            )
        elif template_id == "volumetric_flask":
            shoulder_z = major - transition_length
            ratio = min(max(neck_width / max(robust_body_width, 1e-6), 0.0), 0.999)
            body_height = 2.0 * shoulder_z / (
                1.0 + math.sqrt(max(0.0, 1.0 - ratio * ratio))
            )
            _set_dimension(
                dimensions, sources, "neck_length", transition_length, "profile_neck_transition"
            )
            _set_dimension(
                dimensions, sources, "body_height", body_height, "profile_ellipsoid_inversion"
            )
        else:
            radius = robust_body_width * 0.5
            neck_radius = neck_width * 0.5
            shoulder_z = radius + math.sqrt(
                max(0.0, radius * radius - neck_radius * neck_radius)
            )
            _set_dimension(
                dimensions,
                sources,
                "neck_length",
                max(1.0, major - shoulder_z),
                "profile_spherical_shoulder_inversion",
            )
        profile_report.update(
            {
                "neck_end": "left" if neck_on_left else "right",
                "neck_transition_fraction": transition_index / max(len(oriented) - 1, 1),
            }
        )
    elif template_id == "graduated_cylinder":
        tube_width = float(np.percentile(valid_widths, 35))
        edge_count = max(5, len(widths) // 6)
        left = float(np.nanmedian(widths[2:edge_count]))
        right = float(np.nanmedian(widths[-edge_count:-2]))
        base_on_left = left > right
        oriented = widths if base_on_left else widths[::-1]
        candidates = np.flatnonzero(
            np.isfinite(oriented) & (oriented <= 1.12 * tube_width)
        )
        transition_index = int(candidates[0]) if len(candidates) else edge_count
        base_thickness = major * transition_index / max(len(oriented) - 1, 1)
        _set_dimension(dimensions, sources, "height", major, "profile_major_extent")
        _set_dimension(dimensions, sources, "base_diameter", robust_body_width, "profile_width_85pct")
        _set_dimension(dimensions, sources, "outer_diameter", tube_width, "profile_tube_width_35pct")
        _set_dimension(dimensions, sources, "base_thickness", base_thickness, "profile_base_transition")
    elif template_id == "funnel":
        edge_count = max(5, len(widths) // 6)
        left = float(np.nanmedian(widths[2:edge_count]))
        right = float(np.nanmedian(widths[-edge_count:-2]))
        tube_on_left = left < right
        oriented = widths if tube_on_left else widths[::-1]
        tube_width = float(np.nanmedian(oriented[2:edge_count]))
        candidates = np.flatnonzero(
            np.isfinite(oriented) & (oriented >= max(1.5 * tube_width, 0.32 * robust_body_width))
        )
        transition_index = int(candidates[0]) if len(candidates) else edge_count
        tube_length = major * transition_index / max(len(oriented) - 1, 1)
        _set_dimension(dimensions, sources, "mouth_diameter", robust_body_width, "profile_width_85pct")
        _set_dimension(dimensions, sources, "outlet_diameter", tube_width, "profile_tube_region")
        _set_dimension(dimensions, sources, "tube_length", tube_length, "profile_tube_transition")
        _set_dimension(dimensions, sources, "cone_height", major - tube_length, "profile_total_minus_tube")
    elif template_id == "centrifuge_tube":
        edge_count = max(5, len(widths) // 6)
        left = float(np.nanmedian(widths[2:edge_count]))
        right = float(np.nanmedian(widths[-edge_count:-2]))
        cone_on_left = left < right
        oriented = widths if cone_on_left else widths[::-1]
        candidates = np.flatnonzero(
            np.isfinite(oriented) & (oriented >= 0.82 * robust_body_width)
        )
        transition_index = int(candidates[0]) if len(candidates) else edge_count
        cone_height = major * transition_index / max(len(oriented) - 1, 1)
        _set_dimension(dimensions, sources, "outer_diameter", robust_body_width, "profile_width_85pct")
        _set_dimension(dimensions, sources, "cone_height", cone_height, "profile_cone_transition")
    elif template_id == "stopper":
        edge_count = max(5, len(widths) // 6)
        left = float(np.nanmedian(widths[2:edge_count]))
        right = float(np.nanmedian(widths[-edge_count:-2]))
        _set_dimension(dimensions, sources, "top_diameter", max(left, right), "profile_end_width")
        _set_dimension(dimensions, sources, "bottom_diameter", min(left, right), "profile_end_width")
        _set_dimension(dimensions, sources, "height", major, "profile_major_extent")
    return profile_report


def _perspective_scale(
    view: Mapping[str, Any], dimensions: Mapping[str, Any]
) -> tuple[float, Optional[float]]:
    """Return a plane-offset scale correction for a wall/mat homography."""

    perspective = view.get("perspective", {})
    if not isinstance(perspective, Mapping):
        return 1.0, None
    camera_distance = perspective.get("camera_distance_mm")
    if camera_distance is None:
        return 1.0, None
    camera_distance = float(camera_distance)
    if camera_distance <= 0:
        raise ValueError("perspective.camera_distance_mm must be positive")
    offset = perspective.get("object_plane_offset_mm")
    if offset is None and bool(perspective.get("object_touches_mat", False)):
        template_id = str(dimensions.get("_template", ""))
        role = str(view.get("role", ""))
        if template_id in {"test_tube_rack", "cuvette"}:
            field = "depth" if role == "front" else "width"
            if field in dimensions:
                offset = 0.5 * float(dimensions[field])
        else:
            for field in (
                "outer_diameter",
                "body_diameter",
                "diameter",
                "base_diameter",
                "top_diameter",
            ):
                if field in dimensions:
                    offset = 0.5 * float(dimensions[field])
                    break
    if offset is None:
        return 1.0, None
    offset = float(offset)
    if not 0 <= offset < camera_distance:
        raise ValueError(
            "perspective object-plane offset must be smaller than camera distance"
        )
    return (camera_distance - offset) / camera_distance, offset


def _horizontal_object_plane_offset_mm(
    view: Mapping[str, Any], dimensions: Mapping[str, Any]
) -> tuple[float, str]:
    """Estimate the silhouette plane above a horizontal modeling mat."""

    perspective = view.get("perspective", {})
    if isinstance(perspective, Mapping) and perspective.get(
        "object_plane_offset_mm"
    ) is not None:
        return float(perspective["object_plane_offset_mm"]), "explicit"

    role = str(view.get("role", ""))
    if role == "top":
        if "height" in dimensions:
            return float(dimensions["height"]), "top_surface_height"
        if "body_height" in dimensions:
            neck = float(
                dimensions.get("neck_height", dimensions.get("neck_length", 0.0))
            )
            return (
                float(dimensions["body_height"]) + neck,
                "top_surface_total_height",
            )
        if "dish_height" in dimensions:
            return float(dimensions["dish_height"]), "top_surface_height"

    diameter_values = [
        float(dimensions[field])
        for field in (
            "outer_diameter",
            "body_diameter",
            "diameter",
            "base_diameter",
            "top_diameter",
            "bulb_diameter",
            "collar_diameter",
            "tube_diameter",
        )
        if field in dimensions and float(dimensions[field]) > 0
    ]
    if diameter_values:
        return 0.5 * max(diameter_values), "lying_object_midplane_radius"
    if "depth" in dimensions and float(dimensions["depth"]) > 0:
        return 0.5 * float(dimensions["depth"]), "lying_object_midplane_depth"
    return 0.0, "mat_plane_fallback"


def _camera_world_rays(
    points_px: Sequence[Sequence[float]], camera_geometry: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return one metric world-space camera centre and unitless world rays."""

    cv2 = _cv2()
    points = np.asarray(points_px, dtype=np.float64)
    camera_matrix = np.asarray(
        camera_geometry["camera_matrix"], dtype=np.float64
    )
    distortion = np.asarray(
        camera_geometry.get("distortion_coefficients", np.zeros(5)),
        dtype=np.float64,
    )
    normalized = cv2.undistortPoints(
        points.reshape(-1, 1, 2), camera_matrix, distortion
    ).reshape(-1, 2)
    directions_camera = np.column_stack(
        (normalized, np.ones(len(normalized), dtype=np.float64))
    )
    rvec = np.asarray(
        camera_geometry["world_to_camera_rvec"], dtype=np.float64
    ).reshape(3, 1)
    tvec = np.asarray(
        camera_geometry["world_to_camera_tvec_mm"], dtype=np.float64
    ).reshape(3)
    world_to_camera, _ = cv2.Rodrigues(rvec)
    camera_center = -world_to_camera.T.dot(tvec)
    directions_world = directions_camera.dot(world_to_camera)
    return camera_center, directions_world


def _intersect_rays_with_axis_plane(
    camera_center: np.ndarray,
    directions_world: np.ndarray,
    *,
    axis: int,
    coordinate_mm: float,
) -> np.ndarray:
    denominator = directions_world[:, axis]
    if np.any(np.abs(denominator) < 1e-9):
        raise RuntimeError("Camera rays are parallel to the requested metric plane")
    distances = (float(coordinate_mm) - camera_center[axis]) / denominator
    if np.any(distances <= 0):
        raise RuntimeError("Requested metric plane lies behind the camera")
    return camera_center[None, :] + distances[:, None] * directions_world


def _vertical_object_depth_mm(
    view: Mapping[str, Any],
    dimensions: Mapping[str, Any],
    camera_geometry: Mapping[str, Any],
) -> tuple[float, dict]:
    """Recover object depth from a known cross-view width or table contact."""

    relevant_annotations = [
        item
        for item in view["annotations"]
        if item.get("role") in {"object_outer", "body_outer"}
    ]
    if not relevant_annotations:
        relevant_annotations = list(view["annotations"])
    points = np.concatenate(
        [
            np.asarray(item["points_px"], dtype=np.float64)
            for item in relevant_annotations
        ],
        axis=0,
    )
    template_id = str(dimensions.get("_template", ""))
    matched_width = None
    if (
        template_id in {"beaker", "handled_beaker"}
        and dimensions.get("outer_diameter") is not None
    ):
        camera_center, directions = _camera_world_rays(points, camera_geometry)
        board_points = _intersect_rays_with_axis_plane(
            camera_center, directions, axis=2, coordinate_mm=0.0
        )
        _samples, widths = _profile_width_samples(board_points[:, :2])
        valid_widths = widths[np.isfinite(widths) & (widths > 0)]
        if len(valid_widths) >= 12:
            board_body_width = float(np.percentile(valid_widths, 40.0))
            matched_width = float(dimensions["outer_diameter"])
            scale = matched_width / max(board_body_width, 1e-9)
            depth = float(
                camera_center[2] + (0.0 - camera_center[2]) * scale
            )
            if min(camera_center[2], 0.0) < depth < max(
                camera_center[2], 0.0
            ):
                return depth, {
                    "reference_dimension": "outer_diameter",
                    "reference_width_mm": matched_width,
                    "board_plane_body_width_mm": board_body_width,
                    "matched_depth_mm": depth,
                    "match_scale": scale,
                }

    bottom_threshold = float(np.percentile(points[:, 1], 90.0))
    bottom_points = points[points[:, 1] >= bottom_threshold]
    camera_center, directions = _camera_world_rays(
        bottom_points, camera_geometry
    )
    floor_y = float(camera_geometry["mat_floor_y_mm"])
    contacts = _intersect_rays_with_axis_plane(
        camera_center, directions, axis=1, coordinate_mm=floor_y
    )
    depth = float(np.median(contacts[:, 2]))
    spread = float(
        1.4826 * np.median(np.abs(contacts[:, 2] - np.median(contacts[:, 2])))
    )
    return depth, {
        "floor_y_mm": floor_y,
        "contact_point_count": int(len(bottom_points)),
        "contact_depth_median_mm": depth,
        "contact_depth_robust_spread_mm": spread,
        "dimension_match_attempted_mm": matched_width,
    }


def _camera_metric_contours(
    view: Mapping[str, Any], dimensions: Mapping[str, Any]
) -> tuple[list[dict], dict]:
    """Back-project reviewed pixels to the physical object silhouette plane."""

    camera_geometry = view["camera_geometry"]
    plane = str(view.get("plane", "horizontal")).lower()
    camera_center = np.asarray(
        camera_geometry["camera_center_mat_mm"], dtype=np.float64
    )
    if plane == "vertical":
        object_depth, plane_report = _vertical_object_depth_mm(
            view, dimensions, camera_geometry
        )
        axis = 2
        coordinate = object_depth
        coordinate_source = (
            "cross_view_dimension_match"
            if plane_report.get("matched_depth_mm") is not None
            else "table_contact_ray"
        )
    else:
        perspective = view.get("perspective", {})
        explicit_offset = (
            perspective.get("object_plane_offset_mm")
            if isinstance(perspective, Mapping)
            else None
        )
        if (
            explicit_offset is None
            and str(view.get("role")) == "axisymmetric_profile"
        ):
            relevant_annotations = [
                item
                for item in view["annotations"]
                if item.get("role") in {"object_outer", "body_outer"}
            ]
            if not relevant_annotations:
                relevant_annotations = list(view["annotations"])
            profile_pixels = np.concatenate(
                [
                    np.asarray(item["points_px"], dtype=np.float64)
                    for item in relevant_annotations
                ],
                axis=0,
            )
            centre, directions = _camera_world_rays(
                profile_pixels, camera_geometry
            )
            board_points = _intersect_rays_with_axis_plane(
                centre, directions, axis=2, coordinate_mm=0.0
            )[:, :2]
            template_id = str(dimensions.get("_template", ""))
            if template_id == "screw_cap":
                apparent_diameter = _principal_extents(board_points)[0]
            else:
                _samples, widths = _profile_width_samples(board_points)
                valid_widths = widths[
                    np.isfinite(widths) & (widths > 0)
                ]
                apparent_diameter = (
                    float(np.percentile(valid_widths, 85.0))
                    if len(valid_widths) >= 12
                    else _principal_extents(board_points)[1]
                )
            camera_distance = abs(float(camera_center[2]))
            physical_diameter = apparent_diameter / (
                1.0 + apparent_diameter / max(2.0 * camera_distance, 1e-9)
            )
            offset = 0.5 * physical_diameter
            coordinate_source = "self_consistent_lying_profile_radius"
        else:
            offset, coordinate_source = _horizontal_object_plane_offset_mm(
                view, dimensions
            )
        sign = -1.0 if camera_center[2] < 0 else 1.0
        axis = 2
        coordinate = sign * offset
        plane_report = {
            "object_plane_offset_mm": offset,
            "signed_object_plane_z_mm": coordinate,
        }
        if coordinate_source == "self_consistent_lying_profile_radius":
            plane_report.update(
                {
                    "board_plane_apparent_diameter_mm": apparent_diameter,
                    "self_consistent_physical_diameter_mm": physical_diameter,
                }
            )

    result = []
    smoothing_reports = []
    for contour in view["annotations"]:
        centre, directions = _camera_world_rays(
            contour["points_px"], camera_geometry
        )
        points_world = _intersect_rays_with_axis_plane(
            centre, directions, axis=axis, coordinate_mm=coordinate
        )
        points_mm = points_world[:, :2]
        points_mm, smoothing_report = _smooth_metric_contour(points_mm)
        smoothing_reports.append(
            {
                "contour_id": contour["id"],
                "role": contour["role"],
                **smoothing_report,
            }
        )
        result.append(
            {
                "id": contour["id"],
                "role": contour["role"],
                "points_mm": np.round(points_mm, 6).tolist(),
            }
        )
    return result, {
        "method": "camera_ray_metric_plane_intersection",
        "plane": plane,
        "coordinate_source": coordinate_source,
        "camera_group_id": camera_geometry.get("group_id"),
        "camera_center_mat_mm": np.round(camera_center, 6).tolist(),
        "pnp_reprojection_rms_px": camera_geometry.get(
            "pnp_reprojection_rms_px"
        ),
        "plane_recovery": plane_report,
        "contour_smoothing": smoothing_reports,
        "applied": True,
    }


def _view_contours_mm(
    view: Mapping[str, Any], dimensions: Mapping[str, Any]
) -> tuple[list[dict], dict]:
    if isinstance(view.get("camera_geometry"), Mapping):
        try:
            return _camera_metric_contours(view, dimensions)
        except (KeyError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            camera_fallback_reason = str(exc)
    else:
        camera_fallback_reason = None

    homography = np.asarray(view["image_to_mat_homography"], dtype=np.float64)
    scale, offset = _perspective_scale(view, dimensions)
    result = []
    smoothing_reports = []
    for contour in view["annotations"]:
        points_mm = _transform_points(contour["points_px"], homography)
        if scale != 1.0:
            center = np.mean(points_mm, axis=0)
            points_mm = center + scale * (points_mm - center)
        points_mm, smoothing_report = _smooth_metric_contour(points_mm)
        smoothing_reports.append(
            {
                "contour_id": contour["id"],
                "role": contour["role"],
                **smoothing_report,
            }
        )
        result.append(
            {
                "id": contour["id"],
                "role": contour["role"],
                "points_mm": np.round(points_mm, 6).tolist(),
            }
        )
    return result, {
        "method": "planar_homography",
        "scale": scale,
        "object_plane_offset_mm": offset,
        "applied": scale != 1.0,
        "camera_geometry_fallback_reason": camera_fallback_reason,
        "contour_smoothing": smoothing_reports,
    }


def _enforce_template_relations(
    template_id: str, dimensions: dict, sources: dict
) -> None:
    """Keep measured macro dimensions compatible with template invariants."""

    if template_id == "handled_beaker":
        height = float(dimensions["height"])
        lower = float(dimensions["handle_lower_z"])
        upper = float(dimensions["handle_upper_z"])
        if not 0 < lower < upper < height:
            example = TEMPLATES[template_id].example_spec()["dimensions_mm"]
            dimensions["handle_lower_z"] = round(
                height
                * float(example["handle_lower_z"])
                / float(example["height"]),
                3,
            )
            dimensions["handle_upper_z"] = round(
                height
                * float(example["handle_upper_z"])
                / float(example["height"]),
                3,
            )
            sources["handle_lower_z"] = "template_scaled_default"
            sources["handle_upper_z"] = "template_scaled_default"
    if template_id == "centrifuge_tube":
        maximum = 0.9 * float(dimensions["height"])
        if float(dimensions["cone_height"]) >= maximum:
            dimensions["cone_height"] = round(maximum, 3)
            sources["cone_height"] = "measured_then_physical_constraint"
    if template_id == "vial" and float(dimensions["neck_height"]) >= float(
        dimensions["height"]
    ):
        dimensions["neck_height"] = round(0.25 * float(dimensions["height"]), 3)
        sources["neck_height"] = "template_scaled_default"
    if template_id == "erlenmeyer_flask":
        height = float(dimensions["height"])
        dimensions["shoulder_z"] = round(
            min(max(float(dimensions["shoulder_z"]), 0.1 * height), 0.95 * height),
            3,
        )
    if template_id == "screw_cap":
        outer = float(dimensions["outer_diameter"])
        if float(dimensions["inner_diameter"]) >= outer:
            dimensions["inner_diameter"] = round(0.82 * outer, 3)
            sources["inner_diameter"] = "template_scaled_default"
    if template_id == "stopper" and float(dimensions["bottom_diameter"]) > float(
        dimensions["top_diameter"]
    ):
        dimensions["top_diameter"], dimensions["bottom_diameter"] = (
            dimensions["bottom_diameter"],
            dimensions["top_diameter"],
        )
        sources["top_diameter"] = "measured_end_width_ordered"
        sources["bottom_diameter"] = "measured_end_width_ordered"

    diameter_fields = (
        "outer_diameter",
        "body_diameter",
        "diameter",
        "mouth_diameter",
        "tube_diameter",
    )
    if "wall_thickness" in dimensions:
        diameters = [
            float(dimensions[field])
            for field in diameter_fields
            if field in dimensions and float(dimensions[field]) > 0
        ]
        if diameters:
            maximum_wall = 0.45 * min(diameters)
            if float(dimensions["wall_thickness"]) >= maximum_wall:
                dimensions["wall_thickness"] = round(max(0.1, maximum_wall), 3)
                sources["wall_thickness"] = "template_scaled_default"


def infer_assisted_dimensions(session: Mapping[str, Any]) -> tuple[dict, dict]:
    """Infer visible template dimensions from approved metric contours."""

    template_id = str(session["template"])
    example = TEMPLATES[template_id].example_spec()
    dimensions: Dict[str, Any] = dict(example["dimensions_mm"])
    dimensions["_template"] = template_id
    sources: Dict[str, str] = {
        key: "template_example_default" for key in example["dimensions_mm"]
    }
    view_reports = []
    has_legacy_axisymmetric_profile = any(
        str(item.get("role")) == "axisymmetric_profile"
        for item in session["views"]
    )

    role_order = {"top": 0, "axisymmetric_profile": 0, "front": 1, "side": 2}
    ordered_views = sorted(
        session["views"],
        key=lambda item: (
            role_order.get(str(item.get("role")), 9),
            int(item.get("view_order", 0)),
        ),
    )
    for view in ordered_views:
        contours, perspective_report = _view_contours_mm(view, dimensions)
        role = view["role"]
        report: Dict[str, Any] = {
            "view_id": view["id"],
            "role": role,
            "perspective_correction": perspective_report,
        }
        object_points = _points_for_role(contours, "object_outer")
        if object_points is None:
            object_points = _outer_union(contours)
        explicit_body_points = _points_for_role(contours, "body_outer")
        body_points = (
            explicit_body_points
            if explicit_body_points is not None
            else object_points
        )
        profile_capable = template_id not in {
            "beaker",
            "handled_beaker",
            "cuvette",
            "test_tube_rack",
        }
        is_profile_view = role == "axisymmetric_profile" or (
            role in {"front", "side"} and profile_capable
        )
        if is_profile_view and object_points is not None:
            report["profile"] = _infer_axisymmetric_profile(
                template_id, object_points, dimensions, sources
            )
            if template_id == "rubber_bulb_dropper":
                component_fields = {
                    "tube_outer": ("tube_length", "tube_diameter"),
                    "collar_outer": ("collar_length", "collar_diameter"),
                    "bulb_outer": ("bulb_length", "bulb_diameter"),
                }
                measured_any = False
                for contour_role, (length_field, diameter_field) in component_fields.items():
                    component = _points_for_role(contours, contour_role)
                    if component is None:
                        continue
                    measured_any = True
                    major, minor = _principal_extents(component)
                    _set_dimension(dimensions, sources, length_field, major, "%s_major_extent" % contour_role)
                    _set_dimension(dimensions, sources, diameter_field, minor, "%s_minor_extent" % contour_role)
                if not measured_any:
                    major, minor = _principal_extents(object_points)
                    default_total = sum(
                        float(dimensions[field])
                        for field in ("tube_length", "collar_length", "bulb_length")
                    )
                    axial_scale = major / max(default_total, 1e-6)
                    radial_scale = minor / max(float(dimensions["bulb_diameter"]), 1e-6)
                    for field in ("tube_length", "collar_length", "bulb_length"):
                        _set_dimension(
                            dimensions,
                            sources,
                            field,
                            float(dimensions[field]) * axial_scale,
                            "profile_total_proportional_split",
                        )
                    for field in ("tube_diameter", "collar_diameter", "bulb_diameter"):
                        _set_dimension(
                            dimensions,
                            sources,
                            field,
                            float(dimensions[field]) * radial_scale,
                            "profile_radial_proportional_scale",
                        )
        elif role in {"top", "front", "side"} and object_points is not None:
            x_extent, y_extent = _axis_aligned_extents(object_points)
            report["extents_mm"] = [x_extent, y_extent]
            if (
                role == "top"
                and template_id in _TOP_DIAMETER_FIELDS
                and not has_legacy_axisymmetric_profile
            ):
                diameter_field = _TOP_DIAMETER_FIELDS[template_id]
                _set_dimension(
                    dimensions,
                    sources,
                    diameter_field,
                    min(x_extent, y_extent),
                    "top_outer_extent",
                )
            elif template_id == "test_tube_rack":
                if role == "top":
                    _set_dimension(dimensions, sources, "width", max(x_extent, y_extent), "top_outer_extent")
                    _set_dimension(dimensions, sources, "depth", min(x_extent, y_extent), "top_outer_extent")
                elif role == "front":
                    _set_dimension(dimensions, sources, "width", x_extent, "front_horizontal_extent")
                    _set_dimension(dimensions, sources, "height", y_extent, "front_vertical_extent")
                else:
                    _set_dimension(dimensions, sources, "depth", x_extent, "side_horizontal_extent")
                    _set_dimension(dimensions, sources, "height", y_extent, "side_vertical_extent")
            elif template_id == "cuvette":
                if role == "top":
                    _set_dimension(dimensions, sources, "width", x_extent, "top_x_extent")
                    _set_dimension(dimensions, sources, "depth", y_extent, "top_y_extent")
                elif role == "front":
                    _set_dimension(dimensions, sources, "width", x_extent, "front_horizontal_extent")
                    _set_dimension(dimensions, sources, "height", y_extent, "front_vertical_extent")
                else:
                    _set_dimension(dimensions, sources, "depth", x_extent, "side_horizontal_extent")
                    _set_dimension(dimensions, sources, "height", y_extent, "side_vertical_extent")
            elif template_id == "handled_beaker":
                if body_points is not None:
                    body_x, body_y = _axis_aligned_extents(body_points)
                    if role == "top":
                        _set_dimension(dimensions, sources, "outer_diameter", min(body_x, body_y), "top_body_extent")
                    elif role == "front":
                        if explicit_body_points is None:
                            _samples, section_widths = _profile_width_samples(
                                body_points
                            )
                            valid_widths = section_widths[
                                np.isfinite(section_widths)
                                & (section_widths > 0)
                            ]
                            if len(valid_widths) >= 12:
                                # The handle occupies fewer vertical sections
                                # than the vessel body.  A lower-middle
                                # percentile therefore recovers the body width
                                # without treating the handle as cup diameter.
                                body_x = float(
                                    np.percentile(valid_widths, 40.0)
                                )
                        _set_dimension(dimensions, sources, "outer_diameter", body_x, "front_body_extent")
                        _set_dimension(dimensions, sources, "height", body_y, "front_body_extent")
                        if explicit_body_points is None:
                            _set_dimension(
                                dimensions,
                                sources,
                                "handle_projection",
                                max(1.0, x_extent - body_x),
                                "front_smoothed_section_body_fallback",
                            )
                handle = _points_for_role(contours, "handle_outer")
                if handle is not None and body_points is not None:
                    handle_x, handle_y = _axis_aligned_extents(handle)
                    body_x, body_y = _axis_aligned_extents(body_points)
                    if role == "front":
                        _set_dimension(
                            dimensions,
                            sources,
                            "handle_projection",
                            max(1.0, x_extent - body_x),
                            "front_outer_minus_body_extent",
                        )
                        body_bottom_y = float(np.max(body_points[:, 1]))
                        handle_min_y = float(np.min(handle[:, 1]))
                        handle_max_y = float(np.max(handle[:, 1]))
                        _set_dimension(
                            dimensions,
                            sources,
                            "handle_lower_z",
                            max(1.0, body_bottom_y - handle_max_y),
                            "front_handle_bbox",
                        )
                        _set_dimension(
                            dimensions,
                            sources,
                            "handle_upper_z",
                            min(body_y, body_bottom_y - handle_min_y),
                            "front_handle_bbox",
                        )
                        inner = _points_for_role(contours, "handle_inner")
                        if inner is not None:
                            inner_x, inner_y = _axis_aligned_extents(inner)
                            _set_dimension(
                                dimensions,
                                sources,
                                "handle_width",
                                max(1.0, 0.25 * ((handle_x - inner_x) + (handle_y - inner_y))),
                                "front_handle_outer_inner_difference",
                            )
                    elif role == "side":
                        _set_dimension(
                            dimensions,
                            sources,
                            "handle_depth",
                            max(1.0, x_extent - body_x),
                            "side_outer_minus_body_extent",
                        )
            elif template_id in {"beaker", "graduated_cylinder"} and body_points is not None:
                body_x, body_y = _axis_aligned_extents(body_points)
                if role == "top":
                    _set_dimension(dimensions, sources, "outer_diameter", min(body_x, body_y), "top_body_extent")
                elif role == "front":
                    if explicit_body_points is None:
                        _samples, section_widths = _profile_width_samples(
                            body_points
                        )
                        valid_widths = section_widths[
                            np.isfinite(section_widths)
                            & (section_widths > 0)
                        ]
                        if len(valid_widths) >= 12:
                            body_x = float(
                                np.percentile(valid_widths, 40.0)
                            )
                    _set_dimension(dimensions, sources, "outer_diameter", body_x, "front_body_extent")
                    _set_dimension(dimensions, sources, "height", body_y, "front_body_extent")
        view_reports.append(report)

    _enforce_template_relations(template_id, dimensions, sources)
    joint_fit_report = None
    calibrated_view_count = sum(
        isinstance(view.get("camera_geometry"), Mapping)
        for view in session["views"]
    )
    if calibrated_view_count:
        try:
            from .joint_silhouette import fit_joint_silhouettes

            joint_dimensions, joint_fit_report = fit_joint_silhouettes(
                session, {key: value for key, value in dimensions.items() if key != "_template"}
            )
            dimensions.update(joint_dimensions)
            for field in joint_fit_report["shared_dimension_fields"]:
                sources[field] = "joint_3d_multiview_silhouette_fit"
            _enforce_template_relations(template_id, dimensions, sources)
        except (KeyError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            joint_fit_report = {
                "method": "joint_3d_template_silhouette_inverse_rendering",
                "status": "fallback_to_metric_plane_measurement",
                "reason": str(exc),
            }
    del dimensions["_template"]
    measured_core = [
        field
        for field in _CORE_FIELDS.get(template_id, ())
        if not str(sources.get(field, "")).startswith("template_")
    ]
    missing_core = [
        field
        for field in _CORE_FIELDS.get(template_id, ())
        if str(sources.get(field, "")).startswith("template_")
    ]
    return dimensions, {
        "views": view_reports,
        "joint_fit": joint_fit_report,
        "dimension_sources": sources,
        "measured_core_fields": measured_core,
        "defaulted_core_fields": missing_core,
    }


def build_assisted_parametric_model(
    *,
    session_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
    registration_points: int = 20000,
) -> dict:
    """Build a template model from all approved assisted-session contours."""

    session_dir = session_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    session = load_assisted_session(session_dir)
    unapproved = [view["id"] for view in session["views"] if not view.get("approved")]
    if unapproved:
        raise RuntimeError(
            "All assisted views must be approved before building; pending: %s"
            % ", ".join(unapproved)
        )
    dimensions, measurement_report = infer_assisted_dimensions(session)
    spec = {
        "schema_version": 1,
        "object_name": session["object_name"],
        "template": session["template"],
        "dimensions_mm": dimensions,
        "metadata": {
            "measurement_workflow": "manual_joint_3d_silhouettes",
            "assisted_session": str(session_dir),
        },
    }
    with tempfile.TemporaryDirectory(prefix="transparent_modeling_") as temporary:
        generated_spec = Path(temporary) / "dimensions.json"
        _write_json(generated_spec, spec)
        report = generate_parametric_model(
            spec_path=generated_spec,
            output_dir=output_dir,
            overwrite=overwrite,
            registration_points=registration_points,
        )
    report["source_spec"] = "generated_from_manual_contours"
    quality_issues = list(report["quality"].get("issues", []))
    defaulted = measurement_report["defaulted_core_fields"]
    if defaulted:
        quality_issues.append("unmeasured_template_core_fields")
    calibration_errors = [
        float(view["calibration"]["reprojection_rms_mm"])
        for view in session["views"]
        if view.get("calibration", {}).get("reprojection_rms_mm") is not None
    ]
    if calibration_errors and max(calibration_errors) > 1.0:
        quality_issues.append("mat_homography_reprojection_warning")
    camera_views = [
        view["camera_geometry"]
        for view in session["views"]
        if isinstance(view.get("camera_geometry"), Mapping)
    ]
    sparse_camera_views = [
        item
        for item in camera_views
        if item.get("status") != "estimated_multiframe"
    ]
    camera_pose_errors = [
        float(item["pnp_reprojection_rms_px"])
        for item in camera_views
        if item.get("pnp_reprojection_rms_px") is not None
    ]
    if sparse_camera_views:
        quality_issues.append("camera_intrinsics_sparse_frame_estimate")
    if camera_pose_errors and max(camera_pose_errors) > 12.0:
        quality_issues.append("camera_pose_reprojection_warning")
    camera_fallback_views = [
        item
        for item in measurement_report["views"]
        if item.get("perspective_correction", {}).get(
            "camera_geometry_fallback_reason"
        )
    ]
    if camera_fallback_views:
        quality_issues.append("camera_geometry_fallback_to_homography")
    joint_fit = measurement_report.get("joint_fit")
    if isinstance(joint_fit, Mapping):
        if joint_fit.get("status") != "success":
            quality_issues.append("joint_silhouette_fit_fallback")
        elif float(joint_fit.get("median_silhouette_iou", 0.0)) < 0.80:
            quality_issues.append("joint_silhouette_fit_residual_warning")
    report["backend"] = "assisted_parametric"
    report["assisted_measurement"] = {
        "session": str(session_dir),
        "annotation_mode": session.get("annotation_mode", "legacy_reviewed"),
        "reviewed_view_count": len(session["views"]),
        "measurement": measurement_report,
        "max_calibration_reprojection_rms_mm": (
            max(calibration_errors) if calibration_errors else None
        ),
        "camera_geometry": {
            "enabled_view_count": len(camera_views),
            "sparse_estimate_view_count": len(sparse_camera_views),
            "max_pnp_reprojection_rms_px": (
                max(camera_pose_errors) if camera_pose_errors else None
            ),
            "fallback_view_ids": [
                item["view_id"] for item in camera_fallback_views
            ],
        },
    }
    report["quality"]["issues"] = sorted(set(quality_issues))
    report["quality"]["status"] = "pass" if not quality_issues else "warning"
    report["quality"]["automatic_install_allowed"] = not quality_issues
    _write_json(output_dir / "report.json", report)
    return report


def assisted_spec_example(
    *,
    template_id: str,
    mat_manifest: str,
    object_name: Optional[str] = None,
) -> dict:
    """Return a recommended top/front/side manual-annotation specification."""

    template_id = str(template_id).strip().lower()
    if template_id not in TEMPLATES:
        raise ValueError("Unknown template: %s" % template_id)
    views = [
        {
            "id": "top",
            "title": "俯视图",
            "role": "top",
            "plane": "horizontal",
            "image": "top.jpg",
        },
        {
            "id": "front",
            "title": "正视图",
            "role": "front",
            "plane": "vertical",
            "image": "front.jpg",
        },
        {
            "id": "side",
            "title": "侧视图",
            "role": "side",
            "plane": "vertical",
            "image": "side.jpg",
        },
    ]
    return {
        "schema_version": ASSISTED_SPEC_SCHEMA_VERSION,
        "capture_mode": "manual_three_view",
        "object_name": object_name or template_id,
        "template": template_id,
        "mat_manifest": mat_manifest,
        "views": views,
    }
