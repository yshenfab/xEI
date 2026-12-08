"""Camera estimation for hand-held assisted transparent-object photographs.

The modeling mat supplies metric planar points for per-image pose recovery.
Existing phone photographs often do not have enough tilted board views for an
unconstrained Zhang calibration, so this module uses the EXIF 35 mm equivalent
focal length as a bounded camera prior and uses all visible AprilTags to
validate that prior and estimate each image pose.  The result is deliberately
reported as an estimate, not as a factory or laboratory calibration.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .mat_alignment import (
    _detect_markers,
    _dictionary_for_family,
    _select_unique_mat_markers,
    _tag_corners_mat_mm,
    load_mat_manifest,
)


CAMERA_ESTIMATE_SCHEMA_VERSION = 1


def _cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency check covers this
        raise RuntimeError("OpenCV is required for assisted camera estimation") from exc
    return cv2


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object in %s" % path)
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _rational_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _pillow_metadata(path: Path) -> dict:
    """Read standard EXIF without requiring a platform-specific utility."""

    try:
        from PIL import ExifTags, Image

        with Image.open(path) as image:
            exif = image.getexif()
            result: Dict[str, Any] = {
                "raw_image_size_px": [int(image.size[0]), int(image.size[1])],
                "make": exif.get(271),
                "model": exif.get(272),
                "orientation": exif.get(274),
            }
            try:
                exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
            except Exception:
                exif_ifd = {}
            result["focal_length_mm"] = _rational_float(exif_ifd.get(37386))
            result["focal_length_35mm"] = _rational_float(exif_ifd.get(41989))
            result["lens_model"] = exif_ifd.get(42036)
            return result
    except Exception:
        return {}


def _mdls_value(path: Path, attribute: str) -> Optional[str]:
    """Read macOS metadata as a fallback for HEIC source photographs."""

    try:
        result = subprocess.run(
            ["mdls", "-raw", "-name", attribute, str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except (FileNotFoundError, OSError):
        return None
    value = result.stdout.strip().strip('"')
    if result.returncode != 0 or value in {"", "(null)", "null"}:
        return None
    return value


def read_camera_metadata(path: Path) -> dict:
    """Return the camera identity/focal metadata available in one source image."""

    path = path.expanduser().resolve()
    result = _pillow_metadata(path)
    if not result.get("model"):
        result["model"] = _mdls_value(path, "kMDItemAcquisitionModel")
    if not result.get("make"):
        result["make"] = _mdls_value(path, "kMDItemAcquisitionMake")
    if result.get("focal_length_mm") is None:
        result["focal_length_mm"] = _rational_float(
            _mdls_value(path, "kMDItemFocalLength")
        )
    return result


def focal_pixels_from_35mm(
    image_size_px: Sequence[int], focal_length_35mm: float
) -> float:
    """Convert diagonal 35 mm-equivalent focal length to pixel focal length."""

    width, height = float(image_size_px[0]), float(image_size_px[1])
    full_frame_diagonal_mm = math.hypot(36.0, 24.0)
    return (
        float(focal_length_35mm)
        * math.hypot(width, height)
        / full_frame_diagonal_mm
    )


def camera_matrix_from_35mm(
    image_size_px: Sequence[int], focal_length_35mm: float
) -> np.ndarray:
    """Create an isotropic, centered camera matrix from EXIF field of view."""

    width, height = int(image_size_px[0]), int(image_size_px[1])
    focal_px = focal_pixels_from_35mm((width, height), focal_length_35mm)
    return np.asarray(
        [
            [focal_px, 0.0, (width - 1.0) / 2.0],
            [0.0, focal_px, (height - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _camera_group_key(metadata: Mapping[str, Any], image_size: Sequence[int]) -> str:
    model = str(metadata.get("model") or "unknown_camera")
    focal = metadata.get("focal_length_mm")
    focal_label = "unknown" if focal is None else ("%.3fmm" % float(focal))
    short_edge, long_edge = sorted((int(image_size[0]), int(image_size[1])))
    normalized = "%s_%s_%dx%d" % (model, focal_label, long_edge, short_edge)
    return "_".join(normalized.lower().replace(".", "_").split())


def _detect_tag_observation(
    image_path: Path, manifest_path: Path
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    cv2 = _cv2()
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError("Could not read assisted image: %s" % image_path)
    manifest = load_mat_manifest(manifest_path)
    if not manifest.tags:
        raise ValueError("Mat manifest contains no tags: %s" % manifest_path)
    dictionary = _dictionary_for_family(cv2, manifest.tags[0].family)
    corners, ids, _rejected = _detect_markers(image, dictionary, cv2)
    tag_by_id = {tag.tag_id: tag for tag in manifest.tags}
    selected = _select_unique_mat_markers(
        corners, ids, tag_by_id, manifest, image.shape[:2], cv2
    )
    if len(selected) < 2:
        raise RuntimeError(
            "Only %d modeling-mat tags were detected in %s; need at least two"
            % (len(selected), image_path)
        )
    object_points = np.concatenate(
        [_tag_corners_mat_mm(tag_by_id[tag_id], manifest) for _corners, tag_id in selected],
        axis=0,
    ).astype(np.float64)
    image_points = np.concatenate(
        [marker_corners.reshape(4, 2) for marker_corners, _tag_id in selected],
        axis=0,
    ).astype(np.float64)
    return object_points, image_points, sorted(tag_id for _corners, tag_id in selected)


def _solve_pose(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> dict:
    cv2 = _cv2()
    flags = getattr(cv2, "SOLVEPNP_IPPE", cv2.SOLVEPNP_ITERATIVE)
    candidates = []
    if hasattr(cv2, "solvePnPGeneric"):
        try:
            result = cv2.solvePnPGeneric(
                object_points,
                image_points,
                camera_matrix,
                distortion,
                flags=flags,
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
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            candidates.append((rvec, tvec))
    scored = []
    for rvec, tvec in candidates:
        rotation, _ = cv2.Rodrigues(rvec)
        depths = (rotation.dot(object_points.T) + tvec.reshape(3, 1))[2]
        if np.any(depths <= 0):
            continue
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera_matrix, distortion
        )
        residuals = np.linalg.norm(
            projected.reshape(-1, 2) - image_points, axis=1
        )
        scored.append(
            (
                float(np.sqrt(np.mean(residuals**2))),
                rvec.astype(np.float64),
                tvec.astype(np.float64),
            )
        )
    if not scored:
        raise RuntimeError("solvePnP could not recover a forward-facing mat pose")
    _initial_error, rvec, tvec = min(scored, key=lambda item: item[0])
    if hasattr(cv2, "solvePnPRefineLM"):
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                object_points,
                image_points,
                camera_matrix,
                distortion,
                rvec,
                tvec,
            )
        except Exception:
            pass
    rotation, _ = cv2.Rodrigues(rvec)
    camera_center = -rotation.T.dot(tvec.reshape(3))
    projected, _ = cv2.projectPoints(
        object_points, rvec, tvec, camera_matrix, distortion
    )
    residuals = np.linalg.norm(
        projected.reshape(-1, 2) - image_points, axis=1
    )
    return {
        "world_to_camera_rvec": np.round(rvec.reshape(3), 12).tolist(),
        "world_to_camera_tvec_mm": np.round(tvec.reshape(3), 9).tolist(),
        "camera_center_mat_mm": np.round(camera_center, 6).tolist(),
        "pnp_reprojection_rms_px": float(np.sqrt(np.mean(residuals**2))),
        "pnp_reprojection_max_px": float(np.max(residuals)),
    }


def estimate_assisted_camera_from_sessions(
    session_dirs: Sequence[Path],
    *,
    output_path: Optional[Path] = None,
    update_sessions: bool = True,
    default_focal_length_35mm: Optional[float] = None,
) -> dict:
    """Estimate camera groups and attach a metric PnP pose to every session view."""

    records = []
    sessions: Dict[Path, dict] = {}
    for raw_session_dir in session_dirs:
        session_dir = raw_session_dir.expanduser().resolve()
        session_path = session_dir / "session.json"
        session = _read_json(session_path)
        sessions[session_dir] = session
        manifest_path = Path(session["mat_manifest"]).expanduser().resolve()
        for view in session["views"]:
            image_path = session_dir / str(view["image"])
            source_path = Path(view.get("source_image") or image_path)
            metadata = read_camera_metadata(source_path)
            image_size = [int(value) for value in view["image_size_px"]]
            records.append(
                {
                    "session_dir": session_dir,
                    "session": session,
                    "view": view,
                    "image_path": image_path,
                    "manifest_path": manifest_path,
                    "metadata": metadata,
                    "image_size_px": image_size,
                    "group_id": _camera_group_key(metadata, image_size),
                }
            )
    if not records:
        raise ValueError("No assisted-session views were provided")

    f35_by_group: Dict[str, list[float]] = {}
    for record in records:
        value = record["metadata"].get("focal_length_35mm")
        if value is not None:
            f35_by_group.setdefault(record["group_id"], []).append(float(value))
    known_by_physical_focal: Dict[float, list[float]] = {}
    for record in records:
        physical = record["metadata"].get("focal_length_mm")
        f35 = record["metadata"].get("focal_length_35mm")
        if physical is not None and f35 is not None:
            known_by_physical_focal.setdefault(round(float(physical), 3), []).append(
                float(f35)
            )

    group_reports: Dict[str, dict] = {}
    for record in records:
        group_id = record["group_id"]
        if group_id in group_reports:
            continue
        members = [item for item in records if item["group_id"] == group_id]
        f35_values = list(f35_by_group.get(group_id, []))
        if not f35_values:
            physical = members[0]["metadata"].get("focal_length_mm")
            if physical is not None:
                f35_values = known_by_physical_focal.get(round(float(physical), 3), [])
        if not f35_values and default_focal_length_35mm is not None:
            f35_values = [float(default_focal_length_35mm)]
        if not f35_values:
            raise RuntimeError(
                "No 35 mm-equivalent focal metadata is available for camera group %s"
                % group_id
            )
        focal_35mm = float(np.median(f35_values))
        group_reports[group_id] = {
            "group_id": group_id,
            "device_model": members[0]["metadata"].get("model"),
            "lens_model": members[0]["metadata"].get("lens_model"),
            "physical_focal_length_mm": members[0]["metadata"].get(
                "focal_length_mm"
            ),
            "focal_length_35mm": focal_35mm,
            "frame_count": len(members),
            "status": (
                "estimated_multiframe"
                if len(members) >= 4
                else "single_or_sparse_frame_estimate"
            ),
            "basis": "exif_35mm_field_of_view_plus_apriltag_pnp",
            "principal_point_assumption": "image_center",
            "distortion_assumption": "zero_after_phone_image_processing",
            "frames": [],
        }

    for record in records:
        group = group_reports[record["group_id"]]
        image_size = record["image_size_px"]
        camera_matrix = camera_matrix_from_35mm(
            image_size, float(group["focal_length_35mm"])
        )
        distortion = np.zeros(5, dtype=np.float64)
        object_points, image_points, tag_ids = _detect_tag_observation(
            record["image_path"], record["manifest_path"]
        )
        pose = _solve_pose(
            object_points, image_points, camera_matrix, distortion
        )
        manifest = load_mat_manifest(record["manifest_path"])
        geometry = {
            "group_id": record["group_id"],
            "status": group["status"],
            "basis": group["basis"],
            "camera_matrix": np.round(camera_matrix, 12).tolist(),
            "distortion_coefficients": distortion.tolist(),
            "image_size_px": image_size,
            "focal_length_35mm": group["focal_length_35mm"],
            "detected_tag_ids": tag_ids,
            "mat_floor_y_mm": float(manifest.height_mm - manifest.origin_y_mm),
            **pose,
        }
        record["view"]["camera_geometry"] = geometry
        group["frames"].append(
            {
                "session": record["session_dir"].name,
                "view_id": record["view"]["id"],
                "image_size_px": image_size,
                "camera_matrix": geometry["camera_matrix"],
                "detected_tag_ids": tag_ids,
                **pose,
            }
        )

    for group in group_reports.values():
        errors = [
            float(frame["pnp_reprojection_rms_px"]) for frame in group["frames"]
        ]
        group["pnp_reprojection_rms_px"] = {
            "median": float(np.median(errors)),
            "maximum": float(np.max(errors)),
        }
        group["quality"] = (
            "warning"
            if group["status"] != "estimated_multiframe"
            or float(np.max(errors)) > 12.0
            else "pass"
        )

    result = {
        "schema_version": CAMERA_ESTIMATE_SCHEMA_VERSION,
        "method": "handheld_phone_exif_apriltag_hybrid",
        "calibration_kind": "estimated_not_factory_calibrated",
        "groups": list(group_reports.values()),
    }
    if output_path is not None:
        output_path = output_path.expanduser().resolve()
        _write_json(output_path, result)
    if update_sessions:
        for session_dir, session in sessions.items():
            used_group_ids = sorted(
                {
                    str(view["camera_geometry"]["group_id"])
                    for view in session["views"]
                    if view.get("camera_geometry")
                }
            )
            session["camera_calibration"] = {
                "method": result["method"],
                "calibration_kind": result["calibration_kind"],
                "report": str(output_path) if output_path is not None else None,
                "group_ids": used_group_ids,
            }
            _write_json(session_dir / "session.json", session)
    return result
