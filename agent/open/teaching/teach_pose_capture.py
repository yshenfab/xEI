from __future__ import annotations

import base64
import io
import itertools
import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib import request

from open.config import load_config_file
from open.teaching.pose_transform import compose_pose, normalize_pose
from open.teaching.teach_csv_importer import (
    IMMOVABLE_POSE_SOURCES,
    MOVABLE_POSE_SOURCE,
)


POSE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


@dataclass(frozen=True)
class CapturedTeachPose:
    object_name: str
    object_mobility: str
    object_pose_source: str
    object_pose_at_teach: dict[str, Any]


def capture_mat_object_pose(
    *,
    image_path: Path,
    manifest_path: Path,
    camera_info_path: Path,
    camera_pose: dict[str, Any],
    mat_object_pose: dict[str, Any] | None = None,
    base_frame: str = "robot_base",
) -> dict[str, Any]:
    """Return T_base_object using an AprilTag teaching mat image."""

    camera_mat_pose = detect_mat_pose_in_camera(
        image_path=image_path,
        manifest_path=manifest_path,
        camera_info_path=camera_info_path,
    )
    base_mat_pose = compose_pose(camera_pose, camera_mat_pose)
    object_pose = compose_pose(base_mat_pose, mat_object_pose or identity_pose())
    object_pose["frame_id"] = base_frame
    return object_pose


def capture_foundationpose_object_pose(
    *,
    object_name: str,
    response: dict[str, Any] | None = None,
    service_url: str | None = None,
    target_queries: Iterable[str] | None = None,
    output_frame: str = "robot_base",
    timeout_s: float = 3.0,
    rgb_path: Path | None = None,
    depth_path: Path | None = None,
    camera_info_path: Path | None = None,
    scene_id: str | None = None,
    camera_pose: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return object pose from a FoundationPose service response.

    If the service returns pose in camera frame, pass camera_pose to compose it
    into output_frame.
    """

    data = response if response is not None else _request_foundationpose(
        service_url=service_url,
        target_queries=list(target_queries or [object_name]),
        output_frame=output_frame,
        timeout_s=timeout_s,
        rgb_path=rgb_path,
        depth_path=depth_path,
        camera_info_path=camera_info_path,
        scene_id=scene_id,
    )
    obj = _select_foundationpose_object(data, object_name)
    pose = normalize_pose(_pose_from_object(obj), context=f"foundationpose.{object_name}.pose")
    frame_id = str(obj.get("frame_id") or obj.get("pose", {}).get("frame_id") or output_frame)
    if frame_id == output_frame:
        pose["frame_id"] = output_frame
        return pose
    if camera_pose is None:
        raise ValueError(
            f"FoundationPose returned frame {frame_id!r}, not {output_frame!r}; "
            "provide camera_pose to transform it."
        )
    object_pose = compose_pose(camera_pose, pose)
    object_pose["frame_id"] = output_frame
    return object_pose


def update_annotation_file(
    *,
    path: Path,
    object_name: str,
    object_mobility: str,
    object_pose_source: str,
    object_pose_at_teach: dict[str, Any],
    source_csv: str | None = None,
    skill: str | None = None,
    arm: str | None = None,
    reference_object: str | None = None,
) -> dict[str, Any]:
    """Create or update a teach annotation with the captured object pose."""

    annotation = load_config_file(path)
    if not isinstance(annotation, dict):
        annotation = {}
    if source_csv:
        annotation["source_csv"] = source_csv
    if skill:
        annotation["skill"] = skill
    if arm:
        annotation["arm"] = arm
    if "waypoints" not in annotation:
        annotation["waypoints"] = []

    mobility = _normalize_mobility(object_mobility)
    pose_source = _normalize_pose_source(object_pose_source)
    _validate_pose_source(mobility, pose_source)
    normalized_pose = normalize_pose(object_pose_at_teach, context="object_pose_at_teach")
    frame_id = object_pose_at_teach.get("frame_id")
    if frame_id:
        normalized_pose["frame_id"] = str(frame_id)

    if reference_object:
        annotation.setdefault("object", object_name)
        poses = annotation.setdefault("object_poses_at_teach", {})
        if not isinstance(poses, dict):
            raise ValueError("annotation.object_poses_at_teach must be an object")
        poses[reference_object] = normalized_pose
        sources = annotation.setdefault("object_pose_sources_at_teach", {})
        if not isinstance(sources, dict):
            raise ValueError("annotation.object_pose_sources_at_teach must be an object")
        sources[reference_object] = {
            "object_mobility": mobility,
            "object_pose_source": pose_source,
        }
    else:
        annotation["object"] = object_name
        annotation["object_mobility"] = mobility
        annotation["object_pose_source"] = pose_source
        annotation["object_pose_at_teach"] = normalized_pose

    _write_config(path, annotation)
    return annotation


def detect_mat_pose_in_camera(
    *,
    image_path: Path,
    manifest_path: Path,
    camera_info_path: Path,
) -> dict[str, Any]:
    cv2 = _require_aruco_cv2()
    manifest = load_config_file(manifest_path)
    camera_info = load_config_file(camera_info_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed to read mat image: {image_path}")
    tags = list(manifest.get("tags") or [])
    if not tags:
        raise ValueError(f"mat manifest has no tags: {manifest_path}")
    dictionary = _dictionary_for_family(cv2, str(tags[0].get("family", "tag36h11")))
    corners, ids, _rejected = _detect_markers(cv2, image, dictionary)
    if ids is None or len(ids) == 0:
        raise RuntimeError("no teaching-mat AprilTags detected")

    tag_by_id = {int(tag["id"]): tag for tag in tags}
    detections_by_id: dict[int, list[Any]] = {}
    width = float(manifest["width_mm"])
    height = float(manifest["height_mm"])
    for marker_corners, marker_id in zip(corners, ids.reshape(-1)):
        marker_id = int(marker_id)
        if marker_id not in tag_by_id:
            continue
        detections_by_id.setdefault(marker_id, []).append(
            marker_corners.reshape(4, 2).astype("float64")
        )
    if not detections_by_id:
        raise RuntimeError("no detected AprilTags matched the teaching-mat manifest")

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("numpy is required for teaching-mat pose detection") from exc

    camera_matrix = np.array(
        [
            [float(camera_info["fx"]), 0.0, float(camera_info["cx"])],
            [0.0, float(camera_info["fy"]), float(camera_info["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.array(camera_info.get("distortion", camera_info.get("dist_coeffs", [])), dtype=np.float64)
    if dist_coeffs.size == 0:
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    used_ids = sorted(detections_by_id)
    candidate_count = math.prod(len(detections_by_id[tag_id]) for tag_id in used_ids)
    if candidate_count > 1024:
        raise RuntimeError(
            f"too many duplicate teaching-mat tag combinations: {candidate_count}"
        )
    solve_flags = []
    for flag in (
        getattr(cv2, "SOLVEPNP_IPPE", None),
        getattr(cv2, "SOLVEPNP_ITERATIVE", 0),
    ):
        if flag is not None and flag not in solve_flags:
            solve_flags.append(flag)
    best_solution = None
    for selected_corners in itertools.product(
        *(detections_by_id[tag_id] for tag_id in used_ids)
    ):
        object_points = []
        image_points = []
        for tag_id, marker_corners in zip(used_ids, selected_corners):
            object_points.extend(
                _tag_corners_mat_m(tag_by_id[tag_id], width_mm=width, height_mm=height)
            )
            image_points.extend(marker_corners.tolist())
        obj = np.array(object_points, dtype=np.float64)
        img = np.array(image_points, dtype=np.float64)
        for flags in solve_flags:
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    obj, img, camera_matrix, dist_coeffs, flags=flags
                )
            except cv2.error:
                continue
            if not ok or float(tvec.reshape(3)[2]) <= 0.0:
                continue
            projected, _ = cv2.projectPoints(
                obj, rvec, tvec, camera_matrix, dist_coeffs
            )
            residual = projected.reshape(-1, 2) - img
            reprojection_rmse = float(
                np.sqrt(np.mean(np.sum(residual * residual, axis=1)))
            )
            if not math.isfinite(reprojection_rmse):
                continue
            if best_solution is None or reprojection_rmse < best_solution[0]:
                best_solution = (reprojection_rmse, rvec, tvec)
    if best_solution is None:
        raise RuntimeError("solvePnP failed for teaching-mat AprilTags")
    reprojection_rmse, rvec, tvec = best_solution
    rotation, _ = cv2.Rodrigues(rvec)
    roll, pitch, yaw = _matrix_to_rpy(rotation.tolist())
    return {
        "x": float(tvec.reshape(3)[0]),
        "y": float(tvec.reshape(3)[1]),
        "z": float(tvec.reshape(3)[2]),
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "frame_id": str(camera_info.get("frame_id", "camera_color_optical_frame")),
        "metadata": {
            "used_tag_ids": used_ids,
            "duplicate_tag_ids": sorted(
                tag_id for tag_id, values in detections_by_id.items() if len(values) > 1
            ),
            "candidate_combinations": candidate_count,
            "reprojection_rmse_px": reprojection_rmse,
        },
    }


def identity_pose() -> dict[str, float]:
    return {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}


def load_pose(value: str | None, *, default: dict[str, Any] | None = None, context: str = "pose") -> dict[str, Any]:
    if value is None:
        if default is None:
            raise ValueError(f"{context} is required")
        return dict(default)
    text = str(value).strip()
    if text.startswith("{"):
        data = json.loads(text)
    else:
        path = Path(text).expanduser()
        if path.exists():
            data = load_config_file(path)
        else:
            data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{context} must be an object")
    return data


def load_json_file(path: Path) -> dict[str, Any]:
    data = load_config_file(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON/YAML object")
    return data


def _request_foundationpose(
    *,
    service_url: str | None,
    target_queries: list[str],
    output_frame: str,
    timeout_s: float,
    rgb_path: Path | None,
    depth_path: Path | None,
    camera_info_path: Path | None,
    scene_id: str | None,
) -> dict[str, Any]:
    if not service_url:
        raise ValueError("foundationpose capture requires --service-url or --response-json")
    payload: dict[str, Any] = {
        "target_queries": target_queries,
        "output_frame": output_frame,
        "scene_id": scene_id,
    }
    if rgb_path or depth_path or camera_info_path:
        if not (rgb_path and depth_path and camera_info_path):
            raise ValueError("--rgb-npy, --depth-npy, and --camera-info must be provided together")
        payload["rgbd"] = {
            "rgb": _array_file_payload(rgb_path),
            "depth": _array_file_payload(depth_path),
            "camera_info": load_json_file(camera_info_path),
        }
    url = service_url.rstrip("/")
    if not url.endswith("/estimate"):
        url += "/estimate"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with request.urlopen(req, timeout=timeout_s) as response:  # nosec B310 - user-provided local service URL
        return json.loads(response.read().decode("utf-8"))


def _array_file_payload(path: Path) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("numpy is required for RGB-D FoundationPose payloads") from exc
    array = np.load(path, allow_pickle=False)
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    compressed = zlib.compress(buffer.getvalue())
    return {
        "encoding": "npy.zlib.base64",
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def _select_foundationpose_object(data: dict[str, Any], object_name: str) -> dict[str, Any]:
    objects = data.get("objects")
    if objects is None and isinstance(data.get("world_state"), dict):
        objects = data["world_state"].get("objects")
    if not isinstance(objects, list):
        raise ValueError("FoundationPose response must contain objects list")
    matches = [
        item for item in objects
        if isinstance(item, dict)
        and str(item.get("name") or item.get("label") or item.get("id")) == object_name
    ]
    if not matches:
        raise ValueError(f"FoundationPose response contains no object named {object_name!r}")
    if len(matches) > 1:
        raise ValueError(f"FoundationPose response contains multiple objects named {object_name!r}")
    return matches[0]


def _pose_from_object(obj: dict[str, Any]) -> dict[str, Any]:
    pose = obj.get("pose")
    if not isinstance(pose, dict):
        raise ValueError("FoundationPose object has no pose object")
    if {"x", "y", "z"}.issubset(pose):
        return pose
    position = pose.get("position")
    if isinstance(position, dict):
        result = {
            "x": position.get("x", 0.0),
            "y": position.get("y", 0.0),
            "z": position.get("z", 0.0),
        }
        for key in ("roll", "pitch", "yaw", "qx", "qy", "qz", "qw"):
            if key in pose:
                result[key] = pose[key]
        return result
    raise ValueError("FoundationPose pose must contain x/y/z or position")


def _tag_corners_mat_m(tag: dict[str, Any], *, width_mm: float, height_mm: float) -> list[list[float]]:
    size = float(tag["marker_size_mm"])
    x0 = float(tag["marker_x_mm"]) - width_mm / 2.0
    y0 = height_mm / 2.0 - float(tag["marker_y_mm"])
    corners_mm = [
        [x0, y0, 0.0],
        [x0 + size, y0, 0.0],
        [x0 + size, y0 - size, 0.0],
        [x0, y0 - size, 0.0],
    ]
    return [[value / 1000.0 for value in point] for point in corners_mm]


def _require_aruco_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV with AprilTag/Aruco support is required for mat pose capture.") from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("The installed OpenCV build does not include cv2.aruco.")
    return cv2


def _dictionary_for_family(cv2, family: str):
    normalized = family.lower().replace("_", "")
    candidates = []
    if normalized in ("tag36h11", "apriltag36h11"):
        candidates = ["DICT_APRILTAG_36h11", "DICT_APRILTAG_36H11"]
    else:
        raise ValueError(f"Unsupported AprilTag family: {family}")
    for candidate in candidates:
        if hasattr(cv2.aruco, candidate):
            return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, candidate))
    raise RuntimeError(f"OpenCV does not provide an AprilTag dictionary for {family}")


def _detect_markers(cv2, gray, dictionary):
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return detector.detectMarkers(gray)
    params = cv2.aruco.DetectorParameters_create()
    return cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def _matrix_to_rpy(matrix: list[list[float]]) -> tuple[float, float, float]:
    sy = -matrix[2][0]
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    cp = math.cos(pitch)
    if abs(cp) > 1e-9:
        roll = math.atan2(matrix[2][1], matrix[2][2])
        yaw = math.atan2(matrix[1][0], matrix[0][0])
    else:
        roll = 0.0
        yaw = math.atan2(-matrix[0][1], matrix[1][1])
    return roll, pitch, yaw


def _normalize_mobility(value: str) -> str:
    text = value.strip().lower()
    if text not in {"movable", "immovable"}:
        raise ValueError("object_mobility must be 'movable' or 'immovable'")
    return text


def _normalize_pose_source(value: str) -> str:
    text = value.strip().lower().replace("-", "_")
    aliases = {
        "teach_mat": MOVABLE_POSE_SOURCE,
        "mat_apriltag": MOVABLE_POSE_SOURCE,
        "apriltag_mat": MOVABLE_POSE_SOURCE,
        "foundation_pose": "foundationpose",
        "tag": "fiducial",
        "apriltag": "fiducial",
        "manual": "manual_fixed_pose",
        "fixed_pose": "manual_fixed_pose",
    }
    text = aliases.get(text, text)
    valid = {MOVABLE_POSE_SOURCE} | set(IMMOVABLE_POSE_SOURCES)
    if text not in valid:
        raise ValueError(f"object_pose_source must be one of {sorted(valid)!r}")
    return text


def _validate_pose_source(mobility: str, pose_source: str) -> None:
    if mobility == "movable" and pose_source != MOVABLE_POSE_SOURCE:
        raise ValueError("movable objects must use teach_mat_apriltag during teaching")
    if mobility == "immovable" and pose_source not in IMMOVABLE_POSE_SOURCES:
        raise ValueError("immovable objects must use foundationpose or an immovable-object fallback source")


def _write_config(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Writing YAML annotations requires PyYAML") from exc
        text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
