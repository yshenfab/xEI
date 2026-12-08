"""Joint 3D silhouette fitting for manually outlined transparent objects.

Every photograph keeps its own object pose because an operator may reposition
the object between top, front and profile captures.  Template dimensions are
shared across all photographs.  The optimizer renders the same 3D template
through each photograph's calibrated pinhole camera and minimizes a symmetric
silhouette distance to the reviewed pixel contour.

The implementation deliberately uses NumPy and OpenCV only.  A deterministic
pattern search keeps this workflow available in the lightweight offline
modeling environment where SciPy is not a required dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from .mesh_utils import TriangleMesh
from .parametric_geometry import MeshResolution
from .parametric_templates import TEMPLATES, generate_template


JOINT_FIT_FIELDS: Dict[str, tuple[str, ...]] = {
    "beaker": ("outer_diameter", "height"),
    "handled_beaker": (
        "outer_diameter",
        "height",
        "handle_projection",
        "handle_width",
        "handle_depth",
    ),
    "test_tube": ("outer_diameter", "height"),
    "reagent_bottle": (
        "body_diameter",
        "body_height",
        "neck_diameter",
        "neck_height",
    ),
    "vial": ("outer_diameter", "height", "neck_diameter", "neck_height"),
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
    "cuvette": ("width", "depth", "height"),
    "test_tube_rack": ("width", "depth", "height"),
}


@dataclass
class _Observation:
    view_id: str
    role: str
    plane: str
    camera_geometry: Mapping[str, Any]
    image_shape: tuple[int, int]
    scale: float
    observed_mask: np.ndarray
    observed_boundary: np.ndarray
    observed_distance: np.ndarray
    bbox_diagonal_px: float
    pose: Dict[str, float]
    pose_initial: Dict[str, float]


def _cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency check covers it
        raise RuntimeError("OpenCV is required for joint silhouette fitting") from exc
    return cv2


def _camera_rays(
    points_px: np.ndarray, camera_geometry: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    cv2 = _cv2()
    matrix = np.asarray(camera_geometry["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(
        camera_geometry.get("distortion_coefficients", np.zeros(5)),
        dtype=np.float64,
    )
    normalized = cv2.undistortPoints(
        np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2),
        matrix,
        distortion,
    ).reshape(-1, 2)
    camera_directions = np.column_stack(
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
    return camera_center, camera_directions.dot(world_to_camera)


def _intersect_axis_plane(
    center: np.ndarray,
    directions: np.ndarray,
    axis: int,
    coordinate: float,
) -> np.ndarray:
    denominator = directions[:, axis]
    if np.any(np.abs(denominator) < 1e-9):
        raise RuntimeError("Silhouette ray is parallel to its initialization plane")
    distance = (float(coordinate) - center[axis]) / denominator
    if np.any(distance <= 0):
        raise RuntimeError("Silhouette initialization plane is behind the camera")
    return center[None, :] + distance[:, None] * directions


def _principal_angle(points_xy: np.ndarray) -> float:
    centered = points_xy - np.mean(points_xy, axis=0)
    covariance = np.cov(centered.T)
    _values, vectors = np.linalg.eigh(covariance)
    major = vectors[:, -1]
    return float(math.degrees(math.atan2(major[1], major[0])))


def _outer_pixel_points(view: Mapping[str, Any]) -> np.ndarray:
    contours = [
        np.asarray(item["points_px"], dtype=np.float64)
        for item in view["annotations"]
        if str(item.get("role")) not in {"hole", "handle_inner"}
    ]
    if not contours:
        raise ValueError("View %s has no outer contour" % view.get("id"))
    return np.concatenate(contours, axis=0)


def _diameter_hint(template_id: str, dimensions: Mapping[str, Any]) -> float:
    fields = {
        "reagent_bottle": ("body_diameter",),
        "rubber_bulb_dropper": (
            "bulb_diameter",
            "collar_diameter",
            "tube_diameter",
        ),
        "stopper": ("top_diameter", "bottom_diameter"),
        "test_tube_rack": ("depth",),
        "cuvette": ("depth",),
    }.get(
        template_id,
        (
            "outer_diameter",
            "body_diameter",
            "diameter",
            "top_diameter",
        ),
    )
    values = [
        float(dimensions[field])
        for field in fields
        if field in dimensions and float(dimensions[field]) > 0
    ]
    return max(values) if values else 20.0


def _height_hint(dimensions: Mapping[str, Any]) -> float:
    if "height" in dimensions:
        return float(dimensions["height"])
    if "body_height" in dimensions:
        return float(dimensions["body_height"]) + float(
            dimensions.get("neck_height", dimensions.get("neck_length", 0.0))
        )
    if "dish_height" in dimensions:
        return float(dimensions["dish_height"])
    return 20.0


def _initial_pose(
    view: Mapping[str, Any],
    template_id: str,
    dimensions: Mapping[str, Any],
) -> Dict[str, float]:
    points = _outer_pixel_points(view)
    geometry = view["camera_geometry"]
    center, rays = _camera_rays(points, geometry)
    role = str(view.get("role", ""))
    plane = str(view.get("plane", "horizontal")).lower()
    camera_side = -1.0 if float(center[2]) < 0 else 1.0

    if plane == "vertical":
        # The object's back envelope is constrained to the vertical modeling
        # mat.  This is a much better-conditioned scale anchor than intersecting
        # a nearly horizontal camera ray with the table/floor line.
        center_depth = camera_side * 0.5 * _diameter_hint(
            template_id, dimensions
        )
        world = _intersect_axis_plane(
            center, rays, axis=2, coordinate=center_depth
        )
        default_yaw = 90.0 if role == "side" else 0.0
        return {
            "x_mm": float(np.mean(world[:, 0])),
            "wall_gap_mm": 0.0,
            "yaw_deg": default_yaw,
            "camera_side": camera_side,
        }

    offset = (
        _height_hint(dimensions)
        if role == "top"
        else 0.5 * _diameter_hint(template_id, dimensions)
    )
    coordinate = camera_side * offset
    world = _intersect_axis_plane(center, rays, axis=2, coordinate=coordinate)
    angle = _principal_angle(world[:, :2])
    return {
        "x_mm": float(np.mean(world[:, 0])),
        "y_mm": float(np.mean(world[:, 1])),
        "yaw_deg": angle,
        "camera_side": camera_side,
    }


def _observed_mask(
    view: Mapping[str, Any], scale: float, image_shape: tuple[int, int]
) -> np.ndarray:
    cv2 = _cv2()
    mask = np.zeros(image_shape, dtype=np.uint8)
    for contour in view["annotations"]:
        points = np.rint(
            np.asarray(contour["points_px"], dtype=np.float64) * float(scale)
        ).astype(np.int32)
        if len(points) < 3:
            continue
        value = 0 if str(contour.get("role")) in {"hole", "handle_inner"} else 255
        cv2.fillPoly(mask, [points], value, lineType=cv2.LINE_8)
    return mask


def _boundary_and_distance(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cv2 = _cv2()
    boundary = cv2.morphologyEx(
        mask, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)
    )
    inverse = np.where(boundary > 0, 0, 255).astype(np.uint8)
    distance = cv2.distanceTransform(inverse, cv2.DIST_L2, 3).astype(np.float32)
    return boundary, distance


def _prepare_observations(
    session: Mapping[str, Any],
    dimensions: Mapping[str, Any],
    fit_image_size: int,
) -> list[_Observation]:
    observations = []
    template_id = str(session["template"])
    for view in session["views"]:
        geometry = view.get("camera_geometry")
        if not isinstance(geometry, Mapping):
            continue
        image_width, image_height = [int(value) for value in view["image_size_px"]]
        scale = min(1.0, float(fit_image_size) / max(image_width, image_height))
        shape = (
            max(1, int(round(image_height * scale))),
            max(1, int(round(image_width * scale))),
        )
        mask = _observed_mask(view, scale, shape)
        boundary, distance = _boundary_and_distance(mask)
        ys, xs = np.nonzero(mask)
        if len(xs) < 12:
            continue
        diagonal = float(math.hypot(np.ptp(xs), np.ptp(ys)))
        pose = _initial_pose(view, template_id, dimensions)
        observations.append(
            _Observation(
                view_id=str(view["id"]),
                role=str(view["role"]),
                plane=str(view.get("plane", "horizontal")).lower(),
                camera_geometry=geometry,
                image_shape=shape,
                scale=scale,
                observed_mask=mask,
                observed_boundary=boundary,
                observed_distance=distance,
                bbox_diagonal_px=max(diagonal, 20.0),
                pose=dict(pose),
                pose_initial=dict(pose),
            )
        )
    return observations


def _transform_mesh(
    mesh: TriangleMesh,
    observation: _Observation,
    pose: Mapping[str, float],
) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    role = observation.role
    plane = observation.plane
    angle = math.radians(float(pose.get("yaw_deg", 0.0)))
    cosine, sine = math.cos(angle), math.sin(angle)

    if plane == "vertical":
        radial_screen = cosine * vertices[:, 0] - sine * vertices[:, 1]
        radial_depth = sine * vertices[:, 0] + cosine * vertices[:, 1]
        floor_y = float(observation.camera_geometry["mat_floor_y_mm"])
        gap = max(0.0, float(pose.get("wall_gap_mm", 0.0)))
        camera_side = float(pose["camera_side"])
        if camera_side < 0:
            radial_depth = radial_depth - float(np.max(radial_depth)) - gap
        else:
            radial_depth = radial_depth - float(np.min(radial_depth)) + gap
        return np.column_stack(
            (
                radial_screen + float(pose["x_mm"]),
                floor_y - vertices[:, 2],
                radial_depth,
            )
        )

    camera_side = float(pose["camera_side"])
    if role == "axisymmetric_profile":
        axial = vertices[:, 2] - 0.5 * (
            float(np.min(vertices[:, 2])) + float(np.max(vertices[:, 2]))
        )
        radial_in_plane = vertices[:, 1]
        world = np.column_stack(
            (
                cosine * axial - sine * radial_in_plane,
                sine * axial + cosine * radial_in_plane,
                camera_side * vertices[:, 0],
            )
        )
        if camera_side < 0:
            world[:, 2] -= float(np.max(world[:, 2]))
        else:
            world[:, 2] -= float(np.min(world[:, 2]))
    else:
        world = np.column_stack(
            (
                cosine * vertices[:, 0] - sine * vertices[:, 1],
                sine * vertices[:, 0] + cosine * vertices[:, 1],
                camera_side * vertices[:, 2],
            )
        )
    world[:, 0] += float(pose["x_mm"])
    world[:, 1] += float(pose["y_mm"])
    return world


def _render_mask(
    mesh: TriangleMesh, observation: _Observation, pose: Mapping[str, float]
) -> np.ndarray:
    cv2 = _cv2()
    world = _transform_mesh(mesh, observation, pose)
    geometry = observation.camera_geometry
    matrix = np.asarray(geometry["camera_matrix"], dtype=np.float64).copy()
    matrix[0, :] *= observation.scale
    matrix[1, :] *= observation.scale
    matrix[2, :] = [0.0, 0.0, 1.0]
    distortion = np.asarray(
        geometry.get("distortion_coefficients", np.zeros(5)), dtype=np.float64
    )
    pixels, _jacobian = cv2.projectPoints(
        world,
        np.asarray(geometry["world_to_camera_rvec"], dtype=np.float64),
        np.asarray(geometry["world_to_camera_tvec_mm"], dtype=np.float64),
        matrix,
        distortion,
    )
    pixels = pixels.reshape(-1, 2)
    camera_rotation, _ = cv2.Rodrigues(
        np.asarray(geometry["world_to_camera_rvec"], dtype=np.float64)
    )
    camera_points = world.dot(camera_rotation.T) + np.asarray(
        geometry["world_to_camera_tvec_mm"], dtype=np.float64
    )
    face_pixels = pixels[mesh.faces]
    face_depths = camera_points[:, 2][mesh.faces]
    valid = (
        np.all(face_depths > 1.0, axis=1)
        & np.isfinite(face_pixels).all(axis=(1, 2))
        & (np.abs(face_pixels) < 1e6).all(axis=(1, 2))
    )
    mask = np.zeros(observation.image_shape, dtype=np.uint8)
    for polygon in np.rint(face_pixels[valid]).astype(np.int32):
        cv2.fillConvexPoly(mask, polygon, 255, lineType=cv2.LINE_8)
    return mask


def _fit_metrics(
    mesh: TriangleMesh, observation: _Observation, pose: Mapping[str, float]
) -> dict:
    predicted = _render_mask(mesh, observation, pose)
    boundary, predicted_distance = _boundary_and_distance(predicted)
    predicted_pixels = boundary > 0
    observed_pixels = observation.observed_boundary > 0
    if np.count_nonzero(predicted_pixels) < 12:
        return {
            "score": 10.0,
            "mean_forward_px": observation.bbox_diagonal_px,
            "mean_reverse_px": observation.bbox_diagonal_px,
            "p95_px": observation.bbox_diagonal_px,
            "iou": 0.0,
        }
    forward = observation.observed_distance[predicted_pixels]
    reverse = predicted_distance[observed_pixels]
    intersection = int(np.count_nonzero((predicted > 0) & (observation.observed_mask > 0)))
    union = int(np.count_nonzero((predicted > 0) | (observation.observed_mask > 0)))
    iou = float(intersection / union) if union else 0.0
    forward_mean = float(np.mean(forward))
    reverse_mean = float(np.mean(reverse)) if len(reverse) else observation.bbox_diagonal_px
    combined = np.concatenate((forward, reverse)) if len(reverse) else forward
    normalized_chamfer = (forward_mean + reverse_mean) / (
        2.0 * observation.bbox_diagonal_px
    )
    return {
        "score": float(0.8 * normalized_chamfer + 0.2 * (1.0 - iou)),
        "mean_forward_px": forward_mean,
        "mean_reverse_px": reverse_mean,
        "p95_px": float(np.percentile(combined, 95.0)),
        "iou": iou,
    }


def _pose_variables(observation: _Observation, template_id: str) -> list[str]:
    if observation.plane == "vertical":
        fields = ["x_mm", "wall_gap_mm"]
        if template_id == "handled_beaker":
            fields.append("yaw_deg")
        return fields
    fields = ["x_mm", "y_mm"]
    if observation.role == "axisymmetric_profile" or template_id == "handled_beaker":
        fields.append("yaw_deg")
    return fields


def _optimize_pose(
    mesh: TriangleMesh,
    observation: _Observation,
    template_id: str,
    passes: int = 3,
) -> None:
    fields = _pose_variables(observation, template_id)
    steps = {
        "x_mm": 12.0,
        "y_mm": 12.0,
        "wall_gap_mm": 4.0,
        "yaw_deg": 12.0,
    }
    best = _fit_metrics(mesh, observation, observation.pose)["score"]
    for _pass in range(max(1, passes)):
        for field in fields:
            candidates = []
            for direction in (-1.0, 1.0):
                candidate = dict(observation.pose)
                candidate[field] += direction * steps[field]
                if field == "wall_gap_mm":
                    candidate[field] = float(np.clip(candidate[field], 0.0, 20.0))
                candidates.append(
                    (_fit_metrics(mesh, observation, candidate)["score"], candidate)
                )
            value, candidate = min(candidates, key=lambda item: item[0])
            if value + 1e-8 < best:
                observation.pose = candidate
                best = value
        for field in fields:
            steps[field] *= 0.5


def _dimension_bounds(
    template_id: str,
    dimensions: Mapping[str, Any],
    fields: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    definition = TEMPLATES[template_id]
    lower = []
    upper = []
    for field in fields:
        value = float(dimensions[field])
        parameter = definition.parameters[field]
        lower.append(max(float(parameter.minimum or 0.01), 0.60 * value))
        upper.append(min(float(parameter.maximum or np.inf), 1.40 * value))
    return np.asarray(lower), np.asarray(upper)


def _apply_relations(
    template_id: str,
    dimensions: Dict[str, Any],
    initial_dimensions: Mapping[str, Any],
) -> None:
    if template_id == "handled_beaker":
        old_height = max(float(initial_dimensions["height"]), 1e-6)
        scale = float(dimensions["height"]) / old_height
        dimensions["handle_lower_z"] = float(
            initial_dimensions["handle_lower_z"]
        ) * scale
        dimensions["handle_upper_z"] = min(
            0.96 * float(dimensions["height"]),
            float(initial_dimensions["handle_upper_z"]) * scale,
        )
    if template_id == "stopper":
        top = float(dimensions["top_diameter"])
        bottom = float(dimensions["bottom_diameter"])
        dimensions["top_diameter"] = max(top, bottom)
        dimensions["bottom_diameter"] = min(top, bottom)
    if template_id in {"vial", "reagent_bottle"}:
        diameter_field = (
            "outer_diameter" if template_id == "vial" else "body_diameter"
        )
        dimensions["neck_diameter"] = min(
            0.98 * float(dimensions[diameter_field]),
            float(dimensions["neck_diameter"]),
        )


def fit_joint_silhouettes(
    session: Mapping[str, Any],
    initial_dimensions: Mapping[str, Any],
    *,
    fit_image_size: int = 720,
    optimizer_passes: int = 6,
) -> tuple[dict, dict]:
    """Fit shared template dimensions and an independent pose for every view."""

    template_id = str(session["template"])
    fields = [
        field
        for field in JOINT_FIT_FIELDS.get(template_id, ())
        if field in initial_dimensions
        and isinstance(initial_dimensions[field], (int, float))
        and float(initial_dimensions[field]) > 0
    ]
    observations = _prepare_observations(
        session, initial_dimensions, fit_image_size=fit_image_size
    )
    if not fields or not observations:
        raise RuntimeError(
            "Joint silhouette fitting requires calibrated camera views and estimable fields"
        )

    resolution = MeshResolution(
        radial_segments=24,
        profile_samples=2,
        curve_samples=18,
        sweep_segments=12,
    )
    dimensions = dict(initial_dimensions)
    _definition, dimensions, geometry = generate_template(
        template_id, dimensions, resolution
    )
    for observation in observations:
        _optimize_pose(geometry.mesh, observation, template_id, passes=4)

    lower, upper = _dimension_bounds(template_id, dimensions, fields)
    vector = np.asarray([float(dimensions[field]) for field in fields])
    step = 0.10 * (upper - lower)
    evaluations = 0

    def evaluate(candidate: np.ndarray) -> tuple[float, dict, TriangleMesh]:
        nonlocal evaluations
        evaluations += 1
        supplied = dict(dimensions)
        for value, field in zip(candidate, fields):
            supplied[field] = float(value)
        _apply_relations(template_id, supplied, initial_dimensions)
        try:
            _definition, validated, candidate_geometry = generate_template(
                template_id, supplied, resolution
            )
        except (ValueError, RuntimeError):
            return 1e3, supplied, geometry.mesh
        scores = [
            _fit_metrics(candidate_geometry.mesh, observation, observation.pose)[
                "score"
            ]
            for observation in observations
        ]
        return float(np.mean(scores)), validated, candidate_geometry.mesh

    best_score, dimensions, best_mesh = evaluate(vector)
    initial_score = best_score
    for _pass in range(max(1, optimizer_passes)):
        for index in range(len(fields)):
            candidates = []
            for direction in (-1.0, 1.0):
                candidate = vector.copy()
                candidate[index] = float(
                    np.clip(
                        candidate[index] + direction * step[index],
                        lower[index],
                        upper[index],
                    )
                )
                score, candidate_dimensions, candidate_mesh = evaluate(candidate)
                candidates.append(
                    (score, candidate, candidate_dimensions, candidate_mesh)
                )
            score, candidate, candidate_dimensions, candidate_mesh = min(
                candidates, key=lambda item: item[0]
            )
            if score + 1e-8 < best_score:
                best_score = score
                vector = candidate
                dimensions = candidate_dimensions
                best_mesh = candidate_mesh
        for observation in observations:
            _optimize_pose(best_mesh, observation, template_id, passes=2)
        best_score, dimensions, best_mesh = evaluate(vector)
        step *= 0.55

    view_reports = []
    for observation in observations:
        metrics = _fit_metrics(best_mesh, observation, observation.pose)
        view_reports.append(
            {
                "view_id": observation.view_id,
                "role": observation.role,
                "plane": observation.plane,
                "independent_object_pose": {
                    key: round(float(value), 6)
                    for key, value in observation.pose.items()
                    if key != "camera_side"
                },
                "mean_forward_boundary_distance_px": round(
                    metrics["mean_forward_px"] / observation.scale, 4
                ),
                "mean_reverse_boundary_distance_px": round(
                    metrics["mean_reverse_px"] / observation.scale, 4
                ),
                "p95_boundary_distance_px": round(
                    metrics["p95_px"] / observation.scale, 4
                ),
                "silhouette_iou": round(metrics["iou"], 6),
                "normalized_score": round(metrics["score"], 8),
            }
        )
    median_iou = float(np.median([item["silhouette_iou"] for item in view_reports]))
    median_p95 = float(
        np.median([item["p95_boundary_distance_px"] for item in view_reports])
    )
    return (
        {
            key: round(float(value), 3)
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else value
            for key, value in dimensions.items()
        },
        {
            "method": "joint_3d_template_silhouette_inverse_rendering",
            "status": "success",
            "shared_dimension_fields": fields,
            "independent_pose_per_view": True,
            "contact_constraints": {
                "horizontal_top": "template_base_on_mat_plane",
                "horizontal_profile": "radial_envelope_tangent_to_mat_plane",
                "vertical": "template_base_on_detected_mat_floor",
            },
            "initial_objective": round(float(initial_score), 8),
            "final_objective": round(float(best_score), 8),
            "objective_improvement_ratio": round(
                max(0.0, initial_score - best_score) / max(initial_score, 1e-9),
                8,
            ),
            "evaluations": int(evaluations),
            "fit_image_long_edge_px": int(fit_image_size),
            "median_silhouette_iou": round(median_iou, 6),
            "median_p95_boundary_distance_px": round(median_p95, 4),
            "views": view_reports,
        },
    )
