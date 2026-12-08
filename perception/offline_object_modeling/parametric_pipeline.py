"""Generate deterministic laboratory-vessel assets from dimension JSON."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .mesh_utils import (
    TriangleMesh,
    mesh_quality_summary,
    orient_mesh_faces_consistently,
    remove_invalid_mesh,
    sample_mesh_surface,
    write_mesh_ply,
    write_points_normals_ply,
)
from .parametric_geometry import MeshResolution
from .parametric_templates import generate_template
from .ply_utils import PointCloud, write_ply


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_-")
    if not name:
        raise ValueError("object_name must contain at least one letter or digit")
    return name.lower()


def _read_spec(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Parametric specification must be valid JSON: %s" % exc) from exc
    if not isinstance(payload, dict):
        raise ValueError("Parametric specification must be a JSON object")
    return payload


def _deep_merge(base: dict, overrides: Mapping[str, Any]) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _boundary_loop_count(mesh: TriangleMesh) -> tuple[int, int]:
    edge_counts: Dict[tuple[int, int], int] = {}
    for face in mesh.faces:
        for left, right in (
            (int(face[0]), int(face[1])),
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
        ):
            edge = (left, right) if left < right else (right, left)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    boundary = [edge for edge, count in edge_counts.items() if count == 1]
    if not boundary:
        return 0, 0
    adjacency: Dict[int, set[int]] = {}
    for left, right in boundary:
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    remaining = set(adjacency)
    components = 0
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            current = stack.pop()
            for neighbour in adjacency[current]:
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    stack.append(neighbour)
    return components, int(sum(len(neighbours) != 2 for neighbours in adjacency.values()))


def _canonical_object_frame() -> dict:
    identity = np.eye(4, dtype=np.float64).tolist()
    return {
        "schema_version": 1,
        "mesh_units": "millimetres",
        "foundationpose_internal_units": "metres",
        "mesh_scale_to_foundationpose": 0.001,
        "mesh_frame": "object_canonical",
        "foundationpose_frame": "object_canonical",
        "origin_source": "parametric_support_plane_center",
        "origin_in_mesh_mm": [0.0, 0.0, 0.0],
        "axis_convention": {
            "+x": "template primary horizontal direction; pouring spouts default to +X",
            "+y": "right-handed secondary horizontal direction",
            "+z": "upward away from the support plane",
            "handedness": "right",
        },
        "T_foundationpose_from_mesh": identity,
        "T_mesh_from_foundationpose": identity,
    }


def _mesh_resolution_from_spec(
    spec: Mapping[str, Any],
    *,
    radial_segments: Optional[int],
) -> MeshResolution:
    supplied = spec.get("mesh_resolution", {})
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, Mapping):
        raise ValueError("mesh_resolution must be a JSON object")
    allowed = {"radial_segments", "profile_samples", "curve_samples", "sweep_segments"}
    unknown = sorted(set(supplied) - allowed)
    if unknown:
        raise ValueError("Unknown mesh_resolution fields: %s" % ", ".join(unknown))
    return MeshResolution(
        radial_segments=int(radial_segments or supplied.get("radial_segments", 96)),
        profile_samples=int(supplied.get("profile_samples", 8)),
        curve_samples=int(supplied.get("curve_samples", 48)),
        sweep_segments=int(supplied.get("sweep_segments", 32)),
    ).validated()


def generate_parametric_model(
    *,
    spec_path: Path,
    output_dir: Path,
    overwrite: bool = False,
    radial_segments: Optional[int] = None,
    registration_points: int = 20000,
) -> dict:
    spec_path = spec_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not spec_path.is_file():
        raise FileNotFoundError("Parametric specification does not exist: %s" % spec_path)
    spec = _read_spec(spec_path)
    schema_version = int(spec.get("schema_version", 1))
    if schema_version != 1:
        raise ValueError("Unsupported parametric specification schema_version: %s" % schema_version)
    template_id = str(spec.get("template", "")).strip().lower()
    if not template_id:
        raise ValueError("Parametric specification requires template")
    object_name = _safe_name(str(spec.get("object_name") or template_id))
    dimensions = spec.get("dimensions_mm")
    if not isinstance(dimensions, Mapping):
        raise ValueError("Parametric specification requires dimensions_mm")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise RuntimeError(
                "Output directory is not empty. Use --overwrite or choose another directory: %s"
                % output_dir
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolution = _mesh_resolution_from_spec(spec, radial_segments=radial_segments)
    definition, validated_dimensions, generated = generate_template(
        template_id, dimensions, resolution
    )
    mesh, orientation_report = orient_mesh_faces_consistently(
        remove_invalid_mesh(generated.mesh)
    )
    collision_resolution = MeshResolution(
        radial_segments=max(16, resolution.radial_segments // 3),
        profile_samples=max(2, resolution.profile_samples // 2),
        curve_samples=max(8, resolution.curve_samples // 3),
        sweep_segments=max(12, resolution.sweep_segments // 2),
    )
    _, _, collision_generated = generate_template(
        template_id, validated_dimensions, collision_resolution
    )
    collision_mesh, collision_orientation = orient_mesh_faces_consistently(
        remove_invalid_mesh(collision_generated.mesh)
    )

    boundary_loops, open_boundary_vertices = _boundary_loop_count(mesh)
    quality = mesh_quality_summary(mesh)
    quality_issues = []
    if quality["nonmanifold_edges"]:
        quality_issues.append("nonmanifold_edges")
    if quality["degenerate_faces"]:
        quality_issues.append("degenerate_faces")
    if boundary_loops != generated.expected_opening_loops:
        quality_issues.append("unexpected_boundary_loop_count")
    if open_boundary_vertices:
        quality_issues.append("non_loop_boundary_vertices")
    if quality["connected_components"] != generated.expected_components:
        quality_issues.append("unexpected_connected_component_count")
    if float(mesh.bbox_min[2]) < -1e-3:
        quality_issues.append("geometry_below_support_plane")

    object_mesh = output_dir / "object_mesh.ply"
    collision_path = output_dir / "object_collision.ply"
    write_mesh_ply(
        object_mesh,
        mesh,
        comments=[
            "Parametric laboratory vessel in canonical millimetres",
            "Template: %s" % template_id,
        ],
    )
    write_mesh_ply(
        collision_path,
        collision_mesh,
        comments=["Low-resolution parametric collision surface in millimetres"],
    )
    points, normals = sample_mesh_surface(
        mesh, max(1, int(registration_points)), seed=0
    )
    write_points_normals_ply(
        output_dir / "object_registration.ply",
        points,
        normals,
        comments=["Parametric surface samples in canonical millimetres"],
    )
    write_ply(
        output_dir / "object_clean.ply",
        PointCloud(points=points.astype(np.float32)),
        comments=["Parametric surface point cloud in canonical millimetres"],
    )

    task_overrides = spec.get("task_geometry", {})
    if task_overrides is None:
        task_overrides = {}
    if not isinstance(task_overrides, Mapping):
        raise ValueError("task_geometry must be a JSON object")
    task_geometry = _deep_merge(generated.task_geometry, task_overrides)
    object_frame = _canonical_object_frame()
    _write_json(output_dir / "object_frame.json", object_frame)
    object_payload = {
        "schema_version": 1,
        "object_name": object_name,
        "template": template_id,
        "template_title": definition.title,
        "units": "millimetres",
        "coordinate_frame": "object_canonical",
        "dimensions_mm": validated_dimensions,
        "task_geometry": task_geometry,
        "assets": {
            "mesh": "object_mesh.ply",
            "collision_mesh": "object_collision.ply",
            "registration_point_cloud": "object_registration.ply",
            "object_frame": "object_frame.json",
        },
        "metadata": spec.get("metadata", {}),
    }
    _write_json(output_dir / "object.json", object_payload)
    report = {
        "schema_version": 1,
        "status": "complete_parametric",
        "backend": "parametric",
        "object_name": object_name,
        "template": template_id,
        "source_spec": str(spec_path),
        "unit": "millimetre",
        "coordinate_frame": "object_canonical",
        "dimensions_mm": validated_dimensions,
        "mesh_resolution": {
            "radial_segments": resolution.radial_segments,
            "profile_samples": resolution.profile_samples,
            "curve_samples": resolution.curve_samples,
            "sweep_segments": resolution.sweep_segments,
        },
        "mesh_quality": quality,
        "expected_boundary_loops": generated.expected_opening_loops,
        "actual_boundary_loops": boundary_loops,
        "expected_connected_components": generated.expected_components,
        "orientation": orientation_report,
        "collision_orientation": collision_orientation,
        "notes": list(generated.notes),
        "quality": {
            "status": "pass" if not quality_issues else "warning",
            "issues": quality_issues,
            "automatic_install_allowed": not quality_issues,
        },
        "outputs": {
            "object_mesh": str(object_mesh),
            "object_collision": str(collision_path),
            "object_clean": str(output_dir / "object_clean.ply"),
            "object_registration": str(output_dir / "object_registration.ply"),
            "object_frame": str(output_dir / "object_frame.json"),
            "object_metadata": str(output_dir / "object.json"),
        },
    }
    _write_json(output_dir / "report.json", report)
    return report
