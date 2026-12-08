"""Composable parameter schemas and generators for common laboratory vessels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np

from .mesh_utils import TriangleMesh
from .parametric_geometry import (
    MeshResolution,
    add_spout_deformation,
    box_mesh,
    cubic_bezier,
    cylinder_mesh,
    merge_meshes,
    revolve_profile,
    sample_monotone_profile,
    sweep_ellipse,
)


_MISSING = object()


@dataclass(frozen=True)
class ParameterSpec:
    description: str
    example: Any
    kind: str = "number"
    required: bool = True
    default: Any = _MISSING
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: tuple[Any, ...] = ()

    def catalog_dict(self) -> dict:
        payload = {
            "type": self.kind,
            "description": self.description,
            "required": self.required,
            "example": self.example,
        }
        if self.default is not _MISSING:
            payload["default"] = self.default
        if self.minimum is not None:
            payload["minimum"] = self.minimum
        if self.maximum is not None:
            payload["maximum"] = self.maximum
        if self.choices:
            payload["choices"] = list(self.choices)
        return payload


@dataclass(frozen=True)
class TemplateGeometry:
    mesh: TriangleMesh
    task_geometry: dict
    expected_opening_loops: int
    expected_components: int = 1
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TemplateDefinition:
    template_id: str
    title: str
    description: str
    parameters: Mapping[str, ParameterSpec]
    generator: Callable[[Mapping[str, Any], MeshResolution], TemplateGeometry]

    def example_spec(self) -> dict:
        return {
            "schema_version": 1,
            "object_name": self.template_id,
            "template": self.template_id,
            "dimensions_mm": {
                name: spec.example for name, spec in self.parameters.items()
            },
        }

    def catalog_dict(self) -> dict:
        return {
            "template": self.template_id,
            "title": self.title,
            "description": self.description,
            "parameters": {
                name: spec.catalog_dict() for name, spec in self.parameters.items()
            },
            "example": self.example_spec(),
        }


def _number(
    description: str,
    example: float,
    *,
    required: bool = True,
    default: Any = _MISSING,
    minimum: float = 0.01,
    maximum: Optional[float] = None,
) -> ParameterSpec:
    return ParameterSpec(
        description=description,
        example=example,
        required=required,
        default=default,
        minimum=minimum,
        maximum=maximum,
    )


def _boolean(description: str, example: bool, *, default: bool) -> ParameterSpec:
    return ParameterSpec(
        description=description,
        example=example,
        kind="boolean",
        required=False,
        default=default,
    )


def _validate_dimensions(
    definition: TemplateDefinition, supplied: Mapping[str, Any]
) -> Dict[str, Any]:
    if not isinstance(supplied, Mapping):
        raise ValueError("dimensions_mm must be a JSON object")
    unknown = sorted(set(supplied) - set(definition.parameters))
    if unknown:
        raise ValueError(
            "Unknown dimensions for %s: %s"
            % (definition.template_id, ", ".join(unknown))
        )
    values: Dict[str, Any] = {}
    missing = []
    for name, spec in definition.parameters.items():
        if name in supplied:
            value = supplied[name]
        elif spec.default is not _MISSING:
            value = spec.default
        elif spec.required:
            missing.append(name)
            continue
        else:
            continue
        if spec.kind == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("%s must be a number in millimetres" % name)
            value = float(value)
            if not np.isfinite(value):
                raise ValueError("%s must be finite" % name)
            if spec.minimum is not None and value < spec.minimum:
                raise ValueError("%s must be at least %g" % (name, spec.minimum))
            if spec.maximum is not None and value > spec.maximum:
                raise ValueError("%s must be at most %g" % (name, spec.maximum))
        elif spec.kind == "boolean":
            if not isinstance(value, bool):
                raise ValueError("%s must be true or false" % name)
        elif spec.kind == "choice":
            if value not in spec.choices:
                raise ValueError("%s must be one of %s" % (name, spec.choices))
        values[name] = value
    if missing:
        raise ValueError(
            "Missing required dimensions for %s: %s"
            % (definition.template_id, ", ".join(missing))
        )
    return values


def _opening(name: str, z: float, radius: float, *, upward: bool = True) -> dict:
    if radius <= 0:
        raise ValueError(
            "%s opening has no usable radius; reduce wall_thickness or increase its diameter"
            % name
        )
    return {
        "name": name,
        "center_mm": [0.0, 0.0, float(z)],
        "normal": [0.0, 0.0, 1.0 if upward else -1.0],
        "usable_radius_mm": float(radius),
    }


def _task(
    *,
    openings: list[dict],
    symmetry: str,
    max_insertion_depth: Optional[float] = None,
    extra: Optional[dict] = None,
) -> dict:
    payload: Dict[str, Any] = {
        "support_plane": {"point_mm": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
        "symmetry": symmetry,
        "openings": openings,
    }
    if max_insertion_depth is not None:
        if max_insertion_depth <= 0:
            raise ValueError(
                "derived max_insertion_depth must be positive; check height and wall dimensions"
            )
        payload["interior"] = {"max_insertion_depth_mm": float(max_insertion_depth)}
    if extra:
        payload.update(extra)
    return payload


def _smooth_revolve(
    points: list[tuple[float, float]],
    resolution: MeshResolution,
    *,
    cap_start: bool,
    cap_end: bool,
) -> TriangleMesh:
    profile = sample_monotone_profile(points, resolution.profile_samples)
    return revolve_profile(
        profile,
        radial_segments=resolution.radial_segments,
        cap_start=cap_start,
        cap_end=cap_end,
    )


def _beaker_body(d: Mapping[str, Any], resolution: MeshResolution) -> TriangleMesh:
    radius = d["outer_diameter"] * 0.5
    fillet = d["bottom_fillet"]
    if fillet >= radius:
        raise ValueError("bottom_fillet must be smaller than the beaker radius")
    mesh = _smooth_revolve(
        [(radius - fillet, 0.0), (radius, fillet), (radius, d["height"])],
        resolution,
        cap_start=True,
        cap_end=False,
    )
    return add_spout_deformation(
        mesh,
        vessel_height=d["height"],
        spout_depth=d["spout_depth"],
        spout_height=d["spout_height"],
        angular_width_deg=d["spout_width_deg"],
    )


def _beaker_task(d: Mapping[str, Any], *, handled: bool = False) -> dict:
    radius = d["outer_diameter"] * 0.5
    extra: Dict[str, Any] = {}
    if d["spout_depth"] > 0:
        extra["pouring"] = {
            "spout_direction": [1.0, 0.0, 0.0],
            "lip_height_mm": d["height"],
        }
    if handled:
        extra["handle"] = {
            "grasp_center_mm": [
                -radius - 0.7 * d["handle_projection"],
                0.0,
                0.5 * (d["handle_lower_z"] + d["handle_upper_z"]),
            ],
            "plane_normal": [0.0, 1.0, 0.0],
        }
    return _task(
        openings=[
            _opening(
                "mouth",
                d["height"],
                radius - d["wall_thickness"],
            )
        ],
        symmetry="none" if handled or d["spout_depth"] > 0 else "continuous_z",
        max_insertion_depth=d["height"] - d["bottom_fillet"] - d["wall_thickness"],
        extra=extra,
    )


def _generate_beaker(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    radius = d["outer_diameter"] * 0.5
    if d["wall_thickness"] >= radius:
        raise ValueError("wall_thickness must be smaller than the beaker radius")
    return TemplateGeometry(
        mesh=_beaker_body(d, resolution),
        task_geometry=_beaker_task(d),
        expected_opening_loops=1,
    )


def _generate_handled_beaker(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    if not 0 < d["handle_lower_z"] < d["handle_upper_z"] < d["height"]:
        raise ValueError("handle attachment heights must lie in order within the vessel height")
    radius = d["outer_diameter"] * 0.5
    overlap = min(d["handle_overlap"], 0.45 * d["handle_width"])
    control = [
        [-radius + overlap, 0.0, d["handle_lower_z"]],
        [-radius - d["handle_projection"], 0.0, d["handle_lower_z"]],
        [-radius - d["handle_projection"], 0.0, d["handle_upper_z"]],
        [-radius + overlap, 0.0, d["handle_upper_z"]],
    ]
    handle = sweep_ellipse(
        cubic_bezier(control, resolution.curve_samples),
        width=d["handle_width"],
        depth=d["handle_depth"],
        cross_section_segments=resolution.sweep_segments,
    )
    return TemplateGeometry(
        mesh=merge_meshes([_beaker_body(d, resolution), handle]),
        task_geometry=_beaker_task(d, handled=True),
        expected_opening_loops=1,
        expected_components=2,
        notes=(
            "The handle overlaps the body as a render-safe mesh component; no mesh Boolean is required.",
            "The handle is opposite the +X pouring spout in the canonical frame.",
        ),
    )


def _generate_test_tube(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    radius = d["outer_diameter"] * 0.5
    if d["height"] <= radius:
        raise ValueError("height must exceed the tube radius")
    angles = np.linspace(-0.5 * np.pi, 0.0, max(4, resolution.profile_samples * 2))
    profile = [(radius * np.cos(a), radius + radius * np.sin(a)) for a in angles]
    profile.append((radius, d["height"]))
    mesh = revolve_profile(profile, radial_segments=resolution.radial_segments)
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("mouth", d["height"], radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=d["height"] - radius - d["wall_thickness"],
        ),
        expected_opening_loops=1,
    )


def _generate_centrifuge_tube(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    radius = d["outer_diameter"] * 0.5
    if d["cone_height"] >= d["height"]:
        raise ValueError("cone_height must be smaller than height")
    mesh = _smooth_revolve(
        [(d["tip_radius"], 0.0), (radius, d["cone_height"]), (radius, d["height"])],
        resolution,
        cap_start=True,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("mouth", d["height"], radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=d["height"] - d["cone_height"] - d["wall_thickness"],
            extra={"conical_bottom": {"apex_z_mm": 0.0, "base_z_mm": d["cone_height"]}},
        ),
        expected_opening_loops=1,
    )


def _generate_erlenmeyer(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    body_radius = d["body_diameter"] * 0.5
    neck_radius = d["neck_diameter"] * 0.5
    if not neck_radius < body_radius or not 0 < d["shoulder_z"] < d["height"]:
        raise ValueError("neck must be narrower than body and shoulder_z must lie within height")
    mesh = _smooth_revolve(
        [
            (body_radius - d["bottom_fillet"], 0.0),
            (body_radius, d["bottom_fillet"]),
            (0.98 * body_radius, 0.55 * d["shoulder_z"]),
            (neck_radius, d["shoulder_z"]),
            (neck_radius, d["height"]),
        ],
        resolution,
        cap_start=True,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("neck", d["height"], neck_radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=d["height"] - d["bottom_fillet"] - d["wall_thickness"],
        ),
        expected_opening_loops=1,
    )


def _round_body_profile(body_radius: float, neck_radius: float, samples: int) -> list[tuple[float, float]]:
    if not 0 < neck_radius < body_radius:
        raise ValueError("neck radius must be smaller than body radius")
    top_angle = float(np.arccos(neck_radius / body_radius))
    angles = np.linspace(-0.5 * np.pi, top_angle, max(8, samples * 4))
    return [
        (body_radius * np.cos(angle), body_radius + body_radius * np.sin(angle))
        for angle in angles
    ]


def _generate_round_bottom_flask(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    body_radius = d["body_diameter"] * 0.5
    neck_radius = d["neck_diameter"] * 0.5
    profile = _round_body_profile(body_radius, neck_radius, resolution.profile_samples)
    shoulder_top = profile[-1][1]
    profile.append((neck_radius, shoulder_top + d["neck_length"]))
    mesh = revolve_profile(profile, radial_segments=resolution.radial_segments)
    total_height = shoulder_top + d["neck_length"]
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("neck", total_height, neck_radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=total_height - d["wall_thickness"],
            extra={"support": {"stability": "requires_external_support"}},
        ),
        expected_opening_loops=1,
    )


def _generate_flat_bottom_flask(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    body_radius = d["body_diameter"] * 0.5
    neck_radius = d["neck_diameter"] * 0.5
    if not neck_radius < body_radius:
        raise ValueError("neck_diameter must be smaller than body_diameter")
    body_height = d["body_height"]
    total_height = body_height + d["neck_length"]
    mesh = _smooth_revolve(
        [
            (0.72 * body_radius, 0.0),
            (body_radius, 0.16 * body_height),
            (body_radius, 0.55 * body_height),
            (neck_radius, body_height),
            (neck_radius, total_height),
        ],
        resolution,
        cap_start=True,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("neck", total_height, neck_radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=total_height - d["wall_thickness"],
        ),
        expected_opening_loops=1,
    )


def _generate_volumetric_flask(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    body_radius = d["body_diameter"] * 0.5
    neck_radius = d["neck_diameter"] * 0.5
    if not neck_radius < body_radius:
        raise ValueError("neck_diameter must be smaller than body_diameter")
    half_height = d["body_height"] * 0.5
    top_angle = float(np.arccos(neck_radius / body_radius))
    angles = np.linspace(-0.5 * np.pi, top_angle, max(8, resolution.profile_samples * 4))
    profile = [
        (body_radius * np.cos(angle), half_height + half_height * np.sin(angle))
        for angle in angles
    ]
    shoulder_z = profile[-1][1]
    total_height = shoulder_z + d["neck_length"]
    profile.append((neck_radius, total_height))
    mesh = revolve_profile(profile, radial_segments=resolution.radial_segments)
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("neck", total_height, neck_radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=total_height - d["wall_thickness"],
            extra={"calibration_mark": {"z_mm": total_height - 0.35 * d["neck_length"]}},
        ),
        expected_opening_loops=1,
    )


def _generate_graduated_cylinder(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    radius = d["outer_diameter"] * 0.5
    base_radius = d["base_diameter"] * 0.5
    if base_radius <= radius:
        raise ValueError("base_diameter must exceed outer_diameter")
    base = cylinder_mesh(
        base_radius,
        d["base_thickness"],
        radial_segments=resolution.radial_segments,
    )
    tube = cylinder_mesh(
        radius,
        d["height"] - d["base_thickness"],
        radial_segments=resolution.radial_segments,
        z_offset=d["base_thickness"] * 0.7,
        cap_start=True,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=merge_meshes([base, tube]),
        task_geometry=_task(
            openings=[_opening("mouth", d["height"], radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=d["height"] - d["base_thickness"] - d["wall_thickness"],
        ),
        expected_opening_loops=1,
        expected_components=2,
    )


def _generate_reagent_bottle(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    body_radius = d["body_diameter"] * 0.5
    neck_radius = d["neck_diameter"] * 0.5
    if not neck_radius < body_radius:
        raise ValueError("neck_diameter must be smaller than body_diameter")
    total_height = d["body_height"] + d["neck_height"]
    mesh = _smooth_revolve(
        [
            (0.92 * body_radius, 0.0),
            (body_radius, d["bottom_fillet"]),
            (body_radius, 0.78 * d["body_height"]),
            (neck_radius, d["body_height"]),
            (neck_radius, total_height),
        ],
        resolution,
        cap_start=True,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("neck", total_height, neck_radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=total_height - d["bottom_fillet"] - d["wall_thickness"],
        ),
        expected_opening_loops=1,
    )


def _generate_vial(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    radius = d["outer_diameter"] * 0.5
    neck_radius = d["neck_diameter"] * 0.5
    if not neck_radius < radius or d["neck_height"] >= d["height"]:
        raise ValueError("vial neck must be narrower and shorter than the body")
    shoulder_z = d["height"] - d["neck_height"]
    mesh = _smooth_revolve(
        [
            (0.92 * radius, 0.0),
            (radius, d["bottom_fillet"]),
            (radius, 0.82 * shoulder_z),
            (neck_radius, shoulder_z),
            (neck_radius, d["height"]),
        ],
        resolution,
        cap_start=True,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("neck", d["height"], neck_radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=d["height"] - d["bottom_fillet"] - d["wall_thickness"],
        ),
        expected_opening_loops=1,
    )


def _generate_petri_dish(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    radius = d["diameter"] * 0.5
    dish = cylinder_mesh(
        radius,
        d["dish_height"],
        radial_segments=resolution.radial_segments,
        cap_start=True,
        cap_end=False,
    )
    meshes = [dish]
    components = 1
    if d["include_lid"]:
        lid_radius = radius + d["lid_clearance"]
        lid_bottom = max(0.0, d["dish_height"] - d["lid_overlap"])
        lid = cylinder_mesh(
            lid_radius,
            d["lid_height"],
            radial_segments=resolution.radial_segments,
            z_offset=lid_bottom,
            cap_start=False,
            cap_end=True,
        )
        meshes.append(lid)
        components = 2
    return TemplateGeometry(
        mesh=merge_meshes(meshes),
        task_geometry=_task(
            openings=[_opening("dish", d["dish_height"], radius - d["wall_thickness"])],
            symmetry="continuous_z",
            max_insertion_depth=d["dish_height"] - d["wall_thickness"],
            extra={"lid": {"included_in_mesh": d["include_lid"]}},
        ),
        expected_opening_loops=2 if d["include_lid"] else 1,
        expected_components=components,
    )


def _generate_cuvette(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    del resolution
    mesh = box_mesh(
        [d["width"], d["depth"], d["height"]],
        center_xyz=[0.0, 0.0, 0.5 * d["height"]],
        open_top=True,
    )
    usable_radius = 0.5 * min(d["width"], d["depth"]) - d["wall_thickness"]
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[_opening("mouth", d["height"], usable_radius)],
            symmetry="twofold_z",
            max_insertion_depth=d["height"] - d["wall_thickness"],
        ),
        expected_opening_loops=1,
    )


def _generate_funnel(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    outlet_radius = d["outlet_diameter"] * 0.5
    mouth_radius = d["mouth_diameter"] * 0.5
    if mouth_radius <= outlet_radius:
        raise ValueError("mouth_diameter must exceed outlet_diameter")
    total_height = d["tube_length"] + d["cone_height"]
    mesh = _smooth_revolve(
        [
            (outlet_radius, 0.0),
            (outlet_radius, d["tube_length"]),
            (mouth_radius, total_height),
        ],
        resolution,
        cap_start=False,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[
                _opening("outlet", 0.0, outlet_radius - d["wall_thickness"], upward=False),
                _opening("mouth", total_height, mouth_radius - d["wall_thickness"]),
            ],
            symmetry="continuous_z",
        ),
        expected_opening_loops=2,
    )


def _generate_separatory_funnel(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    tube_radius = d["outlet_diameter"] * 0.5
    body_radius = d["body_diameter"] * 0.5
    neck_radius = d["neck_diameter"] * 0.5
    body_start = d["outlet_length"]
    body_top = body_start + d["body_height"]
    total_height = body_top + d["neck_height"]
    body = _smooth_revolve(
        [
            (tube_radius, 0.0),
            (tube_radius, body_start),
            (0.72 * body_radius, body_start + 0.18 * d["body_height"]),
            (body_radius, body_start + 0.48 * d["body_height"]),
            (0.78 * body_radius, body_start + 0.78 * d["body_height"]),
            (neck_radius, body_top),
            (neck_radius, total_height),
        ],
        resolution,
        cap_start=False,
        cap_end=False,
    )
    stopcock_z = d["stopcock_z"]
    if not 0 < stopcock_z < body_start:
        raise ValueError("stopcock_z must lie on the outlet tube")
    handle_path = [
        [-0.5 * d["stopcock_handle_length"], 0.0, stopcock_z],
        [0.5 * d["stopcock_handle_length"], 0.0, stopcock_z],
    ]
    stopcock = sweep_ellipse(
        handle_path,
        width=d["stopcock_handle_diameter"],
        depth=d["stopcock_handle_diameter"],
        cross_section_segments=resolution.sweep_segments,
    )
    return TemplateGeometry(
        mesh=merge_meshes([body, stopcock]),
        task_geometry=_task(
            openings=[
                _opening("outlet", 0.0, tube_radius - d["wall_thickness"], upward=False),
                _opening("neck", total_height, neck_radius - d["wall_thickness"]),
            ],
            symmetry="none",
            extra={"stopcock": {"axis": [1.0, 0.0, 0.0], "center_mm": [0.0, 0.0, stopcock_z]}},
        ),
        expected_opening_loops=2,
        expected_components=2,
    )


def _generate_pipette(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    shaft_radius = d["shaft_diameter"] * 0.5
    bulb_radius = d["bulb_diameter"] * 0.5
    tip_radius = d["tip_diameter"] * 0.5
    bulb_bottom = d["tip_length"] + d["lower_shaft_length"]
    bulb_top = bulb_bottom + d["bulb_length"]
    total_height = bulb_top + d["upper_shaft_length"]
    mesh = _smooth_revolve(
        [
            (tip_radius, 0.0),
            (shaft_radius, d["tip_length"]),
            (shaft_radius, bulb_bottom),
            (bulb_radius, bulb_bottom + 0.28 * d["bulb_length"]),
            (bulb_radius, bulb_bottom + 0.72 * d["bulb_length"]),
            (shaft_radius, bulb_top),
            (shaft_radius, total_height),
        ],
        resolution,
        cap_start=False,
        cap_end=False,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[
                _opening("tip", 0.0, tip_radius - d["wall_thickness"], upward=False),
                _opening("top", total_height, shaft_radius - d["wall_thickness"]),
            ],
            symmetry="continuous_z",
            extra={"dispense_axis": [0.0, 0.0, -1.0]},
        ),
        expected_opening_loops=2,
    )


def _generate_burette(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    radius = d["tube_diameter"] * 0.5
    tip_radius = d["tip_diameter"] * 0.5
    mesh = _smooth_revolve(
        [
            (tip_radius, 0.0),
            (radius, d["tip_length"]),
            (radius, d["height"]),
        ],
        resolution,
        cap_start=False,
        cap_end=False,
    )
    stopcock_z = d["tip_length"] + d["stopcock_offset"]
    stopcock = sweep_ellipse(
        [
            [-0.5 * d["stopcock_handle_length"], 0.0, stopcock_z],
            [0.5 * d["stopcock_handle_length"], 0.0, stopcock_z],
        ],
        width=d["stopcock_handle_diameter"],
        depth=d["stopcock_handle_diameter"],
        cross_section_segments=resolution.sweep_segments,
    )
    return TemplateGeometry(
        mesh=merge_meshes([mesh, stopcock]),
        task_geometry=_task(
            openings=[
                _opening("tip", 0.0, tip_radius - d["wall_thickness"], upward=False),
                _opening("top", d["height"], radius - d["wall_thickness"]),
            ],
            symmetry="none",
            extra={"stopcock": {"axis": [1.0, 0.0, 0.0], "center_mm": [0.0, 0.0, stopcock_z]}},
        ),
        expected_opening_loops=2,
        expected_components=2,
    )


def _generate_glass_rod(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    mesh = cylinder_mesh(
        d["diameter"] * 0.5,
        d["length"],
        radial_segments=resolution.radial_segments,
        cap_start=True,
        cap_end=True,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[],
            symmetry="continuous_z",
            extra={"tool_axis": [0.0, 0.0, 1.0]},
        ),
        expected_opening_loops=0,
    )


def _generate_screw_cap(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    mesh = cylinder_mesh(
        d["outer_diameter"] * 0.5,
        d["height"],
        radial_segments=resolution.radial_segments,
        cap_start=True,
        cap_end=True,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[],
            symmetry="continuous_z",
            extra={
                "cap": {
                    "inner_diameter_mm": float(d["inner_diameter"]),
                    "threaded": True,
                }
            },
        ),
        expected_opening_loops=0,
    )


def _generate_rubber_bulb_dropper(
    d: Mapping[str, Any], resolution: MeshResolution
) -> TemplateGeometry:
    tip_radius = 0.5 * d["tip_diameter"]
    tube_radius = 0.5 * d["tube_diameter"]
    collar_radius = 0.5 * d["collar_diameter"]
    bulb_radius = 0.5 * d["bulb_diameter"]
    tube_top = d["tube_length"]
    collar_top = tube_top + d["collar_length"]
    total_length = collar_top + d["bulb_length"]
    mesh = _smooth_revolve(
        [
            (tip_radius, 0.0),
            (tube_radius, 0.15 * d["tube_length"]),
            (tube_radius, tube_top),
            (collar_radius, tube_top + 0.12 * d["collar_length"]),
            (collar_radius, collar_top),
            (0.72 * bulb_radius, collar_top + 0.06 * d["bulb_length"]),
            (bulb_radius, collar_top + 0.34 * d["bulb_length"]),
            (0.92 * bulb_radius, collar_top + 0.72 * d["bulb_length"]),
            (0.28 * bulb_radius, total_length),
        ],
        resolution,
        cap_start=True,
        cap_end=True,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[],
            symmetry="continuous_z",
            extra={
                "dispense_axis": [0.0, 0.0, -1.0],
                "total_length_mm": float(total_length),
                "components": ["glass_tube", "collar", "rubber_bulb"],
            },
        ),
        expected_opening_loops=0,
    )


def _generate_stopper(d: Mapping[str, Any], resolution: MeshResolution) -> TemplateGeometry:
    if d["top_diameter"] < d["bottom_diameter"]:
        raise ValueError("stopper top_diameter must be at least bottom_diameter")
    mesh = _smooth_revolve(
        [
            (0.5 * d["bottom_diameter"], 0.0),
            (0.5 * d["top_diameter"], d["height"]),
        ],
        resolution,
        cap_start=True,
        cap_end=True,
    )
    return TemplateGeometry(
        mesh=mesh,
        task_geometry=_task(
            openings=[],
            symmetry="continuous_z",
            extra={"stopper": {"material": "rubber_or_polymer"}},
        ),
        expected_opening_loops=0,
    )


def _generate_test_tube_rack(
    d: Mapping[str, Any], resolution: MeshResolution
) -> TemplateGeometry:
    del resolution
    width = float(d["width"])
    depth = float(d["depth"])
    height = float(d["height"])
    plate = float(d["plate_thickness"])
    rail = float(d["rail_width"])
    leg = float(d["leg_width"])
    if 2.0 * rail >= min(width, depth):
        raise ValueError("rail_width is too large for the rack footprint")
    if plate >= height:
        raise ValueError("plate_thickness must be smaller than rack height")
    meshes = []
    for z in (0.5 * plate, height - 0.5 * plate):
        meshes.extend(
            [
                box_mesh([width, rail, plate], center_xyz=[0.0, -0.5 * (depth - rail), z]),
                box_mesh([width, rail, plate], center_xyz=[0.0, 0.5 * (depth - rail), z]),
                box_mesh(
                    [rail, depth - 2.0 * rail, plate],
                    center_xyz=[-0.5 * (width - rail), 0.0, z],
                ),
                box_mesh(
                    [rail, depth - 2.0 * rail, plate],
                    center_xyz=[0.5 * (width - rail), 0.0, z],
                ),
            ]
        )
    # A 5 x 4 laboratory rack: intersecting bars leave twenty usable slots while
    # preserving an honest open collision mesh instead of a solid top plate.
    for x in (-0.3 * width, -0.1 * width, 0.1 * width, 0.3 * width):
        meshes.append(
            box_mesh(
                [rail, depth - 2.0 * rail, plate],
                center_xyz=[x, 0.0, height - 0.5 * plate],
            )
        )
    for y in (-0.25 * depth, 0.0, 0.25 * depth):
        meshes.append(
            box_mesh(
                [width - 2.0 * rail, rail, plate],
                center_xyz=[0.0, y, height - 0.5 * plate],
            )
        )
    for x in (-0.5 * (width - leg), 0.5 * (width - leg)):
        for y in (-0.5 * (depth - leg), 0.5 * (depth - leg)):
            meshes.append(
                box_mesh(
                    [leg, leg, height - 2.0 * plate],
                    center_xyz=[x, y, 0.5 * height],
                )
            )
    slot_centers = [
        [x, y, height]
        for y in (-0.375 * depth, -0.125 * depth, 0.125 * depth, 0.375 * depth)
        for x in (-0.4 * width, -0.2 * width, 0.0, 0.2 * width, 0.4 * width)
    ]
    return TemplateGeometry(
        mesh=merge_meshes(meshes),
        task_geometry=_task(
            openings=[],
            symmetry="twofold_z",
            extra={
                "tube_slots": {
                    "centers_mm": slot_centers,
                    "usable_diameter_mm": float(d["hole_diameter"]),
                    "axis": [0.0, 0.0, 1.0],
                }
            },
        ),
        expected_opening_loops=0,
        expected_components=19,
    )


COMMON_BEAKER_PARAMETERS: Dict[str, ParameterSpec] = {
    "outer_diameter": _number("Maximum exterior body diameter", 85.0),
    "height": _number("Support plane to rim height", 110.0),
    "wall_thickness": _number("Nominal wall thickness used for task geometry", 1.8, required=False, default=1.8),
    "bottom_fillet": _number("Exterior bottom corner radius", 4.0, required=False, default=4.0),
    "spout_depth": _number("Radial spout projection; zero disables the spout", 7.0, required=False, default=0.0, minimum=0.0),
    "spout_height": _number("Vertical height influenced by the spout", 12.0, required=False, default=12.0),
    "spout_width_deg": _number("Angular width of the spout deformation", 55.0, required=False, default=55.0, minimum=5.0, maximum=160.0),
}


def _template_registry() -> Dict[str, TemplateDefinition]:
    handled = dict(COMMON_BEAKER_PARAMETERS)
    handled.update(
        {
            "handle_lower_z": _number("Lower handle attachment height", 28.0),
            "handle_upper_z": _number("Upper handle attachment height", 92.0),
            "handle_projection": _number("Outward distance beyond the body radius", 42.0),
            "handle_width": _number("Handle cross-section size in its curve plane", 10.0),
            "handle_depth": _number("Handle cross-section thickness normal to its plane", 8.0),
            "handle_overlap": _number("Endpoint overlap into the body", 3.0, required=False, default=3.0),
        }
    )
    templates = [
        TemplateDefinition("beaker", "烧杯", "Cylindrical vessel with optional pouring spout.", COMMON_BEAKER_PARAMETERS, _generate_beaker),
        TemplateDefinition("handled_beaker", "带柄烧杯/量杯", "Beaker body plus a swept elliptical handle.", handled, _generate_handled_beaker),
        TemplateDefinition("test_tube", "试管/培养管", "Cylindrical tube with a hemispherical bottom.", {
            "outer_diameter": _number("Exterior diameter", 18.0), "height": _number("Overall height", 150.0),
            "wall_thickness": _number("Nominal wall thickness", 1.0, required=False, default=1.0),
        }, _generate_test_tube),
        TemplateDefinition("centrifuge_tube", "锥底离心管", "Cylindrical tube with a conical bottom.", {
            "outer_diameter": _number("Exterior diameter", 29.0), "height": _number("Overall height", 115.0),
            "cone_height": _number("Conical bottom height", 28.0), "tip_radius": _number("Rounded tip radius", 1.5, required=False, default=1.5),
            "wall_thickness": _number("Nominal wall thickness", 0.8, required=False, default=0.8),
        }, _generate_centrifuge_tube),
        TemplateDefinition("erlenmeyer_flask", "锥形瓶", "Flat-bottom conical flask with a straight neck.", {
            "body_diameter": _number("Maximum body diameter", 85.0), "height": _number("Overall height", 145.0),
            "shoulder_z": _number("Height where the neck begins", 102.0), "neck_diameter": _number("Exterior neck diameter", 28.0),
            "bottom_fillet": _number("Bottom edge radius", 5.0, required=False, default=5.0),
            "wall_thickness": _number("Nominal wall thickness", 1.8, required=False, default=1.8),
        }, _generate_erlenmeyer),
        TemplateDefinition("round_bottom_flask", "圆底烧瓶", "Spherical body with a single straight neck.", {
            "body_diameter": _number("Spherical body diameter", 100.0), "neck_diameter": _number("Exterior neck diameter", 26.0),
            "neck_length": _number("Straight neck length", 65.0), "wall_thickness": _number("Nominal wall thickness", 1.8, required=False, default=1.8),
        }, _generate_round_bottom_flask),
        TemplateDefinition("flat_bottom_flask", "平底烧瓶", "Rounded flask body with a stable flat base.", {
            "body_diameter": _number("Maximum body diameter", 100.0), "body_height": _number("Body and shoulder height", 105.0),
            "neck_diameter": _number("Exterior neck diameter", 28.0), "neck_length": _number("Straight neck length", 55.0),
            "wall_thickness": _number("Nominal wall thickness", 1.8, required=False, default=1.8),
        }, _generate_flat_bottom_flask),
        TemplateDefinition("volumetric_flask", "容量瓶", "Ellipsoidal calibrated body with a long narrow neck.", {
            "body_diameter": _number("Maximum body diameter", 80.0), "body_height": _number("Ellipsoidal body height", 105.0),
            "neck_diameter": _number("Exterior neck diameter", 19.0), "neck_length": _number("Straight neck length", 105.0),
            "wall_thickness": _number("Nominal wall thickness", 1.5, required=False, default=1.5),
        }, _generate_volumetric_flask),
        TemplateDefinition("graduated_cylinder", "量筒", "Tall cylindrical vessel on a broad circular base.", {
            "outer_diameter": _number("Exterior tube diameter", 32.0), "height": _number("Overall height", 250.0),
            "base_diameter": _number("Base plate diameter", 75.0), "base_thickness": _number("Base plate thickness", 8.0),
            "wall_thickness": _number("Nominal wall thickness", 1.5, required=False, default=1.5),
        }, _generate_graduated_cylinder),
        TemplateDefinition("reagent_bottle", "试剂瓶/培养基瓶", "Straight bottle with a rounded shoulder and neck.", {
            "body_diameter": _number("Maximum body diameter", 86.0), "body_height": _number("Body height through shoulder", 125.0),
            "neck_diameter": _number("Exterior neck diameter", 42.0), "neck_height": _number("Straight neck height", 28.0),
            "bottom_fillet": _number("Bottom edge radius", 5.0, required=False, default=5.0),
            "wall_thickness": _number("Nominal wall thickness", 2.0, required=False, default=2.0),
        }, _generate_reagent_bottle),
        TemplateDefinition("vial", "样品瓶/西林瓶", "Small cylindrical vial with shoulder and neck.", {
            "outer_diameter": _number("Maximum body diameter", 25.0), "height": _number("Overall height", 55.0),
            "neck_diameter": _number("Exterior neck diameter", 14.0), "neck_height": _number("Neck height", 9.0),
            "bottom_fillet": _number("Bottom edge radius", 2.0, required=False, default=2.0),
            "wall_thickness": _number("Nominal wall thickness", 1.0, required=False, default=1.0),
        }, _generate_vial),
        TemplateDefinition("petri_dish", "培养皿", "Shallow circular dish with an optional overlapping lid.", {
            "diameter": _number("Dish exterior diameter", 90.0), "dish_height": _number("Dish height", 15.0),
            "wall_thickness": _number("Nominal wall thickness", 1.2, required=False, default=1.2),
            "include_lid": _boolean("Generate the lid as a second component", True, default=True),
            "lid_clearance": _number("Radial lid clearance", 1.5, required=False, default=1.5),
            "lid_height": _number("Lid exterior height", 12.0, required=False, default=12.0),
            "lid_overlap": _number("Vertical overlap over the dish wall", 8.0, required=False, default=8.0),
        }, _generate_petri_dish),
        TemplateDefinition("cuvette", "比色皿", "Open rectangular optical cell.", {
            "width": _number("Exterior X dimension", 12.5), "depth": _number("Exterior Y dimension", 12.5),
            "height": _number("Overall height", 45.0), "wall_thickness": _number("Nominal wall thickness", 1.0, required=False, default=1.0),
        }, _generate_cuvette),
        TemplateDefinition("funnel", "玻璃漏斗", "Open conical funnel with a straight outlet tube.", {
            "mouth_diameter": _number("Upper mouth diameter", 75.0), "cone_height": _number("Conical section height", 65.0),
            "outlet_diameter": _number("Outlet exterior diameter", 10.0), "tube_length": _number("Straight outlet length", 80.0),
            "wall_thickness": _number("Nominal wall thickness", 1.2, required=False, default=1.2),
        }, _generate_funnel),
        TemplateDefinition("separatory_funnel", "分液漏斗", "Pear-shaped vessel with outlet tube and stopcock handle.", {
            "body_diameter": _number("Maximum body diameter", 95.0), "body_height": _number("Pear body height", 145.0),
            "outlet_diameter": _number("Outlet exterior diameter", 9.0), "outlet_length": _number("Outlet length below body", 80.0),
            "neck_diameter": _number("Exterior neck diameter", 30.0), "neck_height": _number("Straight neck height", 35.0),
            "stopcock_z": _number("Stopcock height above outlet tip", 45.0), "stopcock_handle_length": _number("Stopcock handle length", 55.0),
            "stopcock_handle_diameter": _number("Stopcock handle diameter", 8.0),
            "wall_thickness": _number("Nominal wall thickness", 1.8, required=False, default=1.8),
        }, _generate_separatory_funnel),
        TemplateDefinition("pipette", "移液管/滴管", "Axisymmetric pipette with a central bulb.", {
            "shaft_diameter": _number("Main shaft exterior diameter", 7.0), "tip_diameter": _number("Tip exterior diameter", 2.0),
            "tip_length": _number("Tapered tip length", 45.0), "lower_shaft_length": _number("Shaft below bulb", 80.0),
            "bulb_diameter": _number("Maximum bulb diameter", 18.0), "bulb_length": _number("Bulb length", 45.0),
            "upper_shaft_length": _number("Shaft above bulb", 120.0),
            "wall_thickness": _number("Nominal wall thickness", 0.8, required=False, default=0.8),
        }, _generate_pipette),
        TemplateDefinition("burette", "滴定管", "Long graduated tube with a transverse stopcock handle.", {
            "tube_diameter": _number("Main tube exterior diameter", 13.0), "height": _number("Overall tube height", 650.0),
            "tip_diameter": _number("Outlet tip exterior diameter", 3.0), "tip_length": _number("Tapered outlet length", 65.0),
            "stopcock_offset": _number("Stopcock distance above tip transition", 20.0),
            "stopcock_handle_length": _number("Stopcock handle length", 45.0), "stopcock_handle_diameter": _number("Stopcock handle diameter", 7.0),
            "wall_thickness": _number("Nominal wall thickness", 1.0, required=False, default=1.0),
        }, _generate_burette),
        TemplateDefinition("glass_rod", "玻璃棒", "Closed cylindrical glass rod.", {
            "diameter": _number("Rod diameter", 6.0), "length": _number("Rod length", 200.0),
        }, _generate_glass_rod),
        TemplateDefinition("screw_cap", "螺旋瓶盖", "Closed cylindrical cap with task-level inner diameter metadata.", {
            "outer_diameter": _number("Maximum exterior diameter", 28.0),
            "height": _number("Overall cap height", 18.0),
            "inner_diameter": _number("Nominal mating diameter", 23.0),
        }, _generate_screw_cap),
        TemplateDefinition("rubber_bulb_dropper", "胶头滴管", "Glass dropper tube with a connector collar and rubber bulb at one end.", {
            "tip_diameter": _number("Glass outlet tip diameter", 1.8, maximum=3.0),
            "tube_diameter": _number("Straight glass tube diameter", 7.0, maximum=10.0),
            "tube_length": _number("Tip-to-collar glass length", 105.0, maximum=125.0),
            "collar_diameter": _number("Connector collar diameter", 16.0, maximum=20.0),
            "collar_length": _number("Connector collar length", 13.0, maximum=18.0),
            "bulb_diameter": _number("Maximum rubber bulb diameter", 22.0, maximum=28.0),
            "bulb_length": _number("Rubber bulb length", 45.0, maximum=55.0),
        }, _generate_rubber_bulb_dropper),
        TemplateDefinition("stopper", "试管塞", "Tapered solid stopper for a test tube or bottle.", {
            "top_diameter": _number("Maximum top diameter", 22.0),
            "bottom_diameter": _number("Minimum insertion diameter", 17.0),
            "height": _number("Overall stopper height", 25.0),
        }, _generate_stopper),
        TemplateDefinition("test_tube_rack", "试管架", "Open 5 x 4 rack represented by rails, legs and twenty task slots.", {
            "width": _number("Overall rack width", 125.0),
            "depth": _number("Overall rack depth", 100.0),
            "height": _number("Overall rack height", 70.0),
            "hole_diameter": _number("Usable tube slot diameter", 18.0),
            "plate_thickness": _number("Top and bottom rail thickness", 4.0),
            "rail_width": _number("Perimeter and divider rail width", 7.0),
            "leg_width": _number("Square leg width", 8.0),
        }, _generate_test_tube_rack),
    ]
    return {item.template_id: item for item in templates}


TEMPLATES = _template_registry()


def template_catalog() -> dict:
    return {
        "schema_version": 1,
        "units": "millimetres",
        "templates": [TEMPLATES[key].catalog_dict() for key in sorted(TEMPLATES)],
    }


def generate_template(
    template_id: str,
    supplied_dimensions: Mapping[str, Any],
    resolution: MeshResolution,
) -> tuple[TemplateDefinition, Dict[str, Any], TemplateGeometry]:
    key = str(template_id).strip().lower()
    if key not in TEMPLATES:
        raise ValueError(
            "Unknown parametric template %r; choose one of: %s"
            % (template_id, ", ".join(sorted(TEMPLATES)))
        )
    definition = TEMPLATES[key]
    dimensions = _validate_dimensions(definition, supplied_dimensions)
    geometry = definition.generator(dimensions, resolution.validated())
    if geometry.mesh.vertex_count == 0 or geometry.mesh.face_count == 0:
        raise RuntimeError("Template %s generated an empty mesh" % key)
    return definition, dimensions, geometry
