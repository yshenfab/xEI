import json
from pathlib import Path

import numpy as np
import pytest

from perception.offline_object_modeling.cli import build_parser
from perception.offline_object_modeling.mesh_utils import (
    mesh_quality_summary,
    read_mesh_ply,
)
from perception.offline_object_modeling.parametric_geometry import MeshResolution
from perception.offline_object_modeling.parametric_pipeline import (
    _boundary_loop_count,
    generate_parametric_model,
)
from perception.offline_object_modeling.parametric_templates import (
    TEMPLATES,
    generate_template,
)


def test_every_catalog_template_generates_valid_expected_topology():
    resolution = MeshResolution(
        radial_segments=24,
        profile_samples=3,
        curve_samples=12,
        sweep_segments=12,
    )

    assert len(TEMPLATES) >= 18
    for template_id, definition in TEMPLATES.items():
        dimensions = definition.example_spec()["dimensions_mm"]
        _definition, validated, generated = generate_template(
            template_id, dimensions, resolution
        )
        quality = mesh_quality_summary(generated.mesh)
        boundary_loops, malformed_boundary_vertices = _boundary_loop_count(
            generated.mesh
        )

        assert validated
        assert quality["degenerate_faces"] == 0, template_id
        assert quality["nonmanifold_edges"] == 0, template_id
        assert quality["connected_components"] == generated.expected_components, template_id
        assert boundary_loops == generated.expected_opening_loops, template_id
        assert malformed_boundary_vertices == 0, template_id
        assert generated.mesh.bbox_min[2] >= -1e-5, template_id


def test_handled_beaker_pipeline_outputs_canonical_mm_assets(tmp_path: Path):
    spec = {
        "schema_version": 1,
        "object_name": "handled_beaker_500ml",
        "template": "handled_beaker",
        "dimensions_mm": {
            "outer_diameter": 85.0,
            "height": 110.0,
            "spout_depth": 7.0,
            "handle_lower_z": 28.0,
            "handle_upper_z": 92.0,
            "handle_projection": 42.0,
            "handle_width": 10.0,
            "handle_depth": 8.0,
        },
        "mesh_resolution": {
            "radial_segments": 48,
            "profile_samples": 4,
            "curve_samples": 24,
            "sweep_segments": 16,
        },
        "task_geometry": {"interior": {"max_fill_height_mm": 95.0}},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    output_dir = tmp_path / "model"

    report = generate_parametric_model(
        spec_path=spec_path,
        output_dir=output_dir,
        registration_points=512,
    )

    expected_files = {
        "object_mesh.ply",
        "object_collision.ply",
        "object_registration.ply",
        "object_clean.ply",
        "object_frame.json",
        "object.json",
        "report.json",
    }
    assert expected_files.issubset(path.name for path in output_dir.iterdir())
    assert report["quality"]["status"] == "pass"
    assert report["quality"]["automatic_install_allowed"] is True

    mesh = read_mesh_ply(output_dir / "object_mesh.ply")
    collision = read_mesh_ply(output_dir / "object_collision.ply")
    assert mesh.bbox_min[2] == pytest.approx(0.0, abs=1e-4)
    assert mesh.bbox_max[2] == pytest.approx(110.0, abs=1e-4)
    assert mesh.bbox_min[0] < -75.0  # Handle projects opposite the +X spout.
    assert collision.face_count < mesh.face_count

    frame = json.loads((output_dir / "object_frame.json").read_text(encoding="utf-8"))
    assert frame["mesh_units"] == "millimetres"
    assert np.allclose(frame["T_foundationpose_from_mesh"], np.eye(4))
    metadata = json.loads((output_dir / "object.json").read_text(encoding="utf-8"))
    assert metadata["units"] == "millimetres"
    assert metadata["task_geometry"]["interior"]["max_fill_height_mm"] == 95.0
    assert metadata["task_geometry"]["interior"]["max_insertion_depth_mm"] > 0.0
    assert metadata["task_geometry"]["handle"]["grasp_center_mm"][0] < 0.0


def test_dimension_validation_reports_missing_and_unknown_fields():
    resolution = MeshResolution(radial_segments=24)
    with pytest.raises(ValueError, match="Missing required dimensions"):
        generate_template("beaker", {"height": 100.0}, resolution)
    with pytest.raises(ValueError, match="Unknown dimensions"):
        generate_template(
            "beaker",
            {"outer_diameter": 80.0, "height": 100.0, "capacity": 500.0},
            resolution,
        )
    with pytest.raises(ValueError, match="opening has no usable radius"):
        generate_template(
            "test_tube",
            {"outer_diameter": 18.0, "height": 100.0, "wall_thickness": 10.0},
            resolution,
        )


def test_cli_exposes_only_the_two_supported_modeling_backends():
    parser = build_parser()
    command_action = next(action for action in parser._actions if action.dest == "command")
    check_args = parser.parse_args(["check", "--backend", "parametric"])
    assisted_args = parser.parse_args(
        [
            "prepare-assisted-parametric",
            "--spec",
            "capture.json",
            "--session-dir",
            "review",
        ]
    )

    assert set(command_action.choices) == {
        "create-assisted-spec",
        "prepare-assisted-parametric",
        "calibrate-assisted-camera",
        "review-assisted-parametric",
        "build-assisted-parametric",
        "list-parametric-templates",
        "reconstruct-object-capture",
        "check",
        "install",
    }
    assert check_args.backend == "parametric"
    assert assisted_args.session_dir == "review"
