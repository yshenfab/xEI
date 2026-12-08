import json
from pathlib import Path

import numpy as np

from perception.offline_object_modeling.cli import build_parser
from perception.offline_object_modeling.object_capture_pipeline import (
    poses_json_to_npz,
    read_obj_mesh,
    rewrite_textured_obj_to_match_mesh,
    transform_and_crop_textured_obj,
)
from perception.offline_object_modeling.mesh_utils import TriangleMesh


def test_object_capture_defaults_to_apple_mask_candidate():
    args = build_parser().parse_args(
        [
            "reconstruct-object-capture",
            "--mat-manifest",
            "mat.json",
            "--output-dir",
            "out",
        ]
    )

    assert args.object_masking == "auto"


def test_poses_json_to_npz(tmp_path: Path):
    records = []
    for index in range(3):
        pose = np.eye(4)
        pose[0, 3] = float(index)
        records.append(
            {
                "sample_id": index,
                "image_name": f"image_{index}.jpg",
                "camera_pose": pose.tolist(),
                "intrinsics": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
            }
        )
    source = tmp_path / "poses.json"
    source.write_text(json.dumps({"poses": records}), encoding="utf-8")
    destination = poses_json_to_npz(source, tmp_path / "poses.npz")

    with np.load(destination, allow_pickle=False) as data:
        assert data["image_names"].tolist() == [
            "image_0.jpg",
            "image_1.jpg",
            "image_2.jpg",
        ]
        assert data["intrinsics"].shape == (3, 3, 3)
        assert data["camera_poses"].shape == (3, 4, 4)
        assert data["camera_poses"][2, 0, 3] == 2.0


def test_transform_and_crop_textured_obj_preserves_texture_indices(tmp_path: Path):
    source_dir = tmp_path / "raw"
    source_dir.mkdir()
    source_obj = source_dir / "model.obj"
    source_obj.write_text(
        "\n".join(
            [
                "mtllib model.mtl",
                "v 0 0 0",
                "v 1 0 0",
                "v 0 1 0",
                "v 0 0 1",
                "v 1 0 1",
                "v 0 1 1",
                "vt 0 0",
                "vt 1 0",
                "vt 0 1",
                "vn 0 0 1",
                "usemtl material_0",
                "f 1/1/1 2/2/1 3/3/1",
                "f 4/1/1 5/2/1 6/3/1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (source_dir / "model.mtl").write_text("map_Kd texture.png\n", encoding="utf-8")
    (source_dir / "texture.png").write_bytes(b"texture")

    destination = transform_and_crop_textured_obj(
        source_obj=source_obj,
        destination_directory=tmp_path / "metric",
        scale=10.0,
        rotation=np.eye(3),
        translation=np.zeros(3),
        bounds={"x_min_mm": -1, "x_max_mm": 20, "y_min_mm": -1, "y_max_mm": 20},
        plane_exclusion_mm=2.0,
        z_abs_max_mm=20.0,
        max_face_area_mm2=100.0,
    )

    text = destination.read_text(encoding="utf-8")
    assert text.count("\nv ") == 3
    assert text.count("\nf ") == 1
    assert "f 1/1/1 2/2/1 3/3/1" in text
    assert (destination.parent / "model.mtl").is_file()
    assert (destination.parent / "texture.png").is_file()
    mesh = read_obj_mesh(destination)
    assert mesh.vertex_count == 3
    assert mesh.face_count == 1
    assert np.allclose(mesh.vertices[:, 2], 10.0)


def test_rewrite_textured_obj_matches_repaired_mesh_and_adds_normals(tmp_path: Path):
    source_obj = tmp_path / "object_textured.obj"
    source_obj.write_text(
        "\n".join(
            [
                "mtllib object.mtl",
                "v 0 0 0",
                "v 1 0 0",
                "v 0 1 0",
                "vt 0 0",
                "vt 1 0",
                "vt 0 1",
                "usemtl original",
                "f 1/1 2/2 3/3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "object.mtl").write_text(
        "newmtl original\nKd 1 1 1\n", encoding="utf-8"
    )
    repaired = TriangleMesh(
        vertices=np.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
        ),
        faces=np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
    )

    report = rewrite_textured_obj_to_match_mesh(source_obj, repaired)
    text = source_obj.read_text(encoding="utf-8")
    parsed = read_obj_mesh(source_obj)

    assert parsed.vertex_count == repaired.vertex_count
    assert parsed.face_count == repaired.face_count
    assert text.count("\nvn ") == repaired.vertex_count
    assert "f 1/1/1 2/2/2 3/3/3" in text
    assert "usemtl __modeling_base_cap__" in text
    assert report["textured_faces"] == 1
    assert report["generated_untextured_faces"] == 1
    assert "newmtl __modeling_base_cap__" in (tmp_path / "object.mtl").read_text(
        encoding="utf-8"
    )
