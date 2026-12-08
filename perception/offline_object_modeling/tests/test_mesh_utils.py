import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.offline_object_modeling.mesh_utils import (
    TriangleMesh,
    crop_mesh_to_bounds,
    foundationpose_frame_from_mat,
    largest_connected_component,
    mesh_quality_summary,
    read_mesh_ply,
    repair_mat_base_holes,
    sample_mesh_surface,
    summarize_mesh,
    transform_mesh,
    write_mesh_ply,
)


class MeshUtilsTest(unittest.TestCase):
    def test_ascii_mesh_round_trip_preserves_vertices_faces_and_colors(self):
        mesh = TriangleMesh(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            colors=np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8),
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.ply"
            write_mesh_ply(path, mesh)
            loaded = read_mesh_ply(path)

        self.assertEqual(loaded.vertex_count, 3)
        self.assertEqual(loaded.face_count, 1)
        np.testing.assert_allclose(loaded.vertices, mesh.vertices, atol=1e-6)
        np.testing.assert_array_equal(loaded.faces, mesh.faces)
        np.testing.assert_array_equal(loaded.colors, mesh.colors)

    def test_crop_mesh_to_bounds_reindexes_kept_faces(self):
        mesh = TriangleMesh(
            vertices=np.array(
                [
                    [0, 0, 1],
                    [1, 0, 1],
                    [0, 1, 1],
                    [10, 10, 1],
                    [11, 10, 1],
                    [10, 11, 1],
                ],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        )

        cropped = crop_mesh_to_bounds(
            mesh,
            {"x_min_mm": -1, "x_max_mm": 2, "y_min_mm": -1, "y_max_mm": 2},
            plane_exclusion_mm=0.5,
        )

        self.assertEqual(cropped.vertex_count, 3)
        self.assertEqual(cropped.face_count, 1)
        np.testing.assert_array_equal(cropped.faces, np.array([[0, 1, 2]], dtype=np.int32))

    def test_transform_mesh_reports_scaled_bbox(self):
        mesh = TriangleMesh(
            vertices=np.array([[0, 0, 0], [1, 2, 3], [0, 1, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
        )

        transformed = transform_mesh(mesh, scale=10.0, rotation=np.eye(3), translation=np.array([1, 2, 3]))
        summary = summarize_mesh(transformed)

        self.assertEqual(summary["vertices"], 3)
        self.assertEqual(summary["faces"], 1)
        self.assertEqual(summary["bbox_size"], [10.0, 20.0, 30.0])

    def test_quality_and_sampling_use_largest_connected_component(self):
        mesh = TriangleMesh(
            vertices=np.array(
                [
                    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                    [10, 0, 0], [11, 0, 0], [10, 1, 0],
                ],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]], dtype=np.int32),
        )

        quality = mesh_quality_summary(mesh)
        largest = largest_connected_component(mesh)
        points, normals = sample_mesh_surface(largest, count=100, seed=7)

        self.assertEqual(quality["connected_components"], 2)
        self.assertAlmostEqual(quality["largest_component_face_ratio"], 2.0 / 3.0)
        self.assertEqual(largest.face_count, 2)
        self.assertEqual(points.shape, (100, 3))
        self.assertEqual(normals.shape, (100, 3))
        np.testing.assert_allclose(points[:, 2], 0.0)

    def test_repair_mat_base_holes_fills_only_near_mat_loop(self):
        vertices = np.array(
            [
                [-5, -5, -2], [5, -5, -2], [5, 5, -2], [-5, 5, -2],
                [-5, -5, -12], [5, -5, -12], [5, 5, -12], [-5, 5, -12],
                [20, 0, -30], [24, 0, -30], [22, 4, -30],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4],
                [1, 2, 6], [1, 6, 5],
                [2, 3, 7], [2, 7, 6],
                [3, 0, 4], [3, 4, 7],
                [8, 9, 10],
            ],
            dtype=np.int32,
        )

        repaired, report = repair_mat_base_holes(
            TriangleMesh(vertices=vertices, faces=faces),
            plane_exclusion_mm=2.0,
        )

        self.assertEqual(report["filled_loop_count"], 1)
        self.assertEqual(report["preserved_loop_count"], 1)
        self.assertEqual(report["faces_added"], 2)
        self.assertEqual(mesh_quality_summary(repaired)["boundary_edges"], 3)
        actions = {item["action"] for item in report["boundary_loops"]}
        self.assertEqual(actions, {"filled", "preserved"})

    def test_foundationpose_frame_is_right_handed_and_uses_base_center(self):
        mesh = TriangleMesh(
            vertices=np.array(
                [[5, 7, -2], [15, 7, -2], [15, 17, -2], [5, 17, -2], [10, 12, -20]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32),
        )
        report = {
            "object_side_sign": -1,
            "boundary_loops": [
                {
                    "action": "filled",
                    "projected_area_mm2": 100.0,
                    "center_mesh_mm": [10.0, 12.0, -2.0],
                }
            ],
        }

        frame = foundationpose_frame_from_mat(mesh, report)
        transform = np.asarray(frame["T_foundationpose_from_mesh"])

        self.assertAlmostEqual(float(np.linalg.det(transform[:3, :3])), 1.0)
        np.testing.assert_allclose(
            transform @ np.array([10.0, 12.0, -2.0, 1.0]),
            [0.0, 0.0, 0.0, 1.0],
        )
        transformed_top = transform @ np.array([10.0, 12.0, -20.0, 1.0])
        self.assertGreater(transformed_top[2], 0.0)


if __name__ == "__main__":
    unittest.main()
