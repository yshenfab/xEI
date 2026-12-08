import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.offline_object_modeling.mat_alignment import (
    _cam2world_pose_from_pnp,
    _complete_orbit_camera_poses,
    _robust_similarity,
    _sample_points3d,
    _select_unique_mat_markers,
    crop_to_object_area,
    load_mat_manifest,
)
from perception.offline_object_modeling.ply_utils import PointCloud


class MatAlignmentTest(unittest.TestCase):
    def _write_manifest(self, directory):
        path = Path(directory) / "mat_manifest.json"
        data = {
            "page_size": "A4",
            "theme": "dark",
            "width_mm": 297.0,
            "height_mm": 210.0,
            "object_area": {"x_mm": 83.5, "y_mm": 60.0, "width_mm": 130.0, "height_mm": 90.0},
            "tags": [
                {
                    "id": 0,
                    "family": "tag36h11",
                    "marker_x_mm": 20.0,
                    "marker_y_mm": 20.0,
                    "marker_size_mm": 30.0,
                    "center_x_mm": 35.0,
                    "center_y_mm": 35.0,
                }
            ],
        }
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_manifest_origin_is_object_area_center(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = load_mat_manifest(self._write_manifest(tmp))

        self.assertAlmostEqual(manifest.origin_x_mm, 148.5)
        self.assertAlmostEqual(manifest.origin_y_mm, 105.0)
        self.assertEqual(manifest.tags[0].tag_id, 0)

    def test_duplicate_tag_ids_select_one_coherent_central_mat(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_manifest(tmp)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["tags"].append(
                {
                    "id": 1,
                    "family": "tag36h11",
                    "marker_x_mm": 247.0,
                    "marker_y_mm": 20.0,
                    "marker_size_mm": 30.0,
                    "center_x_mm": 262.0,
                    "center_y_mm": 35.0,
                }
            )
            path.write_text(json.dumps(data), encoding="utf-8")
            manifest = load_mat_manifest(path)

        tag_by_id = {tag.tag_id: tag for tag in manifest.tags}
        object_corners = [
            np.array(
                [
                    [tag.marker_x_mm - manifest.origin_x_mm, tag.marker_y_mm - manifest.origin_y_mm],
                    [tag.marker_x_mm - manifest.origin_x_mm + tag.marker_size_mm, tag.marker_y_mm - manifest.origin_y_mm],
                    [tag.marker_x_mm - manifest.origin_x_mm + tag.marker_size_mm, tag.marker_y_mm - manifest.origin_y_mm + tag.marker_size_mm],
                    [tag.marker_x_mm - manifest.origin_x_mm, tag.marker_y_mm - manifest.origin_y_mm + tag.marker_size_mm],
                ],
                dtype=np.float64,
            )
            for tag in manifest.tags
        ]
        primary_h = np.array([[3.0, 0.1, 960.0], [0.0, 3.0, 540.0], [0.0, 0.0, 1.0]])
        secondary_h = np.array([[1.0, 0.0, 1650.0], [0.0, 1.0, 900.0], [0.0, 0.0, 1.0]])

        def project(points, homography):
            return cv2.perspectiveTransform(points.reshape(1, -1, 2), homography).reshape(1, 4, 2)

        corners = [
            project(object_corners[0], secondary_h),
            project(object_corners[0], primary_h),
            project(object_corners[1], secondary_h),
            project(object_corners[1], primary_h),
        ]
        ids = np.array([[0], [0], [1], [1]], dtype=np.int32)

        selected = _select_unique_mat_markers(
            corners, ids, tag_by_id, manifest, (1080, 1920), cv2
        )

        self.assertEqual([marker_id for _corners, marker_id in selected], [0, 1])
        np.testing.assert_allclose(selected[0][0], corners[1], atol=1e-5)
        np.testing.assert_allclose(selected[1][0], corners[3], atol=1e-5)

    def test_crop_to_object_area_uses_manifest_bounds_and_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = load_mat_manifest(self._write_manifest(tmp))
        cloud = PointCloud(
            points=np.array(
                [
                    [0.0, 0.0, 10.0],
                    [70.0, 0.0, 10.0],
                    [0.0, 40.0, 10.0],
                    [90.0, 70.0, 10.0],
                ],
                dtype=np.float32,
            )
        )

        cropped, bounds = crop_to_object_area(cloud, manifest, margin_mm=0.0)

        self.assertEqual(cropped.count, 2)
        self.assertEqual(bounds["x_min_mm"], -65.0)
        self.assertEqual(bounds["x_max_mm"], 65.0)
        self.assertEqual(bounds["y_min_mm"], -45.0)
        self.assertEqual(bounds["y_max_mm"], 45.0)

    def test_sample_points3d_bilinearly_samples_prediction_map(self):
        points = np.array(
            [
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                [[0.0, 2.0, 0.0], [2.0, 2.0, 4.0]],
            ],
            dtype=np.float64,
        )
        sampled = _sample_points3d(points, np.array([[0.5, 0.5]]))
        np.testing.assert_allclose(sampled, [[1.0, 1.0, 1.0]])

    def test_pnp_pose_is_converted_to_metric_cam_to_world(self):
        import cv2

        pose = _cam2world_pose_from_pnp(
            np.zeros(3, dtype=np.float64),
            np.array([0.0, 0.0, 1000.0], dtype=np.float64),
            cv2,
        )
        np.testing.assert_allclose(pose[:3, :3], np.eye(3))
        np.testing.assert_allclose(pose[:3, 3], [0.0, 0.0, -1.0])

    def test_missing_orbit_pose_is_interpolated_around_mat_center(self):
        left = np.eye(4, dtype=np.float64)
        left[:3, 3] = [1.0, 0.0, -2.0]
        right = np.eye(4, dtype=np.float64)
        right[:3, 3] = [0.0, 1.0, -2.0]
        poses, sources = _complete_orbit_camera_poses(
            ["left.jpg", "middle.jpg", "right.jpg"],
            {"left.jpg": left, "right.jpg": right},
        )
        expected = np.sqrt(0.5)
        np.testing.assert_allclose(
            poses["middle.jpg"][:3, 3], [expected, expected, -2.0]
        )
        self.assertEqual(sources["middle.jpg"], "orbit_interpolation")

    def test_weighted_robust_similarity_downweights_bad_camera_pose(self):
        source = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.5],
                [-1.0, 0.5, 0.2],
            ],
            dtype=np.float64,
        )
        target = 100.0 * source + np.array([10.0, -20.0, 30.0])
        target[-1] += np.array([80.0, -50.0, 40.0])
        weights = np.ones(len(source), dtype=np.float64)
        weights[-1] = 0.01

        scale, rotation, translation, residuals, inliers = _robust_similarity(
            source,
            target,
            min_pairs=4,
            residual_floor_mm=5.0,
            weights=weights,
        )

        self.assertAlmostEqual(scale, 100.0, places=4)
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(translation, [10.0, -20.0, 30.0], atol=1e-4)
        self.assertFalse(bool(inliers[-1]))
        self.assertGreater(residuals[-1], 50.0)


if __name__ == "__main__":
    unittest.main()
