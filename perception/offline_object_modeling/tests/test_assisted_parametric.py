import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.offline_object_modeling.assisted_parametric import (
    _view_contours_mm,
    assisted_spec_example,
    build_assisted_parametric_model,
    infer_assisted_dimensions,
    load_assisted_session,
    prepare_assisted_session,
    update_assisted_view,
)


def _manifest(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "page_size": "test",
                "theme": "dark",
                "width_mm": 200.0,
                "height_mm": 200.0,
                "object_area": {
                    "x_mm": 0.0,
                    "y_mm": 0.0,
                    "width_mm": 200.0,
                    "height_mm": 200.0,
                },
                "tags": [],
            }
        ),
        encoding="utf-8",
    )


class AssistedParametricTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest("OpenCV unavailable") from exc

    def test_spec_example_recommends_three_manual_views_for_every_template(self):
        payload = assisted_spec_example(
            template_id="test_tube", mat_manifest="mat.json"
        )
        self.assertEqual(
            [view["role"] for view in payload["views"]],
            ["top", "front", "side"],
        )
        self.assertEqual(payload["capture_mode"], "manual_three_view")
        self.assertTrue(
            all("background_image" not in view for view in payload["views"])
        )

        handled = assisted_spec_example(
            template_id="handled_beaker", mat_manifest="mat.json"
        )
        self.assertEqual(
            [view["role"] for view in handled["views"]],
            ["top", "front", "side"],
        )

    def test_manual_capture_accepts_one_or_two_views(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "mat.json"
            _manifest(manifest)
            image_path = root / "view.png"
            cv2.imwrite(str(image_path), np.zeros((100, 100, 3), dtype=np.uint8))
            calibration = {
                "image_to_mat_homography": np.eye(3).tolist(),
                "reprojection_rms_mm": 0.1,
            }

            for roles in (["front"], ["front", "side"]):
                spec = {
                    "schema_version": 1,
                    "capture_mode": "manual_three_view",
                    "object_name": "partial_views",
                    "template": "test_tube",
                    "mat_manifest": str(manifest),
                    "views": [
                        {
                            "id": role,
                            "role": role,
                            "image": str(image_path),
                            "calibration": calibration,
                        }
                        for role in roles
                    ],
                }
                spec_path = root / ("spec_" + "_".join(roles) + ".json")
                spec_path.write_text(json.dumps(spec), encoding="utf-8")
                session = prepare_assisted_session(
                    spec_path=spec_path,
                    session_dir=root / ("session_" + "_".join(roles)),
                )
                self.assertEqual(
                    [view["role"] for view in session["views"]],
                    roles,
                )
                for role in roles:
                    update_assisted_view(
                        root / ("session_" + "_".join(roles)),
                        role,
                        annotations=[
                            {
                                "id": role + "_outer",
                                "role": "object_outer",
                                "points_px": [
                                    [40, 10],
                                    [60, 10],
                                    [60, 90],
                                    [40, 90],
                                ],
                            }
                        ],
                        approved=True,
                    )
                output_dir = root / ("model_" + "_".join(roles))
                report = build_assisted_parametric_model(
                    session_dir=root / ("session_" + "_".join(roles)),
                    output_dir=output_dir,
                    registration_points=50,
                )
                self.assertEqual(report["backend"], "assisted_parametric")
                self.assertTrue((output_dir / "object_mesh.ply").is_file())

    def test_prepare_review_and_build_test_tube(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "mat.json"
            _manifest(manifest)
            background = np.zeros((200, 200, 3), dtype=np.uint8)
            image = background.copy()
            cv2.rectangle(image, (40, 90), (160, 110), (235, 235, 235), -1)
            image_path = root / "profile.png"
            cv2.imwrite(str(image_path), image)
            image_to_mat = [
                [1.0, 0.0, -100.0],
                [0.0, 1.0, -100.0],
                [0.0, 0.0, 1.0],
            ]
            spec = {
                "schema_version": 1,
                "object_name": "synthetic_tube",
                "template": "test_tube",
                "mat_manifest": str(manifest),
                "views": [
                    {
                        "id": "profile",
                        "role": "axisymmetric_profile",
                        "image": str(image_path),
                        "calibration": {
                            "image_to_mat_homography": image_to_mat,
                            "reprojection_rms_mm": 0.1,
                        },
                    }
                ],
            }
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            session_dir = root / "session"
            session = prepare_assisted_session(
                spec_path=spec_path, session_dir=session_dir
            )
            self.assertEqual(session["annotation_mode"], "manual_only")
            self.assertEqual(session["views"][0]["annotations"], [])
            self.assertNotIn("candidates", session["views"][0])
            self.assertNotIn("proposal", session["views"][0])
            self.assertFalse(session["views"][0]["approved"])
            self.assertEqual(len(session["views"][0]["source_image_sha256"]), 64)
            self.assertFalse((session_dir / "previews").exists())

            update_assisted_view(
                session_dir,
                "profile",
                annotations=[
                    {
                        "id": "manual_outer",
                        "role": "object_outer",
                        "points_px": [
                            [40, 90],
                            [160, 90],
                            [160, 110],
                            [40, 110],
                        ],
                    }
                ],
                approved=True,
                review_notes="synthetic approval",
            )
            reviewed = load_assisted_session(session_dir)
            self.assertEqual(reviewed["status"], "annotation_complete")

            output_dir = root / "model"
            report = build_assisted_parametric_model(
                session_dir=session_dir,
                output_dir=output_dir,
                registration_points=200,
            )
            dimensions = report["dimensions_mm"]
            self.assertGreater(dimensions["height"], 110.0)
            self.assertLess(dimensions["height"], 130.0)
            self.assertGreater(dimensions["outer_diameter"], 18.0)
            self.assertLess(dimensions["outer_diameter"], 30.0)
            self.assertTrue((output_dir / "object_mesh.ply").is_file())
            self.assertEqual(report["backend"], "assisted_parametric")

    def test_three_view_rack_dimensions_are_template_independent_measurements(self):
        def rectangle(width, height):
            return [[0, 0], [width, 0], [width, height], [0, height]]

        session = {
            "template": "test_tube_rack",
            "views": [
                {
                    "id": "top",
                    "role": "top",
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(125, 100),
                        }
                    ],
                },
                {
                    "id": "front",
                    "role": "front",
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(125, 70),
                        }
                    ],
                },
                {
                    "id": "side",
                    "role": "side",
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(100, 70),
                        }
                    ],
                },
            ],
        }
        dimensions, measurement = infer_assisted_dimensions(session)
        self.assertEqual(dimensions["width"], 125.0)
        self.assertEqual(dimensions["depth"], 100.0)
        self.assertEqual(dimensions["height"], 70.0)
        self.assertEqual(measurement["defaulted_core_fields"], [])

    def test_axisymmetric_template_accepts_manual_top_front_side_views(self):
        def rectangle(width, height):
            return [[0, 0], [width, 0], [width, height], [0, height]]

        session = {
            "template": "test_tube",
            "views": [
                {
                    "id": "top",
                    "role": "top",
                    "view_order": 0,
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(15, 15),
                        }
                    ],
                },
                {
                    "id": "front",
                    "role": "front",
                    "view_order": 1,
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(15, 150),
                        }
                    ],
                },
                {
                    "id": "side",
                    "role": "side",
                    "view_order": 2,
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(15, 150),
                        }
                    ],
                },
            ],
        }
        dimensions, measurement = infer_assisted_dimensions(session)
        self.assertAlmostEqual(dimensions["outer_diameter"], 15.0, places=2)
        self.assertAlmostEqual(dimensions["height"], 150.0, places=2)
        self.assertEqual(measurement["defaulted_core_fields"], [])

    def test_side_view_perspective_uses_top_depth_when_object_touches_mat(self):
        def rectangle(width, height):
            return [[0, 0], [width, 0], [width, height], [0, height]]

        apparent_scale = 1000.0 / (1000.0 - 25.0)
        session = {
            "template": "test_tube_rack",
            "views": [
                {
                    "id": "top",
                    "role": "top",
                    "view_order": 0,
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(100, 50),
                        }
                    ],
                },
                {
                    "id": "front",
                    "role": "front",
                    "view_order": 1,
                    "perspective": {
                        "camera_distance_mm": 1000.0,
                        "object_touches_mat": True,
                    },
                    "image_to_mat_homography": np.eye(3).tolist(),
                    "annotations": [
                        {
                            "id": "outer",
                            "role": "object_outer",
                            "points_px": rectangle(
                                100 * apparent_scale, 70 * apparent_scale
                            ),
                        }
                    ],
                },
            ],
        }
        dimensions, measurement = infer_assisted_dimensions(session)
        self.assertAlmostEqual(dimensions["width"], 100.0, places=2)
        self.assertAlmostEqual(dimensions["depth"], 50.0, places=2)
        self.assertAlmostEqual(dimensions["height"], 70.0, places=2)
        front = next(
            item for item in measurement["views"] if item["view_id"] == "front"
        )
        self.assertTrue(front["perspective_correction"]["applied"])
        self.assertEqual(
            front["perspective_correction"]["object_plane_offset_mm"], 25.0
        )

    def test_camera_rays_recover_an_offset_silhouette_plane(self):
        focal = 800.0
        camera_distance = 1000.0
        object_offset = 50.0
        object_depth = camera_distance - object_offset
        physical = np.asarray(
            [[-50.0, -20.0], [50.0, -20.0], [50.0, 20.0], [-50.0, 20.0]]
        )
        pixels = np.column_stack(
            (
                focal * physical[:, 0] / object_depth + 320.0,
                focal * physical[:, 1] / object_depth + 240.0,
            )
        )
        view = {
            "id": "profile",
            "role": "axisymmetric_profile",
            "plane": "horizontal",
            "perspective": {"object_plane_offset_mm": object_offset},
            "camera_geometry": {
                "group_id": "synthetic",
                "camera_matrix": [
                    [focal, 0.0, 320.0],
                    [0.0, focal, 240.0],
                    [0.0, 0.0, 1.0],
                ],
                "distortion_coefficients": [0.0] * 5,
                "world_to_camera_rvec": [0.0, 0.0, 0.0],
                "world_to_camera_tvec_mm": [0.0, 0.0, camera_distance],
                "camera_center_mat_mm": [0.0, 0.0, -camera_distance],
                "pnp_reprojection_rms_px": 0.1,
            },
            "annotations": [
                {
                    "id": "outer",
                    "role": "object_outer",
                    "points_px": pixels.tolist(),
                }
            ],
        }
        contours, report = _view_contours_mm(
            view, {"_template": "test_tube", "outer_diameter": 100.0}
        )
        recovered = np.asarray(contours[0]["points_mm"])
        spans = np.ptp(recovered, axis=0)
        self.assertAlmostEqual(spans[0], 100.0, places=3)
        self.assertAlmostEqual(spans[1], 40.0, places=3)
        self.assertEqual(
            report["method"], "camera_ray_metric_plane_intersection"
        )

    def test_approved_view_requires_a_valid_contour(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "session.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "views": [
                            {
                                "id": "profile",
                                "image_size_px": [100, 100],
                                "annotations": [],
                                "approved": False,
                            }
                        ],
                        "review": {
                            "completed": False,
                            "approved_view_count": 0,
                            "total_view_count": 1,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "requires at least one contour"):
                update_assisted_view(
                    root, "profile", annotations=[], approved=True
                )


if __name__ == "__main__":
    unittest.main()
