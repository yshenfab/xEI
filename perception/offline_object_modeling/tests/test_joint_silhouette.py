import unittest

import numpy as np

from perception.offline_object_modeling.joint_silhouette import (
    _Observation,
    _boundary_and_distance,
    _render_mask,
    fit_joint_silhouettes,
)
from perception.offline_object_modeling.parametric_geometry import MeshResolution
from perception.offline_object_modeling.parametric_templates import generate_template


class JointSilhouetteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest("OpenCV unavailable") from exc

    def _geometry(self):
        return {
            "group_id": "synthetic",
            "status": "estimated_multiframe",
            "camera_matrix": [
                [700.0, 0.0, 320.0],
                [0.0, 700.0, 240.0],
                [0.0, 0.0, 1.0],
            ],
            "distortion_coefficients": [0.0] * 5,
            "image_size_px": [640, 480],
            "world_to_camera_rvec": [0.0, 0.0, 0.0],
            "world_to_camera_tvec_mm": [0.0, 0.0, 500.0],
            "camera_center_mat_mm": [0.0, 0.0, -500.0],
            "mat_floor_y_mm": 100.0,
            "pnp_reprojection_rms_px": 0.1,
        }

    def _render_contour(self, mesh, role, pose):
        import cv2

        blank = np.zeros((480, 640), dtype=np.uint8)
        boundary, distance = _boundary_and_distance(blank)
        observation = _Observation(
            view_id=role,
            role=role,
            plane="horizontal",
            camera_geometry=self._geometry(),
            image_shape=blank.shape,
            scale=1.0,
            observed_mask=blank,
            observed_boundary=boundary,
            observed_distance=distance,
            bbox_diagonal_px=100.0,
            pose=dict(pose),
            pose_initial=dict(pose),
        )
        mask = _render_mask(mesh, observation, pose)
        contours, _hierarchy = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
        return contour.astype(float).tolist()

    def test_shared_dimensions_fit_independent_top_and_profile_poses(self):
        truth = {
            "outer_diameter": 15.0,
            "height": 150.0,
            "wall_thickness": 1.0,
        }
        _definition, _values, geometry = generate_template(
            "test_tube",
            truth,
            MeshResolution(
                radial_segments=24,
                profile_samples=2,
                curve_samples=12,
                sweep_segments=12,
            ),
        )
        profile = self._render_contour(
            geometry.mesh,
            "axisymmetric_profile",
            {
                "x_mm": -20.0,
                "y_mm": 5.0,
                "yaw_deg": 18.0,
                "camera_side": -1.0,
            },
        )
        top = self._render_contour(
            geometry.mesh,
            "top",
            {
                "x_mm": 25.0,
                "y_mm": -10.0,
                "yaw_deg": 0.0,
                "camera_side": -1.0,
            },
        )
        session = {
            "template": "test_tube",
            "views": [
                {
                    "id": "profile",
                    "role": "axisymmetric_profile",
                    "plane": "horizontal",
                    "image_size_px": [640, 480],
                    "camera_geometry": self._geometry(),
                    "annotations": [
                        {
                            "id": "profile_outer",
                            "role": "object_outer",
                            "points_px": profile,
                        }
                    ],
                },
                {
                    "id": "top",
                    "role": "top",
                    "plane": "horizontal",
                    "image_size_px": [640, 480],
                    "camera_geometry": self._geometry(),
                    "annotations": [
                        {
                            "id": "top_outer",
                            "role": "object_outer",
                            "points_px": top,
                        }
                    ],
                },
            ],
        }
        initial = {
            "outer_diameter": 16.5,
            "height": 158.0,
            "wall_thickness": 1.0,
        }
        fitted, report = fit_joint_silhouettes(
            session, initial, fit_image_size=640, optimizer_passes=7
        )
        self.assertEqual(report["status"], "success")
        self.assertGreater(report["median_silhouette_iou"], 0.85)
        self.assertAlmostEqual(fitted["outer_diameter"], 15.0, delta=1.0)
        self.assertAlmostEqual(fitted["height"], 150.0, delta=5.0)
        profile_pose = report["views"][0]["independent_object_pose"]
        top_pose = report["views"][1]["independent_object_pose"]
        self.assertGreater(abs(profile_pose["x_mm"] - top_pose["x_mm"]), 20.0)


if __name__ == "__main__":
    unittest.main()
