from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from tag_localizer.single_tag_core import (
    PoseEstimate,
    estimate_tag_pose_from_corners,
    robust_average_pose,
    rotation_distance_rad,
)


class SingleTagCoreTest(unittest.TestCase):
    def test_ippe_recovers_synthetic_square_pose(self):
        camera = np.asarray(
            [[920.0, 0.0, 649.0], [0.0, 921.0, 357.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        distortion = np.zeros(5, dtype=np.float64)
        length = 0.060
        half = length / 2.0
        points = np.asarray(
            [(-half, half, 0.0), (half, half, 0.0), (half, -half, 0.0), (-half, -half, 0.0)],
            dtype=np.float64,
        )
        expected_rvec = np.asarray((0.2, -0.35, 0.1), dtype=np.float64)
        expected_tvec = np.asarray((0.31, -0.12, 0.78), dtype=np.float64)
        corners, _ = cv2.projectPoints(points, expected_rvec, expected_tvec, camera, distortion)

        estimate = estimate_tag_pose_from_corners(
            corners.reshape(4, 2), camera, distortion, tag_size_m=length
        )

        self.assertTrue(np.allclose(estimate.translation_m, expected_tvec, atol=1e-6))
        expected_rotation, _ = cv2.Rodrigues(expected_rvec)
        self.assertLess(rotation_distance_rad(estimate.rotation_matrix, expected_rotation), 1e-5)
        self.assertLess(estimate.reprojection_rms_px, 1e-5)

    def test_robust_average_rejects_one_large_outlier(self):
        identity = np.eye(3, dtype=np.float64)
        samples = [
            PoseEstimate(
                translation_m=np.asarray((0.35 + index * 1e-5, -0.14, 0.77)),
                rotation_matrix=identity,
                reprojection_rms_px=0.2,
            )
            for index in range(29)
        ]
        outlier_rotation, _ = cv2.Rodrigues(np.asarray((0.0, 0.0, math.radians(15.0))))
        samples.append(
            PoseEstimate(
                translation_m=np.asarray((0.45, -0.14, 0.77)),
                rotation_matrix=outlier_rotation,
                reprojection_rms_px=0.2,
            )
        )

        aggregate = robust_average_pose(samples)

        self.assertEqual(aggregate.inlier_count, 29)
        self.assertAlmostEqual(aggregate.translation_m[0], 0.35014, places=5)
        self.assertLess(aggregate.translation_rms_m, 0.001)
        self.assertLess(aggregate.rotation_rms_rad, math.radians(0.01))


if __name__ == "__main__":
    unittest.main()
