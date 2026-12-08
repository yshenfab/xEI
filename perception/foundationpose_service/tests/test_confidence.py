from __future__ import annotations

import unittest

import numpy as np

from foundationpose_service.confidence import (
    combine_confidence,
    geometric_quality,
    temporal_quality,
)


class FoundationPoseConfidenceTest(unittest.TestCase):
    def test_combines_detection_and_pose_fit_without_using_native_rank_score(self):
        result = combine_confidence(
            0.8,
            {"silhouette_iou": 0.9, "depth_score": 0.8},
            {"score": 1.0, "translation_score": 1.0, "orientation_score": 1.0},
            {
                "silhouette_weight": 0.5,
                "depth_weight": 0.3,
                "temporal_weight": 0.2,
                "accept_threshold": 0.7,
            },
        )

        self.assertAlmostEqual(result["pose_fit_confidence"], 0.89)
        self.assertAlmostEqual(result["confidence"], 0.712)
        self.assertTrue(result["quality_accepted"])
        self.assertEqual(result["confidence_kind"], "heuristic_not_calibrated")

    def test_invalid_detector_geometry_is_a_hard_gate(self):
        result = combine_confidence(
            1.0,
            {"silhouette_iou": 1.0, "depth_score": 1.0},
            {"score": 1.0, "translation_score": 1.0, "orientation_score": 1.0},
            {"accept_threshold": 0.7},
            geometry_valid=False,
        )

        self.assertEqual(result["confidence"], 0.0)
        self.assertFalse(result["quality_accepted"])

    def test_transparent_object_depth_can_be_disabled(self):
        result = combine_confidence(
            1.0,
            {"silhouette_iou": 0.9, "depth_score": 0.0},
            {"score": None, "translation_score": None, "orientation_score": None},
            {"silhouette_weight": 0.5, "depth_weight": 0.3},
            depth_reliability=0.0,
        )

        self.assertAlmostEqual(result["pose_fit_confidence"], 0.9)

    def test_temporal_quality_reports_translation_and_rotation_separately(self):
        first = np.eye(4)
        second = np.eye(4)
        second[0, 3] = 0.003
        angle = np.radians(15.0)
        second[:3, :3] = [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
        result = temporal_quality(
            first,
            second,
            0.06,
            {
                "temporal_translation_floor_m": 0.003,
                "temporal_translation_fraction_of_diameter": 0.05,
                "temporal_rotation_tolerance_deg": 15.0,
            },
        )

        self.assertTrue(result["available"])
        self.assertAlmostEqual(result["translation_delta_m"], 0.003)
        self.assertAlmostEqual(result["rotation_delta_deg"], 15.0)
        self.assertAlmostEqual(result["translation_score"], np.exp(-0.5))
        self.assertAlmostEqual(result["orientation_score"], np.exp(-0.5))

    def test_projected_mesh_quality_rewards_matching_mask_and_depth(self):
        vertices = np.array(
            [
                [-0.01, -0.01, 0.0],
                [0.01, -0.01, 0.0],
                [0.01, 0.01, 0.0],
                [-0.01, 0.01, 0.0],
            ]
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        pose = np.eye(4)
        pose[2, 3] = 1.0
        K = np.array([[100.0, 0.0, 5.0], [0.0, 100.0, 5.0], [0.0, 0.0, 1.0]])
        mask = np.zeros((11, 11), dtype=bool)
        mask[4:8, 4:8] = True
        depth = np.ones((11, 11), dtype=np.float32)

        result = geometric_quality(vertices, faces, pose, K, mask, depth, 0.03, {})

        self.assertGreater(result["silhouette_iou"], 0.4)
        self.assertGreater(result["depth_score"], 0.95)
        self.assertAlmostEqual(result["depth_median_abs_error_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
