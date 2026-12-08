from __future__ import annotations

import unittest

import numpy as np

from open.tools.pivot_tcp_calibration import solve_pivot


class PivotTcpCalibrationTest(unittest.TestCase):
    def test_recovers_tcp_and_rejects_one_outlier(self):
        rng = np.random.default_rng(7)
        tcp = np.asarray((0.012, -0.008, 0.143), dtype=np.float64)
        pivot = np.asarray((0.48, -0.21, 0.36), dtype=np.float64)
        rotations = []
        translations = []
        for _ in range(20):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = rng.uniform(-0.8, 0.8)
            skew = np.asarray(
                [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
            )
            rotation = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
            rotations.append(rotation)
            translations.append(pivot - rotation @ tcp + rng.normal(scale=0.0002, size=3))
        translations[4] = translations[4] + np.asarray((0.03, -0.02, 0.01))

        result = solve_pivot(np.asarray(rotations), np.asarray(translations))

        self.assertTrue(np.allclose(result["tcp_translation_m"], tcp, atol=0.001))
        self.assertIn(4, result["outlier_indices"])
        self.assertLess(result["rms_error_m"], 0.001)
        self.assertEqual(result["rank"], 6)


if __name__ == "__main__":
    unittest.main()
