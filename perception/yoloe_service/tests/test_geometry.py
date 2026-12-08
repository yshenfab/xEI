import unittest

import numpy as np

from perception.yoloe_service.geometry import geometry_check, mask_iou


class GeometryTest(unittest.TestCase):
    def test_registered_object_size_passes_and_large_surface_fails(self):
        depth = np.full((480, 640), 0.55, dtype=np.float32)
        expected = np.asarray([0.0276, 0.0276, 0.1141])
        bottle = np.zeros_like(depth, dtype=bool)
        bottle[158:257, 362:396] = True
        surface = np.zeros_like(depth, dtype=bool)
        surface[169:347, 210:557] = True
        self.assertTrue(geometry_check(bottle, depth, 613.0, expected)["valid"])
        self.assertFalse(geometry_check(surface, depth, 613.0, expected)["valid"])

    def test_mask_iou(self):
        left = np.asarray([[True, True], [False, False]])
        right = np.asarray([[True, False], [True, False]])
        self.assertAlmostEqual(mask_iou(left, right), 1.0 / 3.0)
