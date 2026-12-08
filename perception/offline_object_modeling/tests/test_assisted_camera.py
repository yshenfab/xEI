import unittest

import numpy as np

from perception.offline_object_modeling.assisted_camera import (
    camera_matrix_from_35mm,
    focal_pixels_from_35mm,
)


class AssistedCameraTest(unittest.TestCase):
    def test_35mm_diagonal_field_of_view_to_pixel_intrinsics(self):
        focal = focal_pixels_from_35mm((5712, 4284), 24.0)
        self.assertAlmostEqual(focal, 3960.5594, places=3)
        camera = camera_matrix_from_35mm((5712, 4284), 24.0)
        np.testing.assert_allclose(
            camera,
            np.asarray(
                [
                    [focal, 0.0, 2855.5],
                    [0.0, focal, 2141.5],
                    [0.0, 0.0, 1.0],
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
