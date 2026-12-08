import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.offline_object_modeling.ply_utils import (
    PointCloud,
    read_ply,
    summarize_cloud,
    write_ply,
)


class PlyUtilsTest(unittest.TestCase):
    def test_ascii_ply_round_trip_preserves_points_and_colors(self):
        points = np.array([[0.0, 0.0, 0.0], [1.5, 2.0, 3.0]], dtype=np.float32)
        colors = np.array([[10, 20, 30], [200, 210, 220]], dtype=np.uint8)
        cloud = PointCloud(points=points, colors=colors)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.ply"
            write_ply(path, cloud)
            loaded = read_ply(path)

        self.assertEqual(loaded.count, 2)
        np.testing.assert_allclose(loaded.points, points, atol=1e-6)
        np.testing.assert_array_equal(loaded.colors, colors)

    def test_summarize_cloud_reports_bbox(self):
        cloud = PointCloud(points=np.array([[1, 2, 3], [4, 6, 9]], dtype=np.float32))

        summary = summarize_cloud(cloud)

        self.assertEqual(summary["points"], 2)
        self.assertEqual(summary["bbox_size"], [3.0, 4.0, 6.0])


if __name__ == "__main__":
    unittest.main()
