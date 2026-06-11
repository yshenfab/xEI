from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from tag_localizer import (
    RigidTransform,
    TagObservation,
    TableLocalizer,
    TableLocalizerConfig,
    TransformError,
    estimate_reference_to_table,
)


class TableLocalizerTest(unittest.TestCase):
    def test_estimates_reference_to_table_from_tag_chain(self):
        reference_to_camera = RigidTransform.from_xyz_rpy(
            parent_frame="robot_base",
            child_frame="camera",
            xyz=(1.0, 0.0, 0.0),
        )
        camera_to_tag = RigidTransform.from_xyz_rpy(
            parent_frame="camera",
            child_frame="tag_0",
            xyz=(0.0, 2.0, 0.0),
        )
        tag_to_table = RigidTransform.from_xyz_rpy(
            parent_frame="tag_0",
            child_frame="table_frame",
            xyz=(0.0, 0.0, 3.0),
        )

        table = estimate_reference_to_table(
            reference_to_camera=reference_to_camera,
            camera_to_tag=camera_to_tag,
            tag_to_table=tag_to_table,
        )

        self.assertEqual(table.parent_frame, "robot_base")
        self.assertEqual(table.child_frame, "table_frame")
        self.assertAlmostEqual(table.translation[0], 1.0)
        self.assertAlmostEqual(table.translation[1], 2.0)
        self.assertAlmostEqual(table.translation[2], 3.0)

    def test_transform_composition_applies_parent_rotation(self):
        reference_to_camera = RigidTransform.from_xyz_rpy(
            parent_frame="robot_base",
            child_frame="camera",
            rpy=(0.0, 0.0, math.pi / 2.0),
        )
        camera_to_tag = RigidTransform.from_xyz_rpy(
            parent_frame="camera",
            child_frame="tag_0",
            xyz=(1.0, 0.0, 0.0),
        )

        reference_to_tag = reference_to_camera.compose(camera_to_tag)

        self.assertAlmostEqual(reference_to_tag.translation[0], 0.0, places=7)
        self.assertAlmostEqual(reference_to_tag.translation[1], 1.0, places=7)
        self.assertAlmostEqual(reference_to_tag.translation[2], 0.0, places=7)

    def test_inverse_round_trips_to_identity(self):
        transform = RigidTransform.from_xyz_rpy(
            parent_frame="a",
            child_frame="b",
            xyz=(0.2, -0.3, 0.4),
            rpy=(0.1, -0.2, 0.3),
        )

        identity = transform.compose(transform.inverse())

        self.assertEqual(identity.parent_frame, "a")
        self.assertEqual(identity.child_frame, "a")
        self.assertAlmostEqual(identity.translation[0], 0.0, places=7)
        self.assertAlmostEqual(identity.translation[1], 0.0, places=7)
        self.assertAlmostEqual(identity.translation[2], 0.0, places=7)

    def test_rejects_mismatched_transform_chain(self):
        with self.assertRaises(TransformError):
            RigidTransform.identity("camera").compose(
                RigidTransform.from_xyz_rpy(parent_frame="tag", child_frame="table")
            )

    def test_table_localizer_uses_configured_tag_to_table_offset(self):
        config = TableLocalizerConfig.from_dict(
            {
                "reference_frame": "robot_base",
                "camera_frame": "camera",
                "table_frame": "table_frame",
                "tags": [
                    {
                        "id": 7,
                        "frame_id": "tag_7",
                        "tag_to_table": {"xyz": [0.5, 0.0, 0.0]},
                    }
                ],
            }
        )
        localizer = TableLocalizer(config)

        table = localizer.estimate(
            reference_to_camera=RigidTransform.from_xyz_rpy(
                parent_frame="robot_base",
                child_frame="camera",
            ),
            observation=TagObservation(
                tag_id=7,
                camera_to_tag=RigidTransform.from_xyz_rpy(
                    parent_frame="camera",
                    child_frame="tag_7",
                    xyz=(0.1, 0.2, 0.3),
                ),
            ),
        )

        self.assertAlmostEqual(table.translation[0], 0.6)
        self.assertAlmostEqual(table.translation[1], 0.2)
        self.assertAlmostEqual(table.translation[2], 0.3)

    def test_example_config_loads(self):
        config_path = Path(__file__).resolve().parents[1] / "config" / "table_tag.example.json"
        config = TableLocalizerConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))

        self.assertEqual(config.reference_frame, "robot_base")
        self.assertEqual(config.camera_frame, "camera_color_optical_frame")
        self.assertEqual(config.tags[0].tag_id, 0)
        self.assertAlmostEqual(config.tags[0].size_m, 0.08)


if __name__ == "__main__":
    unittest.main()
