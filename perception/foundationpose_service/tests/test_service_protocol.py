from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from foundationpose_service.runner import MockFoundationPoseRunner
from foundationpose_service.schemas import EstimateRequest


def _array_payload(array) -> dict:
    import base64
    import io
    import zlib

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return {
        "encoding": "npy.zlib.base64",
        "shape": list(np.asarray(array).shape),
        "dtype": str(np.asarray(array).dtype),
        "data": base64.b64encode(zlib.compress(buffer.getvalue())).decode("ascii"),
    }


class ServiceProtocolTest(unittest.TestCase):
    def test_estimate_request_decodes_rgbd_payload(self):
        payload = {
            "target_queries": ["mug"],
            "output_frame": "robot_base",
            "rgbd": {
                "timestamp": 1.25,
                "camera_info": {
                    "frame_id": "camera_color_optical_frame",
                    "width": 4,
                    "height": 3,
                    "fx": 100.0,
                    "fy": 100.0,
                    "cx": 2.0,
                    "cy": 1.5,
                    "depth_scale": 0.001,
                },
                "rgb": _array_payload(np.zeros((3, 4, 3), dtype=np.uint8)),
                "depth": _array_payload(np.ones((3, 4), dtype=np.uint16)),
                "masks": {
                    "mug": _array_payload(np.ones((3, 4), dtype=np.uint8)),
                },
            },
        }

        request = EstimateRequest.from_dict(payload)

        self.assertEqual(request.rgbd.camera_info.frame_id, "camera_color_optical_frame")
        self.assertEqual(list(request.rgbd.rgb.shape), [3, 4, 3])
        self.assertEqual(list(request.rgbd.depth.shape), [3, 4])
        self.assertEqual(list(request.rgbd.masks["mug"].shape), [3, 4])

    def test_mock_runner_filters_by_name_and_reports_rgbd_metadata(self):
        service_root = Path(__file__).resolve().parents[1]
        config = json.loads((service_root / "config" / "service.example.json").read_text(encoding="utf-8"))
        request = EstimateRequest.from_dict(
            {
                "target_queries": ["mug"],
                "rgbd": {
                    "camera_info": {
                        "frame_id": "camera_color_optical_frame",
                        "width": 4,
                        "height": 3,
                        "fx": 100.0,
                        "fy": 100.0,
                        "cx": 2.0,
                        "cy": 1.5,
                    },
                    "rgb": _array_payload(np.zeros((3, 4, 3), dtype=np.uint8)),
                    "depth": _array_payload(np.ones((3, 4), dtype=np.float32)),
                },
            }
        )

        objects = MockFoundationPoseRunner(config).estimate(request)

        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].name, "mug")
        self.assertIn("grasp_handle", objects[0].skills)
        self.assertEqual(objects[0].metadata["rgb_shape"], [3, 4, 3])


if __name__ == "__main__":
    unittest.main()
