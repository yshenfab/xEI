from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from foundationpose_service.object_registry import ServiceObjectTemplate
from foundationpose_service.runner import FoundationPoseRunner, MockFoundationPoseRunner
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
                "detection_metadata": {
                    "mug": {
                        "confidence": 0.83,
                        "geometry_valid": True,
                        "source": "yoloe_text_visual_rgbd",
                    }
                },
            },
        }

        request = EstimateRequest.from_dict(payload)

        self.assertEqual(request.rgbd.camera_info.frame_id, "camera_color_optical_frame")
        self.assertEqual(list(request.rgbd.rgb.shape), [3, 4, 3])
        self.assertEqual(list(request.rgbd.depth.shape), [3, 4])
        self.assertEqual(list(request.rgbd.masks["mug"].shape), [3, 4])
        self.assertAlmostEqual(request.rgbd.detection_metadata["mug"]["confidence"], 0.83)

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

    def test_real_runner_prepares_foundationpose_depth_in_metres(self):
        config = {
            "foundationpose": {
                "default_depth_scale_m_per_unit": 0.001,
                "min_depth_mm": 50.0,
                "max_depth_mm": 1500.0,
            }
        }
        runner = FoundationPoseRunner(config)
        runner._runtime = {"np": np}
        integer_request = EstimateRequest.from_dict(
            {
                "rgbd": {
                    "camera_info": {
                        "width": 1, "height": 1, "fx": 1, "fy": 1, "cx": 0, "cy": 0,
                        "depth_scale": 0.001,
                    },
                    "rgb": _array_payload(np.zeros((1, 1, 3), dtype=np.uint8)),
                    "depth": _array_payload(np.array([[1000]], dtype=np.uint16)),
                }
            }
        )
        float_request = EstimateRequest.from_dict(
            {
                "rgbd": {
                    "camera_info": {
                        "width": 1, "height": 1, "fx": 1, "fy": 1, "cx": 0, "cy": 0,
                        "depth_scale": 1.0,
                    },
                    "rgb": _array_payload(np.zeros((1, 1, 3), dtype=np.uint8)),
                    "depth": _array_payload(np.array([[1.25]], dtype=np.float32)),
                }
            }
        )

        np.testing.assert_allclose(runner._prepare_depth(integer_request.rgbd), [[1.0]])
        np.testing.assert_allclose(runner._prepare_depth(float_request.rgbd), [[1.25]])

    def test_real_runner_keeps_internal_metre_pose_in_service_metres(self):
        runner = FoundationPoseRunner({})
        runner._runtime = {"np": np}
        request = EstimateRequest(output_frame="camera_color_optical_frame")
        pose = np.eye(4)
        pose[:3, 3] = [0.42, 0.08, 0.16]

        output, frame_id, metadata = runner._output_pose(pose, request)

        self.assertEqual(frame_id, "camera_color_optical_frame")
        self.assertAlmostEqual(output["x"], 0.42)
        self.assertAlmostEqual(output["y"], 0.08)
        self.assertAlmostEqual(output["z"], 0.16)
        self.assertEqual(metadata["service_pose_translation_units"], "metres")

    def test_real_runner_loads_adjacent_rigid_mesh_transform(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            mesh_root = Path(tmp)
            object_dir = mesh_root / "mug"
            object_dir.mkdir()
            mesh_path = object_dir / "object_mesh.ply"
            mesh_path.write_text("placeholder", encoding="utf-8")
            expected = np.eye(4)
            expected[:3, 3] = [-10.0, 20.0, 2.0]
            (object_dir / "object_frame.json").write_text(
                json.dumps(
                    {
                        "mesh_units": "millimetres",
                        "T_foundationpose_from_mesh": expected.tolist(),
                    }
                ),
                encoding="utf-8",
            )
            runner = FoundationPoseRunner(
                {"foundationpose": {"object_mesh_root": str(mesh_root)}}
            )
            runner._runtime = {"np": np}
            template = ServiceObjectTemplate(name="mug", mesh_path="mug/object_mesh.ply")

            transform, transform_path = runner._mesh_transform(template, mesh_path)

            np.testing.assert_allclose(transform, expected)
            self.assertEqual(transform_path, object_dir / "object_frame.json")
            self.assertEqual(runner._mesh_scale_to_meters(transform_path), 0.001)

    def test_tracking_uses_register_once_then_track_for_same_scene(self):
        class FakeEstimator:
            def __init__(self):
                self.pose_last = None
                self.register_calls = 0
                self.track_calls = 0

            def register(self, **_kwargs):
                self.register_calls += 1
                self.pose_last = np.eye(4)
                return np.eye(4)

            def track_one(self, **_kwargs):
                self.track_calls += 1
                return np.eye(4)

        runner = FoundationPoseRunner({"foundationpose": {"enable_tracking": True}})
        runner._runtime = {"np": np}
        template = ServiceObjectTemplate(name="mug", mesh_path="mug.ply")
        mesh_path = Path("mug.ply")
        cache_key = "%s|%s|%.12g" % (mesh_path, "identity", 1.0)
        estimator = FakeEstimator()
        runner._estimators[cache_key] = estimator
        inputs = {
            "template": template,
            "mesh_path": mesh_path,
            "mesh_transform": None,
            "mesh_transform_path": None,
            "mesh_scale_to_meters": 1.0,
            "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
            "depth": np.ones((2, 2), dtype=np.float32),
            "mask": np.ones((2, 2), dtype=bool),
            "K": np.eye(3),
        }

        _pose, first_mode, *_ = runner._estimate_pose(scene_id="scene-a", **inputs)
        _pose, second_mode, *_ = runner._estimate_pose(scene_id="scene-a", **inputs)
        _pose, changed_scene_mode, *_ = runner._estimate_pose(scene_id="scene-b", **inputs)

        self.assertEqual((first_mode, second_mode, changed_scene_mode), ("register", "track", "register"))
        self.assertEqual(estimator.register_calls, 2)
        self.assertEqual(estimator.track_calls, 1)


if __name__ == "__main__":
    unittest.main()
