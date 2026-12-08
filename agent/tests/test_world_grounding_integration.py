import unittest
from time import time
from typing import Any

import numpy as np

from open.config import AgentConfig
from core.perception.world_grounding import (
    CameraInfo,
    FoundationPoseServiceClient,
    FoundationPoseServiceConfig,
    FoundationPoseServiceGroundingAdapter,
    ObjectRegistry,
    RGBDFrame,
)
from core.perception.grounder import WorldGrounder


class WorldGroundingIntegrationTest(unittest.TestCase):
    def test_default_object_registry_loads_usage_and_system_objects(self):
        project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
        config = AgentConfig.from_env(dry_run=True)
        registry = ObjectRegistry.from_project_root(project_root)

        registered = {item.name: item for item in registry.objects}
        usage_names = {str(item["name"]) for item in config.object_registry.get("objects", [])}

        self.assertIn("camera", registered)
        self.assertIn("linear_slide", registered)
        self.assertIn("mobile_base", registered)
        self.assertTrue(usage_names)
        self.assertTrue(usage_names.issubset(set(registered)))

    def test_foundationpose_service_adapter_parses_external_objects(self):
        object_name = "external_object"
        calls = []

        def fake_transport(url, payload, timeout_s):
            calls.append((url, payload, timeout_s))
            return {
                "ok": True,
                "objects": [
                    {
                        "name": object_name,
                        "frame_id": "robot_base",
                        "confidence": 0.91,
                        "skills": ["transfer_liquid"],
                        "roles": ["liquid_container", "reaction_vessel"],
                        "pose": {"x": 0.44, "y": -0.08, "z": 0.13, "yaw": 1.2},
                        "metadata": {"source": "foundationpose"},
                    }
                ]
            }

        client = FoundationPoseServiceClient(
            FoundationPoseServiceConfig(
                base_url="http://gpu-pc:8088",
                estimate_endpoint="/estimate",
                timeout_s=2.5,
                target_queries=(object_name,),
            ),
            transport=fake_transport,
        )
        adapter = FoundationPoseServiceGroundingAdapter(client)

        objects = adapter.ground()

        self.assertEqual(calls[0][0], "http://gpu-pc:8088/estimate")
        self.assertEqual(calls[0][1]["target_queries"], [object_name])
        self.assertEqual(calls[0][1]["output_frame"], "robot_base")
        self.assertEqual(objects[0].name, object_name)
        self.assertIn("transfer_liquid", objects[0].skills)
        self.assertIn("reaction_vessel", objects[0].roles)
        self.assertEqual(objects[0].frame_id, "robot_base")
        self.assertAlmostEqual(objects[0].pose["yaw"], 1.2)

    def test_world_grounder_adds_target_operation_parameters(self):
        config = AgentConfig.from_env(dry_run=True)
        grounder = WorldGrounder.from_config(config)

        objects = {item.name: item for item in grounder.ground()}
        usage_objects = config.object_registry.get("objects", [])

        for raw in usage_objects:
            if not isinstance(raw, dict):
                continue
            name = str(raw["name"])
            grounded = objects[name]
            self.assertEqual(grounded.skills, raw.get("skills", []))
            self.assertEqual(grounded.roles, raw.get("roles", []))
            self.assertEqual(set(_pose_subset(grounded.pose)), {"x", "y", "z", "roll", "pitch", "yaw"})
            self.assertIn("operation_parameters", grounded.metadata)
            if grounded.metadata.get("grasp_strategy") == "handle":
                self.assertIn("grasp_handle", grounded.metadata["skill_args"])
            if grounded.has_role("surface", "place_target"):
                self.assertIn("move_object", grounded.metadata["target_skill_args"])

    def test_foundationpose_service_client_uploads_rgbd_frame(self):
        frame = _synthetic_frame()
        frame = RGBDFrame(
            rgb=frame.rgb,
            depth=frame.depth,
            camera_info=frame.camera_info,
            timestamp=frame.timestamp,
            masks={"target_object": np.ones_like(frame.depth, dtype=bool)},
            detection_metadata={
                "target_object": {
                    "confidence": 0.84,
                    "geometry_valid": True,
                    "source": "yoloe_text_visual_rgbd",
                }
            },
        )
        payloads = []

        def fake_transport(url, payload, timeout_s):
            payloads.append(payload)
            return {"ok": True, "objects": []}

        client = FoundationPoseServiceClient(
            FoundationPoseServiceConfig(base_url="http://gpu-pc:8088"),
            transport=fake_transport,
        )

        target_query = "target_object"
        client.estimate_scene(frame=frame, target_queries=[target_query])

        payload = payloads[0]
        self.assertEqual(payload["target_queries"], [target_query])
        self.assertEqual(payload["rgbd"]["camera_info"]["frame_id"], "camera_color_optical_frame")
        self.assertEqual(payload["rgbd"]["rgb"]["encoding"], "npy.zlib.base64")
        self.assertEqual(payload["rgbd"]["depth"]["shape"], [32, 40])
        self.assertAlmostEqual(
            payload["rgbd"]["detection_metadata"]["target_object"]["confidence"],
            0.84,
        )

    def test_foundationpose_service_client_filters_pose_below_execution_threshold(self):
        def fake_transport(_url, _payload, _timeout_s):
            return {
                "ok": True,
                "objects": [
                    {
                        "name": "uncertain_object",
                        "confidence": 0.69,
                        "pose": {"x": 0.4, "y": 0.0, "z": 0.1},
                        "metadata": {"quality_accepted": False},
                    },
                    {
                        "name": "accepted_object",
                        "confidence": 0.82,
                        "pose": {"x": 0.5, "y": 0.0, "z": 0.1},
                        "metadata": {"quality_accepted": True},
                    },
                ]
            }

        client = FoundationPoseServiceClient(
            FoundationPoseServiceConfig(
                base_url="http://gpu-pc:8088",
                min_confidence=0.7,
            ),
            transport=fake_transport,
        )

        objects = client.estimate_scene(target_queries=["uncertain_object", "accepted_object"])

        self.assertEqual([item.name for item in objects], ["accepted_object"])

    def test_foundationpose_client_rejects_ambiguous_or_invalid_responses(self):
        invalid_responses = (
            {"objects": []},
            {"ok": "true", "objects": []},
            {
                "ok": True,
                "objects": [
                    {
                        "name": "bad_pose",
                        "confidence": 0.9,
                        "pose": {"x": float("nan"), "y": 0.0, "z": 0.1},
                    }
                ],
            },
        )
        for response in invalid_responses:
            with self.subTest(response=response):
                client = FoundationPoseServiceClient(
                    FoundationPoseServiceConfig(base_url="http://gpu-pc:8088"),
                    transport=lambda _url, _payload, _timeout, value=response: value,
                )
                with self.assertRaises((RuntimeError, ValueError)):
                    client.estimate_scene()

    def test_foundationpose_config_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            FoundationPoseServiceConfig(
                base_url="gpu-pc:8088", min_confidence=0.7
            )
        with self.assertRaises(ValueError):
            FoundationPoseServiceConfig(
                base_url="http://gpu-pc:8088", min_confidence=float("nan")
            )

    def test_rgbd_schema_rejects_invalid_intrinsics(self):
        with self.assertRaises(ValueError):
            CameraInfo(
                frame_id="camera_color_optical_frame",
                width=640,
                height=480,
                fx=float("nan"),
                fy=600.0,
                cx=320.0,
                cy=240.0,
            )

    def test_strict_world_grounder_does_not_fallback_to_mock_scene(self):
        class EmptyAdapter:
            def ground(self):
                return []

        grounder = WorldGrounder(grounding_adapter=EmptyAdapter(), strict_perception=True)

        with self.assertRaises(RuntimeError):
            grounder.ground()


def _synthetic_frame() -> RGBDFrame:
    height, width = 32, 40
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.zeros((height, width), dtype=np.float32)
    depth[12:20, 14:22] = 0.65
    return RGBDFrame(
        rgb=rgb,
        depth=depth,
        camera_info=CameraInfo(
            frame_id="camera_color_optical_frame",
            width=width,
            height=height,
            fx=80.0,
            fy=80.0,
            cx=width / 2,
            cy=height / 2,
        ),
        timestamp=time(),
    )


def _pose_subset(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    return {
        key: float(value.get(key, 0.0))
        for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    }


if __name__ == "__main__":
    unittest.main()
