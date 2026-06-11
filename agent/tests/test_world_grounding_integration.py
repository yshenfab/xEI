import unittest
from time import time
from typing import Any

import numpy as np

from robot_agent.config import AgentConfig
from robot_agent.perception.world_grounding import (
    AgentWorldGroundingAdapter,
    BoundingBox2D,
    CameraInfo,
    CentroidPoseEstimator,
    FoundationPoseServiceClient,
    FoundationPoseServiceConfig,
    FoundationPoseServiceGroundingAdapter,
    MockDetectionSpec,
    MockObjectDetector,
    ObjectTemplate,
    ObjectRegistry,
    RGBDFrame,
    SafetyChecker,
    StaticFrameTransformer,
    Transform,
    Vector3,
    WorldGrounding,
    WorldGroundingConfig,
    default_education_workspace,
)
from robot_agent.perception.grounder import WorldGrounder


class WorldGroundingIntegrationTest(unittest.TestCase):
    def test_agent_world_grounder_uses_perception_pipeline(self):
        frame = _synthetic_frame()
        label = "detected_object"
        detector = MockObjectDetector(
            [
                MockDetectionSpec(
                    label=label,
                    bbox_2d=BoundingBox2D(14, 12, 22, 20),
                    confidence=0.96,
                )
            ]
        )
        transformer = StaticFrameTransformer()
        transformer.add_transform(
            Transform(
                source_frame="camera_color_optical_frame",
                target_frame="robot_base",
                translation=Vector3(0.35, 0.0, 0.20),
            )
        )
        pipeline = WorldGrounding(
            detector=detector,
            pose_estimator=CentroidPoseEstimator(),
            frame_transformer=transformer,
            safety_checker=SafetyChecker(default_education_workspace()),
            templates=[
                ObjectTemplate(
                    label=label,
                    default_size=Vector3(0.08, 0.11, 0.10),
                    skills=["pick_up_object", "move_object"],
                    roles=["movable", "liquid_container"],
                )
            ],
            config=WorldGroundingConfig(output_frame="robot_base"),
        )
        adapter = AgentWorldGroundingAdapter(pipeline, frame_provider=lambda: frame)
        grounder = WorldGrounder(grounding_adapter=adapter)

        objects = grounder.ground()

        objects_by_name = {item.name: item for item in objects}
        detected = objects_by_name[label]
        self.assertEqual(detected.frame_id, "robot_base")
        self.assertIn("move_object", detected.skills)
        self.assertGreater(detected.pose["z"], 0.0)
        self.assertIn("pick_pose", detected.metadata["perception_args"])
        self.assertIn("camera", objects_by_name)
        self.assertIn("linear_slide", objects_by_name)

    def test_default_object_registry_loads_usage_and_system_templates(self):
        project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
        config = AgentConfig.from_env(dry_run=True)
        registry = ObjectRegistry.from_project_root(project_root)

        templates = {item.label: item for item in registry.as_templates()}
        usage_names = {str(item["name"]) for item in config.object_registry.get("objects", [])}

        self.assertIn("camera", templates)
        self.assertIn("linear_slide", templates)
        self.assertIn("mobile_base", templates)
        self.assertTrue(usage_names)
        self.assertTrue(usage_names.issubset(set(templates)))

    def test_foundationpose_service_adapter_parses_external_objects(self):
        object_name = "external_object"
        calls = []

        def fake_transport(url, payload, timeout_s):
            calls.append((url, payload, timeout_s))
            return {
                "objects": [
                    {
                        "name": object_name,
                        "frame_id": "robot_base",
                        "confidence": 0.91,
                        "skills": ["transfer_liquid", "clean_container"],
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
        payloads = []

        def fake_transport(url, payload, timeout_s):
            payloads.append(payload)
            return {"objects": []}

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
