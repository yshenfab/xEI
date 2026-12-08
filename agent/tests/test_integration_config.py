from __future__ import annotations

import json
import threading
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from open.config import AgentConfig, config_path, load_config_file
from core.data_recorder import EpisodeRecorder, EpisodeRecorderConfig
from core.execution.ros2_agent_node import RobotAgentRosNode
from core.execution.agent_topic_client import _ResultInbox, run_debug_command_via_ros
from core.preflight import PreflightChecker, StaticRuntimeProbe
from core.perception.grounder import WorldGrounder
from core.perception.world_grounding import RGBDSubscriber, RGBDSubscriberConfig
from core.perception.world_grounding.object_registry import ObjectRegistry
from open.types import ExecutionResult, RobotState, WorldObject
from test_agent import ScenarioLLM
from test_world_grounding_integration import _synthetic_frame


class IntegrationConfigTest(unittest.TestCase):
    def test_agent_config_loads_ros_hardware_and_safety_files(self):
        config = AgentConfig.from_env(dry_run=True)

        self.assertEqual(config.ros2_config["frames"]["robot_base_frame"], "openarm_body_link0")
        self.assertFalse(config.ros2_config["camera"]["enabled"])
        self.assertEqual(config.ros2_config["camera"]["depth_scale"], 0.001)
        self.assertEqual(config.ros2_config["slide"]["action_name"], "/linear_slide/move")
        self.assertEqual(config.ros2_config["slide"]["max_relative_mm"], 20.0)
        self.assertEqual(config.ros2_config["lidar"]["point_cloud_topic"], "/livox/lidar")
        self.assertEqual(config.ros2_config["lidar"]["frame"], "livox_frame")
        self.assertEqual(
            config.ros2_config["moveit"]["left_ee_link"],
            "openarm_left_hand_tcp",
        )
        self.assertEqual(
            config.ros2_config["moveit"]["gripper_open_position"], 0.044
        )
        self.assertEqual(config.ros2_config["arm_control"]["control_rate_hz"], 100)
        self.assertNotIn("gripper", config.hardware_io["channels"])
        self.assertTrue(config.ros2_config["scene_origin"]["enabled"])
        self.assertEqual(config.ros2_config["scene_origin"]["frame_id"], "map")
        base_ros2 = load_config_file(config_path(config.project_root, "ros2_config.yaml"))
        calibration_profile = load_config_file(config_path(config.project_root, "calibration_profile.yaml"))
        usage_profile = load_config_file(config_path(config.project_root, "usage_profile.yaml"))
        self.assertNotIn("scene_origin", base_ros2)
        self.assertIn("scene_origin", calibration_profile)
        self.assertNotIn("ros2_config", usage_profile)
        self.assertEqual(config.hardware_io["channels"]["pump"]["channel"], 2)
        self.assertIn("workspace", config.safety_limits)
        self.assertFalse(config.foundationpose["foundationpose"]["enabled"])

    def test_usage_profile_overlays_object_registry_and_development_profile_overlays_capabilities(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            development_profile = Path(tmp) / "development_profile.yaml"
            usage_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "object_registry": {
                            "objects": [
                                {
                                    "name": "profile_object",
                                    "point_cloud_path": "assets/object_models/profile_object.ply",
                                    "mesh_path": "assets/object_models/profile_object.obj",
                                    "skills": ["pick_up_object", "move_object"],
                                    "roles": ["movable", "reaction_vessel"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            development_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "capabilities": {"grasp_planner": {"backend": "geometry_v1"}},
                        "hardware_io": {"channels": {"pump": {"channel": 7}}},
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict(
                "os.environ",
                {
                    "ROBOT_AGENT_USAGE_PROFILE": str(usage_profile),
                    "ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile),
                },
            ):
                config = AgentConfig.from_env(dry_run=True)

        self.assertEqual(config.ros2_config["camera"]["depth_scale"], 0.001)
        self.assertEqual(config.ros2_config["camera"]["sync_queue_size"], 10)
        self.assertEqual(
            config.safety_limits["motion"]["max_relative_translation_m"],
            0.20,
        )
        self.assertEqual(
            config.safety_limits["motion"]["max_relative_rotation_deg"],
            135.0,
        )
        self.assertNotIn("max_press_depth_m", config.safety_limits["motion"])
        self.assertNotIn("max_insert_depth_m", config.safety_limits["motion"])
        self.assertEqual(config.hardware_io["channels"]["pump"]["channel"], 7)
        self.assertEqual(config.hardware_io["channels"]["valve"]["channel"], 3)
        self.assertEqual(config.capabilities["grasp_planner"]["backend"], "geometry_v1")
        registry = ObjectRegistry.from_project_root(config.project_root, overlay=config.object_registry)
        self.assertIsNotNone(registry.find("profile_object"))
        self.assertIsNotNone(WorldGrounder.from_config(config).registry.find("profile_object"))

    def test_ros2_agent_node_processes_instruction_without_ros_runtime(self):
        with patch.dict("os.environ", {}, clear=True):
            config = replace(AgentConfig.from_env(dry_run=True), deepseek_api_key=None)
        source = _find_usage_object(config, skill="move_object", role="movable")
        target = _find_usage_object(config, role="place_target", exclude={_object_name(source)})
        node = RobotAgentRosNode(config=config)
        node.agent.planner.llm = ScenarioLLM()

        result = node.process_instruction(f"put {_object_name(source)} on {_object_name(target)}")

        self.assertTrue(result["ok"])
        self.assertEqual(result["plan"]["calls"][0]["target"], _object_name(source))

    def test_ros2_agent_debug_protocol_uses_shared_state_safety_and_executor(self):
        calls: list[tuple[str, Any]] = []

        class StateMonitor:
            def arm_snapshot(self, arm, tool_frame):
                calls.append(("state", (arm, tool_frame)))
                return {"arm": arm, "joint_positions": [0.0] * 7, "pose": {}}

        class SafetyGate:
            def validate_goal(self, goal):
                calls.append(("safety", goal))

        class Executor:
            def validate_goal(self, goal):
                calls.append(("validate", goal))

            def execute(self, goal):
                calls.append(("execute", goal))
                return {"ok": True, "status": "succeeded"}

        wrapper = object.__new__(RobotAgentRosNode)
        wrapper.config = AgentConfig.from_env(dry_run=True)
        wrapper.state_monitor = StateMonitor()
        wrapper.agent = SimpleNamespace(
            runtime=SimpleNamespace(safety_gate=SafetyGate(), executor=Executor())
        )

        state = wrapper.process_debug_command({"operation": "state", "arm": "left"})
        motion = wrapper.process_debug_command(
            {
                "operation": "motion",
                "goal": {
                    "action": "move_joints",
                    "joint_positions": [0.1] * 7,
                    "metadata": {"arm_side": "right", "velocity_scaling": 0.1},
                },
            }
        )

        self.assertTrue(state["ok"])
        self.assertEqual(calls[0][0], "state")
        self.assertEqual([name for name, _value in calls[1:]], ["safety", "validate", "execute"])
        self.assertTrue(motion["ok"])

    def test_debug_topic_client_validates_requests_and_correlates_results(self):
        with self.assertRaisesRegex(ValueError, "operation"):
            run_debug_command_via_ros({"operation": "unknown"})

        inbox = _ResultInbox("request-one")
        inbox.receive(SimpleNamespace(data="not json"))
        inbox.receive(
            SimpleNamespace(data=json.dumps({"request_id": "request-two", "ok": True}))
        )
        self.assertIsNone(inbox.result)
        inbox.receive(
            SimpleNamespace(data=json.dumps({"request_id": "request-one", "ok": True}))
        )
        self.assertEqual(inbox.result, {"request_id": "request-one", "ok": True})

    def test_ros_instruction_callback_keeps_spin_thread_free_and_rejects_overlap(self):
        wrapper = object.__new__(RobotAgentRosNode)
        wrapper._instruction_lock = threading.Lock()
        wrapper._instruction_thread = None
        wrapper.last_result = None
        started = threading.Event()
        release = threading.Event()
        published: list[dict[str, Any]] = []
        wrapper._log_info = lambda _message: None
        wrapper._log_warn = lambda _message: None
        wrapper._publish_result = published.append

        def process(instruction, *, request_id=None, feedback=""):
            del instruction, feedback
            started.set()
            release.wait(timeout=2.0)
            result = {"ok": True, "request_id": request_id}
            wrapper._publish_result(result)
            return result

        wrapper.process_instruction = process

        wrapper._on_instruction_msg(
            SimpleNamespace(
                data=json.dumps({"instruction": "first", "request_id": "one"})
            )
        )
        self.assertTrue(started.wait(timeout=1.0))
        wrapper._on_instruction_msg(
            SimpleNamespace(
                data=json.dumps({"instruction": "second", "request_id": "two"})
            )
        )

        self.assertTrue(any(item.get("status") == "busy" for item in published))
        release.set()
        wrapper.close(timeout_s=1.0)
        self.assertTrue(any(item.get("request_id") == "one" for item in published))

    def test_rgbd_subscriber_can_store_prebuilt_frame(self):
        subscriber = RGBDSubscriber()
        frame = _synthetic_frame()

        subscriber.set_latest_frame(frame)

        self.assertIs(subscriber.latest_frame(), frame)

    def test_rgbd_subscriber_applies_depth_scale_and_sync_slop(self):
        subscriber = RGBDSubscriber(config=RGBDSubscriberConfig(depth_scale=0.001, sync_slop_s=0.05))
        subscriber._bridge = _FakeBridge()
        subscriber._on_camera_info(_camera_info_msg())

        subscriber._on_rgb(_image_msg("rgb", 10.0))
        subscriber._on_depth(_image_msg("depth", 10.03))

        frame = subscriber.latest_frame()
        self.assertIsNotNone(frame)
        self.assertEqual(frame.camera_info.depth_scale, 0.001)
        self.assertEqual(frame.rgb, "rgb")
        self.assertEqual(frame.depth, "depth")
        self.assertAlmostEqual(frame.timestamp, 10.03)

        subscriber._on_depth(_image_msg("late_depth", 10.20))

        self.assertIs(subscriber.latest_frame(), frame)

    def test_rgbd_subscriber_config_rejects_boolean_and_fractional_queue(self):
        with self.assertRaises(ValueError):
            RGBDSubscriberConfig(depth_scale=True)
        with self.assertRaises(ValueError):
            RGBDSubscriber.from_config(
                node=None,
                data={"camera": {"sync_queue_size": 1.5}},
            )

    def test_episode_recorder_writes_openei_execution_record(self):
        with TemporaryDirectory() as tmp:
            recorder = EpisodeRecorder(EpisodeRecorderConfig(enabled=True, log_dir=Path(tmp)))
            result = ExecutionResult(ok=True, message="ok", plan={"calls": []})
            instruction = "put source_object on destination_object"
            world = [WorldObject(name="source_object", pose={"x": 0.4, "y": 0.0, "z": 0.1}, skills=["pick_up_object"], roles=["movable"])]

            path = recorder.record(
                instruction=instruction,
                result=result,
                world=world,
                robot_state=RobotState(),
                runtime_state={"status": "succeeded"},
            )

            self.assertTrue(path.exists())
            self.assertIn(instruction, path.read_text(encoding="utf-8"))

    def test_episode_recorder_writes_rgbd_file_refs(self):
        with TemporaryDirectory() as tmp:
            recorder = EpisodeRecorder(EpisodeRecorderConfig(enabled=True, log_dir=Path(tmp)))
            result = ExecutionResult(ok=True, message="ok")

            path = recorder.record(
                instruction="拍照",
                result=result,
                world=[],
                robot_state=RobotState(),
                rgbd_frame=_synthetic_frame(),
            )

            text = path.read_text(encoding="utf-8")
            self.assertIn("rgb_path", text)
            episode_dirs = [item for item in Path(tmp).iterdir() if item.is_dir()]
            self.assertTrue((episode_dirs[0] / "rgb.npy").exists())
            self.assertTrue((episode_dirs[0] / "depth.npy").exists())

    def test_preflight_detects_missing_ros_topic(self):
        config = AgentConfig.from_env(dry_run=True)
        ros2_config = dict(config.ros2_config)
        ros2_config["camera"] = dict(ros2_config["camera"], enabled=True)
        config = replace(config, ros2_config=ros2_config)
        probe = StaticRuntimeProbe(
            topic_names={"/camera/color/image_raw", "/joint_states"},
            frame_names={"openarm_body_link0", "openarm_right_hand_tcp", "camera_color_optical_frame"},
            group_names={"left_arm", "right_arm"},
        )

        report = PreflightChecker(config, ros_probe=probe).run()

        self.assertFalse(report.ok)
        self.assertIn("ros_topics", {check.name for check in report.checks if check.status == "fail"})

    def test_preflight_requires_agent_task_and_debug_topics_in_config(self):
        config = AgentConfig.from_env(dry_run=True)
        ros2_config = dict(config.ros2_config)
        ros2_config["node"] = dict(ros2_config["node"], debug_result_topic="")
        report = PreflightChecker(replace(config, ros2_config=ros2_config)).run()

        failed = [check for check in report.checks if check.name == "config_shape"]
        self.assertEqual(failed[0].status, "fail")
        self.assertIn(
            "ros2_config.node.debug_result_topic", failed[0].details["missing"]
        )

    def test_preflight_checks_foundationpose_health_and_meshes(self):
        config = AgentConfig.from_env(dry_run=True)
        config = AgentConfig(
            deepseek_api_key=config.deepseek_api_key,
            dry_run=True,
            project_root=config.project_root,
            ros2_config=config.ros2_config,
            hardware_io=config.hardware_io,
            safety_limits=config.safety_limits,
            foundationpose={
                "foundationpose": {
                    "enabled": True,
                    "service": {"base_url": "http://foundationpose.local", "timeout_s": 1.0},
                }
            },
            data_logging=config.data_logging,
        )

        def fake_http(url, timeout_s):
            if url.endswith("/health"):
                return {"ok": True}
            if url.endswith("/objects"):
                return {"objects": [{"name": "source_object", "mesh_path": "source_object.obj", "mesh_ready": True}]}
            raise AssertionError(url)

        report = PreflightChecker(config, http_get_json=fake_http).run()

        self.assertTrue(any(check.name == "foundationpose_health" and check.status == "ok" for check in report.checks))
        self.assertTrue(any(check.name == "foundationpose_meshes" and check.status == "ok" for check in report.checks))
        self.assertTrue(any(check.name == "scene_origin" and check.status == "ok" for check in report.checks))


class _FakeBridge:
    def imgmsg_to_cv2(self, msg, desired_encoding):
        return msg.array


def _image_msg(array, stamp_s):
    sec = int(stamp_s)
    nanosec = int(round((stamp_s - sec) * 1e9))
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)),
        array=array,
    )


def _camera_info_msg():
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="camera_color_optical_frame"),
        width=640,
        height=480,
        k=[600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0],
    )


def _usage_objects(config: AgentConfig) -> list[dict[str, Any]]:
    objects = config.object_registry.get("objects", [])
    return [item for item in objects if isinstance(item, dict)]


def _find_usage_object(
    config: AgentConfig,
    *,
    skill: str | None = None,
    role: str | None = None,
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    excluded = exclude or set()
    for item in _usage_objects(config):
        name = _object_name(item)
        if name in excluded:
            continue
        if skill and skill not in item.get("skills", []):
            continue
        if role and role not in item.get("roles", []):
            continue
        return item
    raise AssertionError("usage profile does not contain an object matching the requested capability")


def _object_name(item: dict[str, Any]) -> str:
    return str(item["name"])


if __name__ == "__main__":
    unittest.main()
