from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from open.config import AgentConfig
from core.system_manager import (
    AUXILIARY_DRIVER_COMPONENTS,
    DRIVER_COMPONENTS,
    MODE_COMPONENTS,
    MODE_OPTIONAL_START_COMPONENTS,
    MODE_START_COMPONENTS,
    RobotSystemManager,
    _camera_extrinsics_ready,
    _camera_mount_component_spec,
    _hardware_component_states,
    _matching_processes,
    _mode_from_components,
    _payload_bool,
    _payload_float,
    _require_operator_confirmation,
    default_component_specs,
)
from core.system_manager_http import dispatch_request


def _autonomous_runtime_ready(*, navigation: bool = False) -> dict[str, bool]:
    return {
        "moveit_ready": True,
        "nav2_action_ready": navigation,
        "nav2_behavior_actions_ready": navigation,
        "nav2_active": navigation,
        "agent_ready": True,
        "agent_debug_ready": True,
        "control_authority_intent_ready": True,
        "arm_hardware_inactive": False,
        "arm_hardware_active": True,
        "gripper_actions_ready": True,
        "joint_states_ready": True,
        "gripper_state_ready": True,
    }


class RobotSystemManagerTest(unittest.TestCase):
    def test_process_lifecycle_is_isolated_from_manager_policy(self):
        core_dir = Path(__file__).resolve().parents[1] / "core"
        manager_text = (core_dir / "system_manager.py").read_text(
            encoding="utf-8"
        )
        supervisor_text = (core_dir / "process_supervisor.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("subprocess.Popen", manager_text)
        self.assertIn("subprocess.Popen", supervisor_text)

    def test_http_dispatch_is_transport_only(self):
        class Manager:
            def __init__(self):
                self.call = None

            def enable(self, mode, *, confirmed, operator_ready):
                self.call = (mode, confirmed, operator_ready)
                return {"ok": True}

        manager = Manager()

        result = dispatch_request(
            manager,
            "/enable",
            {"mode": "teach", "confirmed": True, "operator_ready": True},
        )

        self.assertEqual(result, {"ok": True})
        self.assertEqual(manager.call, ("teach", True, True))
        with self.assertRaises(KeyError):
            dispatch_request(manager, "/unknown", {})

    def test_http_payload_confirmation_requires_real_json_booleans(self):
        self.assertTrue(_payload_bool({"confirmed": True}, "confirmed"))
        with self.assertRaisesRegex(ValueError, "JSON boolean"):
            _payload_bool({"confirmed": "false"}, "confirmed")
        with self.assertRaisesRegex(ValueError, "finite number"):
            _payload_float({"x": True}, "x")
        with self.assertRaisesRegex(ValueError, "finite number"):
            _payload_float({"x": math.inf}, "x")

    def test_camera_extrinsics_reject_non_finite_values(self):
        with TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "calibration.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {"calibrated_at": "2026-09-01"},
                        "static_transforms": [
                            {
                                "name": "d435_mount",
                                "xyz": [0.1, math.nan, 0.2],
                                "rpy": [0.0, 0.0, 0.1],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            ready, reason = _camera_extrinsics_ready(path)

        self.assertFalse(ready)
        self.assertIn("有限数值", reason)

    def test_manager_rejects_non_finite_timing_and_navigation_inputs(self):
        with TemporaryDirectory() as temporary_dir:
            with self.assertRaisesRegex(ValueError, "autonomous_ready_timeout_s"):
                RobotSystemManager(
                    repo_root=Path(temporary_dir),
                    require_can=False,
                    autonomous_ready_timeout_s=math.nan,
                )

            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
            )
            with self.assertRaisesRegex(ValueError, "interval_s"):
                manager.start_auto_driver_monitor(interval_s=0.0)
            with self.assertRaisesRegex(ValueError, "navigation initial x"):
                manager.initialize_navigation(
                    x=math.nan,
                    y=0.0,
                    yaw=0.0,
                    confirmed=True,
                    operator_ready=True,
                )

    def test_deploy_entrypoints_share_one_verified_ros_environment(self):
        deploy_dir = Path(__file__).resolve().parents[1] / "deploy"
        for filename in ("start_robot_system_manager.sh", "start_robot_web_console.sh"):
            with self.subTest(filename=filename):
                text = (deploy_dir / filename).read_text(encoding="utf-8")
                self.assertIn(
                    "agent/deploy/ros_environment.sh",
                    text,
                )
                self.assertNotIn("openarm_drag_extensions_ws", text)

        environment_text = (
            deploy_dir / "ros_environment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("unset AMENT_PREFIX_PATH", environment_text)
        self.assertIn(
            'ROBOT_AGENT_ROOT:-/home/openarm/eureka', environment_text
        )
        self.assertIn('$robot_agent_root/ros2_overlay/install', environment_text)
        self.assertIn("check_ros_prefix openei_slide_driver", environment_text)
        self.assertNotIn("check_ros_prefix openarm_controllers", environment_text)
        self.assertNotIn("openarm_drag_extensions_ws", environment_text)

        build_text = (deploy_dir / "build_robot_ros_overlay.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("--packages-select openei_slide_driver", build_text)
        self.assertIn("--symlink-install", build_text)
        self.assertNotIn("openarm_drag_teach", build_text)
        self.assertNotIn("openarm_controllers", build_text)

        robot_verify_text = (
            deploy_dir / "verify_robot_ros_environment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("build_robot_ros_overlay.sh", robot_verify_text)
        self.assertNotIn("gravity_drag_controller_fake_smoke.sh", robot_verify_text)

        local_verify_text = (deploy_dir / "verify_local_software.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("-m pytest -q agent/tests", local_verify_text)
        self.assertIn("-m ruff check agent/core agent/open agent/tests perception", local_verify_text)
        self.assertIn("git diff --check", local_verify_text)

    def test_live_runtime_overlay_enables_real_subsystems_without_changing_defaults(self):
        profile = Path(__file__).resolve().parents[1] / "open" / "profiles" / "runtime_live_profile.yaml"
        with patch.dict("os.environ", {"ROBOT_AGENT_RUNTIME_PROFILE": str(profile)}, clear=True):
            config = AgentConfig.from_env(dry_run=False)
        self.assertTrue(config.ros2_config["camera"]["enabled"])
        self.assertFalse(config.ros2_config["navigation"]["dry_run"])
        self.assertFalse(config.ros2_config["slide"]["dry_run"])
        self.assertTrue(config.foundationpose["foundationpose"]["enabled"])
        self.assertEqual(
            config.foundationpose["foundationpose"]["service"]["base_url"],
            "http://100.99.35.9:8088",
        )

    def test_mode_is_inferred_only_from_the_agent_process(self):
        self.assertEqual(
            _mode_from_components({"control_authority": {"running": True}}),
            "disabled",
        )
        self.assertEqual(
            _mode_from_components({"agent": {"running": True}}),
            "autonomous",
        )
        self.assertEqual(_mode_from_components({}), "disabled")

    def test_arm_modes_do_not_require_base_and_slide_is_independent_driver(self):
        self.assertNotIn("base", DRIVER_COMPONENTS)
        self.assertNotIn("teach", MODE_COMPONENTS)
        self.assertNotIn("teach", MODE_START_COMPONENTS)
        self.assertNotIn("base", MODE_COMPONENTS["autonomous"])
        self.assertIn("base", AUXILIARY_DRIVER_COMPONENTS)
        self.assertIn("base_gate", AUXILIARY_DRIVER_COMPONENTS)
        self.assertIn("slide", AUXILIARY_DRIVER_COMPONENTS)
        slide = default_component_specs()["slide"]
        self.assertIn("openei_slide_driver", slide.argv)

    def test_runtime_health_covers_each_ros_hardware_capability(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
            )
            components = {
                name: {
                    "running": name
                    in {"base", "base_gate", "slide", "camera", "lidar", "scan", "nav2"}
                }
                for name in manager.specs
            }
            replies = {
                ("topic", "list"): "\n".join(
                    (
                        "/odom",
                        "/camera/camera/color/image_raw",
                        "/camera/camera/aligned_depth_to_color/image_raw",
                        "/camera/camera/color/camera_info",
                        "/livox/lidar",
                        "/scan",
                        "/openarm/digital_outputs",
                    )
                ),
                ("action", "list"): (
                    "/linear_slide/move\n"
                    "/navigate_to_pose\n"
                    "/drive_on_heading\n"
                    "/spin\n"
                ),
                ("service", "list"): "/linear_slide/stop\n/linear_slide/status\n",
                (
                    "topic",
                    "info",
                    "/openarm/digital_outputs",
                ): "Publisher count: 1\nSubscription count: 1\n",
            }
            with patch.object(
                manager,
                "_ros_cli",
                side_effect=lambda args, timeout_s: replies.get(tuple(args), ""),
            ):
                health = manager._ros_runtime_status(components)

        self.assertTrue(health["base_odometry_ready"])
        self.assertTrue(health["nav2_action_ready"])
        self.assertTrue(health["nav2_behavior_actions_ready"])
        self.assertTrue(health["camera_rgbd_ready"])
        self.assertTrue(health["lidar_ready"])
        self.assertTrue(health["slide_action_ready"])
        self.assertTrue(health["slide_stop_service_ready"])
        self.assertTrue(health["slide_status_service_ready"])
        self.assertTrue(health["digital_io_command_ready"])

    def test_agent_health_requires_task_and_debug_topics(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
            )
            components = {
                name: {"running": name == "agent"} for name in manager.specs
            }
            topics = "\n".join(
                (
                    "/robot_agent/instruction",
                    "/robot_agent/result",
                    "/robot_agent/debug_command",
                    "/robot_agent/debug_result",
                )
            )
            replies = {
                ("topic", "list"): topics,
                ("node", "list"): "/robot_agent_node\n",
            }
            with patch.object(
                manager,
                "_ros_cli",
                side_effect=lambda args, timeout_s: replies.get(tuple(args), ""),
            ):
                health = manager._ros_runtime_status(components)

            self.assertTrue(health["agent_ready"])
            self.assertTrue(health["agent_debug_ready"])

            replies[("topic", "list")] = "\n".join(
                ("/robot_agent/instruction", "/robot_agent/result")
            )
            with patch.object(
                manager,
                "_ros_cli",
                side_effect=lambda args, timeout_s: replies.get(tuple(args), ""),
            ):
                incomplete = manager._ros_runtime_status(components)
            self.assertTrue(incomplete["agent_ready"])
            self.assertFalse(incomplete["agent_debug_ready"])

    def test_authority_readiness_uses_reviewed_capability_not_moveit_presence(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
            )
            components = {
                name: {"running": name == "control_authority"}
                for name in manager.specs
            }
            with (
                patch.object(manager, "_ros_cli", return_value=""),
                patch(
                    "core.system_manager.authority_intent_capability_ready",
                    return_value=True,
                ) as capability,
            ):
                health = manager._ros_runtime_status(components)

        self.assertTrue(health["control_authority_intent_ready"])
        capability.assert_called_once()
        self.assertFalse(health["moveit_ready"])

    def test_shell_command_text_is_not_mistaken_for_a_running_component(self):
        spec = default_component_specs()["control_authority"]
        command = " ".join(spec.signature)
        rows = [
            {"pid": 10, "ppid": 1, "sid": 10, "args": f"bash -c {command}"},
            {
                "pid": 11,
                "ppid": 1,
                "sid": 11,
                "args": f"/usr/bin/python3 /opt/ros/humble/bin/{command}",
            },
        ]
        self.assertEqual([item["pid"] for item in _matching_processes(rows, spec)], [11])

    def test_agent_has_no_arm_hardware_launch_and_authority_is_external(self):
        specs = default_component_specs()
        self.assertFalse({"arm_ready", "arm_teach", "arm_autonomous"} & set(specs))
        self.assertTrue(specs["control_authority"].externally_managed)
        self.assertEqual(specs["control_authority"].argv, ())
        self.assertIn("policy.launch.py", specs["control_authority"].signature[0])

        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
                process_snapshot=lambda: [],
            )
            with self.assertRaisesRegex(RuntimeError, "禁止启动"):
                manager._start_component("control_authority")
            self.assertFalse(
                manager._stop_component("control_authority", include_external=True)
            )

    def test_driver_ready_layer_is_not_reported_as_enabled(self):
        specs = default_component_specs()
        rows = [
            {
                "pid": index,
                "ppid": 1,
                "sid": index,
                "args": (
                    " ".join(specs[name].signature) + " /robot_driver/cmd_vel"
                    if name == "base"
                    else " ".join(specs[name].signature)
                ),
            }
            for index, name in enumerate(DRIVER_COMPONENTS, start=100)
        ]
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
                process_snapshot=lambda: rows,
            )
            status = manager.status()
        self.assertEqual(status["mode"], "disabled")
        self.assertEqual(status["stage"], "drivers_ready")
        self.assertTrue(status["drivers_ready"])
        self.assertFalse(status["enabled"])
        self.assertFalse(status["runtime_ready"])

    def test_hardware_component_state_parser(self):
        output = """
        Hardware Component 1
          name: openarm_left_hardware_interface
          state: id=2 label=inactive
        Hardware Component 2
          name: openarm_right_hardware_interface
          state: id=2 label=inactive
        """
        self.assertEqual(
            _hardware_component_states(output),
            {
                "openarm_left_hardware_interface": "inactive",
                "openarm_right_hardware_interface": "inactive",
            },
        )

    def test_enable_then_disable_never_stops_the_external_authority(self):
        specs = default_component_specs()

        def row_for(name: str, pid: int) -> dict:
            args = " ".join(specs[name].signature)
            if name == "base":
                args += " /robot_driver/cmd_vel"
            return {"pid": pid, "ppid": 1, "sid": pid, "args": args}

        rows = [
            row_for(name, index)
            for index, name in enumerate(DRIVER_COMPONENTS, start=100)
        ]
        next_pid = 1000

        def fake_start(name: str) -> None:
            nonlocal next_pid
            rows.append(row_for(name, next_pid))
            next_pid += 1

        def fake_stop(name: str, *, include_external: bool) -> bool:
            del include_external
            before = len(rows)
            tokens = specs[name].signature
            rows[:] = [
                item
                for item in rows
                if not all(token in str(item["args"]) for token in tokens)
            ]
            return len(rows) != before

        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
                process_snapshot=lambda: rows,
                autonomous_ready_timeout_s=0.0,
            )
            with (
                patch.object(manager, "_start_component", side_effect=fake_start),
                patch.object(manager, "_stop_component", side_effect=fake_stop),
                patch.object(manager, "_best_effort_base_stop"),
                patch.object(manager, "_ros_runtime_status", return_value=_autonomous_runtime_ready()),
                patch("core.system_manager.time.sleep"),
            ):
                enabled = manager.enable(
                    "autonomous", confirmed=True, operator_ready=True
                )
                self.assertEqual(enabled["mode"], "autonomous")
                self.assertTrue(enabled["enabled"])
                self.assertTrue(enabled["components"]["control_authority"]["running"])

                disabled = manager.disable(
                    confirmed=True, operator_ready=True
                )
                self.assertEqual(disabled["mode"], "disabled")
                self.assertTrue(disabled["drivers_ready"])
                self.assertFalse(disabled["enabled"])
                self.assertTrue(disabled["components"]["control_authority"]["running"])

    def test_start_stop_requires_both_safety_confirmations(self):
        with self.assertRaisesRegex(ValueError, "现场安全"):
            _require_operator_confirmation(False, True)
        with self.assertRaisesRegex(ValueError, "扶稳双臂"):
            _require_operator_confirmation(True, False)
        with self.assertRaisesRegex(ValueError, "现场安全"):
            _require_operator_confirmation("true", True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "扶稳双臂"):
            _require_operator_confirmation(True, 1)  # type: ignore[arg-type]
        _require_operator_confirmation(True, True)

    def test_auxiliary_driver_failure_does_not_start_external_authority(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
            )
            attempted: list[str] = []

            def fake_start(name: str) -> None:
                attempted.append(name)
                if name == "camera":
                    raise RuntimeError("camera unavailable")

            with (
                patch.object(manager, "status", return_value={"mode": "disabled"}),
                patch.object(manager, "_is_running", return_value=False),
                patch.object(manager, "_start_component", side_effect=fake_start),
            ):
                result = manager.ensure_drivers_ready()

        self.assertEqual(
            attempted,
            [name for name in AUXILIARY_DRIVER_COMPONENTS if name != "camera_mount_tf"],
        )
        self.assertEqual(result["external_authority_missing"], ["control_authority"])
        self.assertEqual(
            result["auxiliary_start_failures"],
            {"camera": "camera unavailable"},
        )

    def test_zero_camera_mount_is_not_grasp_ready(self):
        with TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "calibration.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {"calibrated_at": None},
                        "static_transforms": [
                            {"name": "d435_mount", "xyz": [0, 0, 0], "rpy": [0, 0, 0]}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ready, reason = _camera_extrinsics_ready(path)
        self.assertFalse(ready)
        self.assertIn("禁止据此自动抓取", reason)

    def test_calibrated_camera_mount_builds_static_tf_component(self):
        with TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "calibration.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {"calibrated_at": "2026-08-31T10:00:00+08:00"},
                        "static_transforms": [
                            {
                                "name": "d435_mount",
                                "parent_frame": "openarm_body_link0",
                                "child_frame": "camera_link",
                                "xyz": [0.3, 0.1, 0.6],
                                "rpy": [0.0, 0.2, 0.0],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            spec = _camera_mount_component_spec(path)

        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.name, "camera_mount_tf")
        self.assertIn("__node:=tf_openarm_body_to_d435", spec.argv)
        self.assertIn("openarm_body_link0", spec.argv)
        self.assertIn("camera_link", spec.argv)

    def test_external_authority_is_observed_but_not_claimed_as_agent_mode(self):
        specs = default_component_specs()
        rows = [{"pid": 100, "ppid": 1, "sid": 100,
                 "args": " ".join(specs["control_authority"].signature)}]
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
                process_snapshot=lambda: rows,
            )
            with patch.object(
                manager,
                "_ros_runtime_status",
                return_value=_autonomous_runtime_ready(),
            ):
                status = manager.status()
        self.assertEqual(status["mode"], "disabled")
        self.assertFalse(status["teach_ready"])
        self.assertFalse(status["autonomous_ready"])
        self.assertFalse(status["auxiliary_drivers_ready"])
        self.assertTrue(
            any("不影响机械臂示教或重力补偿" in warning for warning in status["warnings"])
        )
        self.assertTrue(any("外部 ROS 进程" in warning for warning in status["warnings"]))

    def test_system_manager_rejects_teach_control_ownership(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
            )
            with self.assertRaisesRegex(RuntimeError, "归口到Creo Robot Service"):
                manager.enable("teach", confirmed=True, operator_ready=True)

    def test_autonomous_arm_tasks_are_ready_before_nav_localization(self):
        specs = default_component_specs()
        rows = []
        for index, name in enumerate(("control_authority", *MODE_COMPONENTS["autonomous"]), start=100):
            signature = " ".join(specs[name].signature)
            if name == "base":
                signature += " /robot_driver/cmd_vel"
            rows.append({"pid": index, "ppid": 1, "sid": index, "args": signature})
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
                process_snapshot=lambda: rows,
            )
            with patch.object(
                manager,
                "_ros_runtime_status",
                return_value=_autonomous_runtime_ready(navigation=False),
            ):
                status = manager.status()

        self.assertTrue(status["autonomous_ready"])
        self.assertFalse(status["navigation_ready"])

    def test_mode_wait_only_accepts_autonomous_readiness(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
                autonomous_ready_timeout_s=0.0,
            )
            with patch.object(
                manager,
                "status",
                return_value={"autonomous_ready": True},
            ):
                self.assertTrue(
                    manager._wait_for_mode_ready("autonomous")["autonomous_ready"]
                )
                with self.assertRaisesRegex(ValueError, "Creo Robot Service"):
                    manager._wait_for_mode_ready("teach")

    def test_failed_mode_readiness_rolls_back_every_requested_component(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
                autonomous_ready_timeout_s=0.0,
            )
            started: list[str] = []
            stopped: list[tuple[str, bool]] = []
            driver_ready_calls: list[bool] = []

            with (
                patch.object(manager, "status", return_value={"mode": "disabled"}),
                patch.object(manager, "_is_running", side_effect=lambda name: name == "control_authority"),
                patch.object(manager, "_start_component", side_effect=started.append),
                patch.object(
                    manager,
                    "_stop_component",
                    side_effect=lambda name, *, include_external: stopped.append(
                        (name, include_external)
                    )
                    or True,
                ),
                patch.object(
                    manager,
                    "ensure_drivers_ready",
                    side_effect=lambda: driver_ready_calls.append(True) or {},
                ),
                patch.object(
                    manager,
                    "_wait_for_mode_ready",
                    return_value={
                        "autonomous_ready": False,
                        "warnings": ["MoveIt action server is not ready"],
                    },
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "自主控制模式启动失败"):
                    manager.enable(
                        "autonomous",
                        confirmed=True,
                        operator_ready=True,
                    )

            self.assertEqual(
                started,
                list(
                    MODE_START_COMPONENTS["autonomous"]
                    + MODE_OPTIONAL_START_COMPONENTS["autonomous"]
                ),
            )
            self.assertEqual(
                stopped,
                [
                    (name, True)
                    for name in reversed(
                        MODE_START_COMPONENTS["autonomous"]
                        + MODE_OPTIONAL_START_COMPONENTS["autonomous"]
                    )
                ],
            )
            self.assertEqual(len(driver_ready_calls), 2)

    def test_nav2_start_failure_does_not_roll_back_autonomous_arm_mode(self):
        with TemporaryDirectory() as temporary_dir:
            manager = RobotSystemManager(
                repo_root=Path(temporary_dir),
                require_can=False,
            )
            stopped: list[str] = []

            def fake_start(name: str) -> None:
                if name == "nav2":
                    raise RuntimeError("map unavailable")

            with (
                patch.object(
                    manager,
                    "status",
                    side_effect=[{"mode": "disabled"}, {"mode": "autonomous"}],
                ),
                patch.object(manager, "ensure_drivers_ready", return_value={}),
                patch.object(manager, "_is_running", side_effect=lambda name: name == "control_authority"),
                patch.object(manager, "_start_component", side_effect=fake_start),
                patch.object(
                    manager,
                    "_stop_component",
                    side_effect=lambda name, *, include_external: stopped.append(name)
                    or True,
                ),
                patch.object(
                    manager,
                    "_wait_for_mode_ready",
                    return_value={"autonomous_ready": True},
                ),
            ):
                result = manager.enable(
                    "autonomous",
                    confirmed=True,
                    operator_ready=True,
                )

        self.assertEqual(result["optional_start_failures"], {"nav2": "map unavailable"})
        self.assertEqual(stopped, [])


if __name__ == "__main__":
    unittest.main()
