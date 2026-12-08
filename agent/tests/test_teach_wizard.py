from __future__ import annotations

import argparse
import csv
import io
import json
import math
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from core.gui import teach_wizard
from core.gui.teach_wizard import main
from open.config import load_config_file


class TeachWizardTest(unittest.TestCase):
    def test_public_cli_uses_explicit_session_commands(self):
        parser = teach_wizard._build_parser()
        subparsers = next(
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )

        self.assertIn("session", subparsers.choices)
        self.assertNotIn("record", subparsers.choices)
        self.assertNotIn("run", subparsers.choices)
        session_parser = subparsers.choices["session"]
        actions = next(
            action
            for action in session_parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        self.assertEqual(
            set(actions.choices),
            {"start", "record", "finish", "status", "cancel"},
        )

    def test_paths_uses_object_skill_defaults(self):
        with TemporaryDirectory() as temporary_dir:
            code, payload = _run_json(
                [
                    "paths",
                    "--object",
                    "handled_beaker_250ml",
                    "--skill",
                    "pick_up_object",
                    "--data-dir",
                    temporary_dir,
                    "--json",
                ]
            )

        self.assertEqual(code, 0, payload)
        self.assertTrue(
            payload["directory"].endswith(
                "handled_beaker_250ml/pick_up_object"
            )
        )
        self.assertTrue(payload["csv"].endswith("waypoints.csv"))
        self.assertTrue(payload["annotation"].endswith("annotation.yaml"))

    def test_phase_order_comes_from_registered_skill_not_old_annotation(self):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            annotation = root / "annotation.yaml"
            annotation.write_text(
                json.dumps(
                    {
                        "object": "beaker",
                        "skill": "custom_skill",
                        "waypoints": [
                            {"index": 0, "phase": "stale_old_phase"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            development_profile = root / "development_profile.yaml"
            development_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "profile_type": "system_development",
                        "skill_action_bindings": {
                            "custom_skill": {
                                "action_template": "custom_drag_teach",
                                "implemented": True,
                                "teaching": {
                                    "default_phases": ["approach", "act"]
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=False,
            ):
                phases = teach_wizard._resolve_record_phases(
                    argparse.Namespace(phase=[]),
                    annotation,
                )

        self.assertEqual(phases, [{"phase": "approach"}, {"phase": "act"}])

    def test_pose_capture_saves_image_camera_info_and_annotation(self):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)

            def fake_image_capture(topic, output_path, *, timeout_s):
                del timeout_s
                self.assertEqual(topic, "/camera/camera/color/image_raw")
                output_path.write_bytes(b"png")

            def fake_camera_info_capture(topic, output_path, *, timeout_s):
                del timeout_s
                self.assertEqual(topic, "/camera/camera/color/camera_info")
                output_path.write_text(
                    json.dumps({"fx": 1, "fy": 1, "cx": 0, "cy": 0}),
                    encoding="utf-8",
                )

            with patch.object(
                teach_wizard,
                "_capture_ros_image",
                side_effect=fake_image_capture,
            ), patch.object(
                teach_wizard,
                "_capture_ros_camera_info",
                side_effect=fake_camera_info_capture,
            ), patch.object(
                teach_wizard,
                "capture_mat_object_pose",
                return_value={
                    "frame_id": "robot_base",
                    "x": 0.4,
                    "y": 0.1,
                    "z": 0.09,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 1.57,
                },
            ), patch.object(
                teach_wizard,
                "_camera_pose_for_capture",
                return_value={
                    "x": 0.3,
                    "y": 0.0,
                    "z": 0.6,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                },
            ):
                code, payload = _run_json(
                    [
                        "pose-capture",
                        "--object",
                        "handled_beaker_250ml",
                        "--skill",
                        "pick_up_object",
                        "--data-dir",
                        temporary_dir,
                        "--arm",
                        "right",
                        "--object-z",
                        "0.09",
                        "--json",
                    ]
                )

            teach_dir = root / "handled_beaker_250ml" / "pick_up_object"
            annotation = load_config_file(teach_dir / "annotation.yaml")

        self.assertEqual(code, 0, payload)
        self.assertEqual(annotation["object"], "handled_beaker_250ml")
        self.assertEqual(annotation["skill"], "pick_up_object")
        self.assertEqual(annotation["object_pose_at_teach"]["frame_id"], "robot_base")

    def test_session_start_cli_dispatches_selected_skill_and_arm(self):
        manager = MagicMock()
        manager.start.return_value = {
            "ok": True,
            "status": "teaching",
            "current_phase": "pick_approach_pose",
        }
        with TemporaryDirectory() as temporary_dir, patch(
            "core.gui.teach_session.TeachSessionManager",
            return_value=manager,
        ) as manager_type:
            state_file = str(Path(temporary_dir) / "active.json")
            code, payload = _run_json(
                [
                    "session",
                    "start",
                    "--object",
                    "handled_beaker_250ml",
                    "--skill",
                    "pick_up_object",
                    "--variant",
                    "demo_v1",
                    "--arm",
                    "right",
                    "--state-file",
                    state_file,
                    "--json",
                ]
            )

        self.assertEqual(code, 0, payload)
        manager_type.assert_called_once_with(state_path=Path(state_file))
        manager.start.assert_called_once_with(
            {
                "object": "handled_beaker_250ml",
                "skill": "pick_up_object",
                "variant": "demo_v1",
                "data_dir": None,
                "arm": "right",
                "service_prefix": "/openarm_drag_teach",
            }
        )
        self.assertEqual(payload["command"], "session start")

    def test_session_record_and_finish_are_distinct_cli_commands(self):
        manager = MagicMock()
        manager.record.return_value = {"ok": True, "captured_count": 1}
        manager.finish.return_value = {"ok": True, "status": "ready"}
        with TemporaryDirectory() as temporary_dir, patch(
            "core.gui.teach_session.TeachSessionManager",
            return_value=manager,
        ):
            state_file = str(Path(temporary_dir) / "active.json")
            record_code, _ = _run_json(
                [
                    "session",
                    "record",
                    "--state-file",
                    state_file,
                    "--json",
                ]
            )
            finish_code, _ = _run_json(
                [
                    "session",
                    "finish",
                    "--state-file",
                    state_file,
                    "--json",
                ]
            )

        self.assertEqual(record_code, 0)
        self.assertEqual(finish_code, 0)
        manager.record.assert_called_once_with()
        manager.finish.assert_called_once_with()

    def test_configure_recorder_closes_gate_before_switching_csv(self):
        completed = subprocess.CompletedProcess(
            args=["ros2"], returncode=0, stdout="Successful", stderr=""
        )
        with patch.object(
            teach_wizard.subprocess,
            "run",
            return_value=completed,
        ) as run:
            teach_wizard._configure_existing_recorder_output(
                "/openarm_drag_teach",
                Path("/tmp/teach.csv"),
                "right",
            )

        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(
            commands,
            [
                [
                    "ros2",
                    "param",
                    "set",
                    "/openarm_drag_teach",
                    "recording_active",
                    "false",
                ],
                [
                    "ros2",
                    "param",
                    "set",
                    "/openarm_drag_teach",
                    "recording_phase",
                    '""',
                ],
                [
                    "ros2",
                    "param",
                    "set",
                    "/openarm_drag_teach",
                    "output_file_policy",
                    '"resume"',
                ],
                [
                    "ros2",
                    "param",
                    "set",
                    "/openarm_drag_teach",
                    "output_file",
                    '"/tmp/teach.csv"',
                ],
                [
                    "ros2",
                    "param",
                    "set",
                    "/openarm_drag_teach",
                    "recording_arm",
                    '"right"',
                ],
            ],
        )

    def test_phase_gate_is_opened_and_closed_in_safe_order(self):
        with patch.object(teach_wizard, "_set_ros_parameter") as set_parameter:
            teach_wizard._set_existing_recorder_phase(
                "/openarm_drag_teach",
                "pick_pose",
                active=True,
            )
            teach_wizard._set_existing_recorder_phase(
                "/openarm_drag_teach",
                None,
                active=False,
            )

        self.assertEqual(
            [call.args[1:] for call in set_parameter.call_args_list],
            [
                ("recording_phase", '"pick_pose"'),
                ("recording_active", "true"),
                ("recording_active", "false"),
                ("recording_phase", '""'),
            ],
        )

    def test_recorder_control_record_calls_bottom_service(self):
        calls = []

        def fake_call(service_prefix, name, *, check_success, echo=True):
            calls.append((service_prefix, name, check_success, echo))
            return True

        with patch.object(teach_wizard, "_call_service", side_effect=fake_call):
            code, payload = _run_json(
                [
                    "recorder",
                    "record",
                    "--service-prefix",
                    "/custom_drag_teach",
                    "--json",
                ]
            )

        self.assertEqual(code, 0, payload)
        self.assertEqual(calls, [("/custom_drag_teach", "record", True, False)])

    def test_recorder_record_can_require_managed_teach_mode(self):
        with patch.object(
            teach_wizard,
            "_require_managed_teach_mode",
            return_value={"ok": True, "mode": "teach", "teach_ready": True},
        ) as require_mode, patch.object(
            teach_wizard,
            "_call_service",
            return_value=True,
        ):
            code, payload = _run_json(
                ["recorder", "record", "--require-drag-mode", "--json"]
            )

        self.assertEqual(code, 0, payload)
        require_mode.assert_called_once_with()

    def test_record_service_timeout_accepts_verified_csv_write(self):
        output = Path("/tmp/verified-teach.csv")
        with patch.object(
            teach_wizard,
            "_recorder_output_file",
            return_value=output,
        ), patch.object(
            teach_wizard,
            "_file_signature",
            return_value=(10, 20),
        ), patch.object(
            teach_wizard.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(["ros2"], 8.0),
        ), patch.object(
            teach_wizard,
            "_wait_for_file_change",
            return_value=True,
        ):
            ok = teach_wizard._call_service(
                "/openarm_drag_teach",
                "record",
                check_success=True,
                echo=False,
            )

        self.assertTrue(ok)

    def test_camera_info_from_ros_echo_accepts_yaml_document_separator(self):
        camera_info = teach_wizard._camera_info_from_ros_echo(
            """
header:
  frame_id: camera_color_optical_frame
height: 720
width: 1280
k: [910.0, 0.0, 640.0, 0.0, 910.0, 360.0, 0.0, 0.0, 1.0]
d: [0.1, 0.2]
---
"""
        )

        self.assertEqual(camera_info["frame_id"], "camera_color_optical_frame")
        self.assertEqual(camera_info["width"], 1280)
        self.assertAlmostEqual(camera_info["fx"], 910.0)
        self.assertEqual(camera_info["distortion"], [0.1, 0.2])

    def test_apply_patch_only_generates_patch(self):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            teach_dir = root / "handled_beaker_250ml" / "pick_up_object"
            teach_dir.mkdir(parents=True)
            csv_path = teach_dir / "waypoints.csv"
            annotation_path = teach_dir / "annotation.yaml"
            _write_csv(csv_path)
            annotation_path.write_text(
                json.dumps(
                    {
                        "object": "handled_beaker_250ml",
                        "object_mobility": "movable",
                        "object_pose_source": "teach_mat_apriltag",
                        "skill": "pick_up_object",
                        "arm": "right",
                        "object_pose_at_teach": {
                            "frame_id": "robot_base",
                            "x": 1.0,
                            "y": 2.0,
                            "z": 0.5,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": math.pi / 2.0,
                        },
                        "waypoints": [{"index": 0, "phase": "pick_pose"}],
                    }
                ),
                encoding="utf-8",
            )

            code, payload = _run_json(
                [
                    "apply",
                    "--object",
                    "handled_beaker_250ml",
                    "--skill",
                    "pick_up_object",
                    "--data-dir",
                    temporary_dir,
                    "--patch-only",
                    "--format",
                    "json",
                    "--json",
                ]
            )
            patch_payload = json.loads(
                (teach_dir / "patch.yaml").read_text(encoding="utf-8")
            )

        self.assertEqual(code, 0, payload)
        obj = patch_payload["object_registry"]["objects"][0]
        offset = obj["metadata"]["taught_skill_offsets"]["pick_up_object"][
            "pick_pose"
        ]
        self.assertEqual(obj["name"], "handled_beaker_250ml")
        self.assertAlmostEqual(offset["x"], 1.0)
        self.assertAlmostEqual(offset["y"], 0.0)


def _run_json(argv: list[str]) -> tuple[int, dict]:
    output = io.StringIO()
    errors = io.StringIO()
    with redirect_stdout(output), redirect_stderr(errors):
        code = main(argv)
    return code, json.loads(output.getvalue())


def _write_csv(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "index",
                "phase",
                "arm",
                "stamp_sec",
                "stamp_nanosec",
                "base_frame",
                "tip_frame",
                "x",
                "y",
                "z",
                "qx",
                "qy",
                "qz",
                "qw",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "index": 0,
                "phase": "pick_pose",
                "arm": "right",
                "stamp_sec": 0,
                "stamp_nanosec": 0,
                "base_frame": "robot_base",
                "tip_frame": "tool0",
                "x": 1.0,
                "y": 3.0,
                "z": 0.5,
                "qx": 0.0,
                "qy": 0.0,
                "qz": math.sin(math.pi / 4.0),
                "qw": math.cos(math.pi / 4.0),
            }
        )


if __name__ == "__main__":
    unittest.main()
