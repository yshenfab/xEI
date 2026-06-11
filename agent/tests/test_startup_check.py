import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from robot_agent.config import AgentConfig
from robot_agent.startup_check import StartupChecker


class StartupCheckTest(unittest.TestCase):
    def test_default_startup_check_is_blocked_by_uncalibrated_profile(self):
        with patch.dict("os.environ", {}, clear=True):
            config = AgentConfig.from_env(dry_run=True)

        report = StartupChecker(config).run()

        self.assertFalse(report.ready)
        self.assertEqual(report.level, "not_ready")
        failures = {(check.group, check.name) for check in report.checks if check.status == "fail"}
        self.assertIn(("calibration", "calibration_profile"), failures)
        self.assertIn(("calibration", "table_calibration"), failures)

    def test_startup_check_is_ready_when_required_profiles_are_valid(self):
        with patch.dict("os.environ", {}, clear=True):
            base = AgentConfig.from_env(dry_run=False)
        config = replace(base, calibration=_valid_calibration_profile())

        report = StartupChecker(config).run()

        self.assertTrue(report.ready, report.to_dict())
        self.assertEqual(report.level, "needs_attention")
        self.assertFalse(any(check.status == "fail" for check in report.checks))

    def test_startup_check_reports_missing_config_file(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_calibration.yaml"
            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_CALIBRATION_PROFILE": str(missing)},
                clear=True,
            ):
                config = AgentConfig.from_env(dry_run=True)
                report = StartupChecker(config).run()

        failures = {(check.group, check.name) for check in report.checks if check.status == "fail"}
        self.assertIn(("config_files", "calibration_profile"), failures)


def _valid_calibration_profile():
    return {
        "enabled": True,
        "profile_type": "calibration",
        "metadata": {
            "calibrated_at": "2026-06-02T10:00:00+08:00",
            "units": "meter_radian",
        },
        "static_transforms": [
            {
                "name": "d435_mount",
                "parent_frame": "robot_base",
                "child_frame": "camera_link",
                "xyz": [0.25, 0.0, 0.55],
                "rpy": [0.0, 0.35, 0.0],
            }
        ],
        "camera": {
            "d435": {
                "parent_frame": "robot_base",
                "child_frame": "camera_link",
                "optical_frame": "camera_color_optical_frame",
                "depth_scale": 0.001,
            }
        },
        "table": {
            "primary_table": {
                "frame_id": "table_frame",
                "tag": {
                    "id": 5,
                    "size_m": 0.08,
                    "frame_id": "table_tag_5",
                    "tag_to_table": {
                        "xyz": [0.0, 0.0, 0.0],
                        "rpy": [0.0, 0.0, 0.0],
                    },
                },
                "plane": {
                    "height_m": 0.74,
                    "normal": [0.0, 0.0, 1.0],
                },
                "bounds": {
                    "x": [-0.6, 0.6],
                    "y": [-0.4, 0.4],
                    "z": [0.0, 0.5],
                },
            }
        },
        "linear_slide": {
            "frame_id": "linear_slide",
            "home_position_mm": 0.0,
            "min_position_mm": -350.0,
            "max_position_mm": 90.0,
            "axis": [0.0, 0.0, 1.0],
        },
        "scene_origin": {
            "enabled": True,
            "frame_id": "map",
            "pose": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
        },
        "workspace": {
            "x": [0.15, 0.85],
            "y": [-0.45, 0.45],
            "z": [0.02, 0.75],
        },
    }


if __name__ == "__main__":
    unittest.main()
