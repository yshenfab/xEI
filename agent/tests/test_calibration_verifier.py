import unittest

from robot_agent.config import AgentConfig
from robot_agent.calibration import CalibrationVerifier, StaticCalibrationProbe


class CalibrationVerifierTest(unittest.TestCase):
    def test_agent_config_loads_calibration_profile(self):
        config = AgentConfig.from_env(dry_run=True)

        self.assertEqual(config.calibration["profile_type"], "calibration")
        self.assertIn("static_transforms", config.calibration)
        self.assertEqual(config.calibration["frames"]["table_frame"], "table_frame")

    def test_default_profile_requires_first_time_calibration_values(self):
        config = AgentConfig.from_env(dry_run=True)

        report = CalibrationVerifier(config).run()

        self.assertFalse(report.ok)
        failures = {check.name for check in report.checks if check.status == "fail"}
        self.assertIn("calibration_profile", failures)
        self.assertIn("static_transforms", failures)
        self.assertIn("table_calibration", failures)

    def test_verified_profile_passes_with_matching_runtime_observations(self):
        config = AgentConfig(calibration=_valid_profile())
        probe = StaticCalibrationProbe(
            topic_names={
                "/camera/color/image_raw",
                "/camera/aligned_depth_to_color/image_raw",
                "/camera/color/camera_info",
                "/joint_states",
                "/tag_detections",
            },
            frame_names={
                "robot_base",
                "base_link",
                "tool0",
                "camera_color_optical_frame",
            },
            tag_ids={5},
            measurement_values={
                "table_height_m": 0.741,
                "slide_home_position_mm": 0.2,
            },
        )

        report = CalibrationVerifier(config, runtime_probe=probe).run()

        self.assertTrue(report.ok, report.to_dict())
        self.assertTrue(any(check.name == "table_height_measurement" and check.status == "ok" for check in report.checks))

    def test_missing_table_tag_fails_with_user_action(self):
        config = AgentConfig(calibration=_valid_profile())
        probe = StaticCalibrationProbe(
            topic_names={
                "/camera/color/image_raw",
                "/camera/aligned_depth_to_color/image_raw",
                "/camera/color/camera_info",
                "/joint_states",
                "/tag_detections",
            },
            frame_names={
                "robot_base",
                "base_link",
                "tool0",
                "camera_color_optical_frame",
            },
            tag_ids={8},
        )

        report = CalibrationVerifier(config, runtime_probe=probe).run()

        tag_check = next(check for check in report.checks if check.name == "table_tag")
        self.assertFalse(report.ok)
        self.assertEqual(tag_check.status, "fail")
        self.assertIn("visible", tag_check.user_action)


def _valid_profile():
    return {
        "enabled": True,
        "profile_type": "calibration",
        "metadata": {
            "robot": "openarm_mobile_lab",
            "site": "lab3090",
            "calibrated_at": "2026-06-02T10:00:00+08:00",
            "units": "meter_radian",
        },
        "frames": {
            "robot_base_frame": "robot_base",
            "table_frame": "table_frame",
        },
        "static_transforms": [
            {
                "name": "d435_mount",
                "parent_frame": "robot_base",
                "child_frame": "camera_link",
                "xyz": [0.30, 0.0, 0.60],
                "rpy": [0.0, 0.4, 0.0],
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
        "verification": {
            "tolerances": {
                "table_height_m": 0.02,
                "slide_home_mm": 2.0,
            },
            "required_topics": [
                "/camera/color/image_raw",
                "/camera/aligned_depth_to_color/image_raw",
                "/camera/color/camera_info",
                "/joint_states",
                "/tag_detections",
            ],
            "required_frames": [
                "robot_base",
                "base_link",
                "tool0",
                "camera_color_optical_frame",
            ],
        },
    }


if __name__ == "__main__":
    unittest.main()
