import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from open.config import AgentConfig
from open.profile_checks import DevelopmentProfileChecker, UsageProfileChecker


class ProfileChecksTest(unittest.TestCase):
    def test_usage_summary_only_lists_scene_usage_objects(self):
        with patch.dict("os.environ", {}, clear=True):
            config = AgentConfig.from_env(dry_run=True)

        summary = UsageProfileChecker(config).summary()
        usage_names = [str(item["name"]) for item in config.object_registry.get("objects", [])]

        self.assertEqual(summary["objects"], usage_names)
        self.assertNotIn("camera", summary["objects"])
        self.assertNotIn("linear_slide", summary["objects"])
        self.assertNotIn("mobile_base", summary["objects"])

    def test_usage_checker_rejects_engineering_sections(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            usage_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "profile_type": "scene_usage",
                        "ros2_config": {"camera": {"depth_scale": 0.001}},
                        "object_registry": {
                            "objects": [
                                {
                                    "name": "profile_object",
                                    "skills": ["pick"],
                                    "roles": ["movable"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict("os.environ", {"ROBOT_AGENT_USAGE_PROFILE": str(usage_profile)}, clear=True):
                report = UsageProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertFalse(report.ok)
        self.assertIn("usage_scope", {check.name for check in report.checks if check.status == "fail"})

    def test_usage_checker_rejects_unknown_object_skill(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            usage_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "profile_type": "scene_usage",
                        "object_registry": {
                            "objects": [
                                {
                                    "name": "profile_object",
                                    "skills": ["unknown_skill"],
                                    "roles": ["movable"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict("os.environ", {"ROBOT_AGENT_USAGE_PROFILE": str(usage_profile)}, clear=True):
                report = UsageProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertFalse(report.ok)
        self.assertIn("usage_skills", {check.name for check in report.checks if check.status == "fail"})

    def test_usage_checker_rejects_removed_object_metadata_fields(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            usage_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "profile_type": "scene_usage",
                        "object_registry": {
                            "objects": [
                                {
                                    "name": "profile_object",
                                    "skills": [],
                                    "roles": ["movable"],
                                    "metadata": {"label": "Profile object", "aliases": ["demo"]},
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict("os.environ", {"ROBOT_AGENT_USAGE_PROFILE": str(usage_profile)}, clear=True):
                report = UsageProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertFalse(report.ok)
        self.assertIn("usage_metadata", {check.name for check in report.checks if check.status == "fail"})

    def test_usage_checker_rejects_object_skill_without_runtime_binding(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            usage_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "profile_type": "scene_usage",
                        "object_registry": {
                            "objects": [
                                {
                                    "name": "profile_object",
                                    "skills": ["move_object"],
                                    "roles": ["movable"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            development_profile = Path(tmp) / "development_profile.yaml"
            profile = _development_profile(capabilities={})
            profile["skill_action_bindings"] = {}
            development_profile.write_text(json.dumps(profile), encoding="utf-8")

            with patch.dict(
                "os.environ",
                {
                    "ROBOT_AGENT_USAGE_PROFILE": str(usage_profile),
                    "ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile),
                },
                clear=True,
            ):
                report = UsageProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertFalse(report.ok)
        self.assertIn("usage_skill_action_bindings", {check.name for check in report.checks if check.status == "fail"})

    def test_development_checker_accepts_default_profile(self):
        with patch.dict("os.environ", {}, clear=True):
            report = DevelopmentProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertTrue(report.ok, report.to_dict())

    def test_development_checker_rejects_unknown_generated_skill(self):
        with TemporaryDirectory() as tmp:
            development_profile = Path(tmp) / "development_profile.yaml"
            development_profile.write_text(
                json.dumps(
                    _development_profile(
                        capabilities={
                            "operation_parameter_planner": {
                                "enabled": True,
                                "generates": ["unknown_skill"],
                            }
                        }
                    )
                ),
                encoding="utf-8",
            )

            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=True,
            ):
                report = DevelopmentProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertFalse(report.ok)
        self.assertIn(
            "development_generated_skills",
            {check.name for check in report.checks if check.status == "fail"},
        )

    def test_development_checker_rejects_missing_skill_bank(self):
        with TemporaryDirectory() as tmp:
            development_profile = Path(tmp) / "development_profile.yaml"
            development_profile.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "profile_type": "system_development",
                        "capabilities": {},
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=True,
            ):
                report = DevelopmentProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertFalse(report.ok)
        self.assertIn(
            "development_skill_bank",
            {check.name for check in report.checks if check.status == "fail"},
        )

    def test_development_checker_accepts_skill_action_binding(self):
        with TemporaryDirectory() as tmp:
            profile = _development_profile(capabilities={})
            profile["skill_bank"]["cross_scene_skills"]["open_screw_cap"] = {
                "description": "Open a screw cap by rotating it around its cap axis.",
                "owner": "arm",
                "target": {"roles_any": ["movable"]},
                "args": {},
            }
            profile["skill_action_bindings"]["open_screw_cap"] = {
                "action_template": "twist_control",
                "implemented": True,
                "teaching": {
                    "default_phases": [
                        "twist_approach_pose",
                        "twist_pose",
                        "twist_retract_pose",
                    ]
                },
            }
            profile["skill_preview_templates"]["open_screw_cap"] = {"zh": "拧开{target}。"}
            development_profile = Path(tmp) / "development_profile.yaml"
            development_profile.write_text(json.dumps(profile), encoding="utf-8")

            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=True,
            ):
                report = DevelopmentProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertTrue(report.ok, report.to_dict())

    def test_development_checker_accepts_unified_skills_section(self):
        with TemporaryDirectory() as tmp:
            profile = {
                "enabled": True,
                "profile_type": "system_development",
                "capabilities": {
                    "operation_parameter_planner": {
                        "generates": ["move_object"],
                    }
                },
                "skills": {
                    "move_object": {
                        "description": "Move an object.",
                        "owner": "arm",
                        "target": {"roles_any": ["movable"]},
                        "args": {
                            "destination": {
                                "type": "object",
                                "required": True,
                                "roles_any": ["surface"],
                            }
                        },
                        "execution": {
                            "action_template": "move_object",
                        },
                        "teaching": {
                            "required": True,
                            "phases": [
                                "pick_approach_pose",
                                "pick_pose",
                                "pick_lift_pose",
                            ],
                        },
                        "preview": {"zh": "移动{target}。"},
                    }
                },
                "recipe_bank": {},
                "external_capabilities": {},
            }
            development_profile = Path(tmp) / "development_profile.yaml"
            development_profile.write_text(json.dumps(profile), encoding="utf-8")

            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=True,
            ):
                config = AgentConfig.from_env(dry_run=True)
                report = DevelopmentProfileChecker(config).run()

        self.assertTrue(report.ok, report.to_dict())
        self.assertIn("move_object", config.skill_bank["cross_scene_skills"])
        self.assertEqual(config.skill_action_bindings["move_object"]["action_template"], "move_object")
        self.assertEqual(
            config.skill_action_bindings["move_object"]["operation_parameters"]["kind"],
            "move_object",
        )
        self.assertEqual(config.skill_action_bindings["move_object"]["teaching"]["default_phases"][0], "pick_approach_pose")
        self.assertEqual(config.skill_preview_templates["move_object"]["zh"], "移动{target}。")

    def test_development_checker_requires_teaching_phases_for_teachable_skill(self):
        with TemporaryDirectory() as tmp:
            profile = _development_profile(capabilities={})
            profile["skill_action_bindings"]["move_object"] = {
                "action_template": "move_object",
                "implemented": True,
                "operation_parameters": {"enabled": True, "kind": "move_object"},
            }
            development_profile = Path(tmp) / "development_profile.yaml"
            development_profile.write_text(json.dumps(profile), encoding="utf-8")

            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=True,
            ):
                report = DevelopmentProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertFalse(report.ok)
        self.assertIn(
            "development_teaching_phases",
            {check.name for check in report.checks if check.status == "fail"},
        )

    def test_development_checker_warns_for_args_outside_action_template_schema(self):
        with TemporaryDirectory() as tmp:
            profile = {
                "enabled": True,
                "profile_type": "system_development",
                "capabilities": {},
                "skills": {
                    "twist_control": {
                        "description": "Twist a control.",
                        "owner": "arm",
                        "target": {"roles_any": ["rotary_control"]},
                        "args": {
                            "angle_deg": {"type": "number", "required": False},
                            "dwell_ms": {"type": "number", "required": False},
                        },
                        "execution": {"action_template": "twist_control"},
                        "teaching": {"required": True, "phases": ["twist_pose"]},
                        "preview": {"zh": "旋转{target}。"},
                    },
                    "open_screw_cap": {
                        "description": "Open a screw cap.",
                        "owner": "arm",
                        "target": {"roles_any": ["closure"]},
                        "args": {
                            "angle_deg": {"type": "number", "required": False},
                            "torque_nm": {"type": "number", "required": False},
                        },
                        "execution": {"action_template": "twist_control"},
                        "teaching": {"required": True, "phases": ["twist_pose"]},
                        "preview": {"zh": "拧开{target}。"},
                    },
                },
                "recipe_bank": {},
                "external_capabilities": {},
            }
            development_profile = Path(tmp) / "development_profile.yaml"
            development_profile.write_text(json.dumps(profile), encoding="utf-8")

            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=True,
            ):
                report = DevelopmentProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        warnings = {check.name: check for check in report.checks if check.status == "warn"}
        self.assertIn("development_skill_args", warnings)
        self.assertEqual(
            warnings["development_skill_args"].details["unknown_args"]["open_screw_cap"]["unknown_args"],
            ["torque_nm"],
        )


def _development_profile(*, capabilities: dict) -> dict:
    return {
        "enabled": True,
        "profile_type": "system_development",
        "capabilities": capabilities,
        "skill_bank": {
            "cross_scene_skills": {
                "move_object": {
                    "description": "Move an object.",
                    "owner": "arm",
                    "target": {"roles_any": ["movable"]},
                    "args": {
                        "destination": {
                            "type": "object",
                            "required": True,
                            "roles_any": ["surface"],
                        }
                    },
                }
            },
            "domain_skill_banks": {},
        },
        "skill_action_bindings": {
            "move_object": {
                "action_template": "move_object",
                "implemented": True,
                "teaching": {
                    "default_phases": [
                        "pick_approach_pose",
                        "pick_pose",
                        "pick_lift_pose",
                        "place_approach_pose",
                        "place_pose",
                        "place_retreat_pose",
                    ]
                },
            }
        },
        "skill_preview_templates": {"move_object": {"zh": "移动{target}。"}},
        "external_capabilities": {},
    }


if __name__ == "__main__":
    unittest.main()
