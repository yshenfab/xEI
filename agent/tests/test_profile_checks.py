import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from robot_agent.config import AgentConfig
from robot_agent.profile_checks import DevelopmentProfileChecker, UsageProfileChecker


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

    def test_development_checker_accepts_external_capability_binding(self):
        with TemporaryDirectory() as tmp:
            profile = _development_profile(capabilities={})
            profile["skill_bank"]["cross_scene_skills"]["weigh_object"] = {
                "description": "Weigh a world object using an external scale provider.",
                "owner": "external_device",
                "target": {"roles_any": ["movable"]},
                "args": {},
            }
            profile["skill_runtime_bindings"]["weigh_object"] = {
                "mode": "external_capability",
                "provider": "bench_scale",
                "capability": "weigh",
                "implemented": True,
            }
            profile["skill_preview_templates"]["weigh_object"] = {"zh": "称量{target}。"}
            profile["external_capabilities"] = {
                "bench_scale": {
                    "kind": "device",
                    "interface": "closed_core_provider",
                }
            }
            development_profile = Path(tmp) / "development_profile.yaml"
            development_profile.write_text(json.dumps(profile), encoding="utf-8")

            with patch.dict(
                "os.environ",
                {"ROBOT_AGENT_DEVELOPMENT_PROFILE": str(development_profile)},
                clear=True,
            ):
                report = DevelopmentProfileChecker(AgentConfig.from_env(dry_run=True)).run()

        self.assertTrue(report.ok, report.to_dict())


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
        "skill_runtime_bindings": {
            "move_object": {"mode": "builtin_skill", "skill": "move_object", "implemented": True}
        },
        "skill_preview_templates": {"move_object": {"zh": "移动{target}。"}},
        "external_capabilities": {},
    }


if __name__ == "__main__":
    unittest.main()
