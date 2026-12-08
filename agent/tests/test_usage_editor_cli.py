from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.cli import main as runtime_main
from open.cli import main as open_main
from open.config import load_config_file


class UsageEditorCliTest(unittest.TestCase):
    def test_usage_edit_lists_adds_shows_and_deletes_usage_objects(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            _write_usage_profile(
                usage_profile,
                [
                    {
                        "name": "existing_rack",
                        "roles": ["place_target"],
                        "skills": [],
                        "metadata": {"description": "existing rack"},
                    }
                ],
            )

            with patch.dict("os.environ", {"ROBOT_AGENT_USAGE_PROFILE": str(usage_profile)}, clear=True):
                code, payload = _run_json(["usage-edit", "list", "--json"])
                self.assertEqual(code, 0)
                self.assertEqual(payload["object_count"], 1)
                self.assertEqual(payload["details"]["objects"][0]["name"], "existing_rack")

                code, payload = _run_json(
                    [
                        "usage-edit",
                        "upsert",
                        "demo_vial",
                        "--role",
                        "movable",
                        "--role",
                        "liquid_container",
                        "--skill",
                        "pick_up_object",
                        "--skill",
                        "move_object",
                        "--description",
                        "演示瓶",
                        "--metadata",
                        "capacity_ml=10",
                        "--metadata-json",
                        '{"material":"glass"}',
                        "--json",
                    ]
                )
                self.assertEqual(code, 0, payload)
                self.assertEqual(payload["action"], "add")
                self.assertEqual(payload["object"]["metadata"]["capacity_ml"], 10)
                self.assertEqual(payload["validation"]["ok"], True)

                profile = load_config_file(usage_profile)
                objects = profile["object_registry"]["objects"]
                self.assertIn("demo_vial", {item["name"] for item in objects})

                code, payload = _run_json(["usage-edit", "show", "demo_vial", "--json"])
                self.assertEqual(code, 0)
                self.assertEqual(payload["object"]["metadata"]["description"], "演示瓶")
                self.assertNotIn("aliases", payload["object"]["metadata"])
                self.assertNotIn("label", payload["object"]["metadata"])

                code, payload = _run_json(["usage-edit", "delete", "demo_vial", "--yes", "--json"])
                self.assertEqual(code, 0, payload)
                self.assertEqual(payload["action"], "delete")

                profile = load_config_file(usage_profile)
                self.assertNotIn(
                    "demo_vial",
                    {item["name"] for item in profile["object_registry"]["objects"]},
                )

    def test_usage_edit_dry_run_does_not_write(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            _write_usage_profile(usage_profile, [{"name": "existing_rack", "roles": ["place_target"], "skills": []}])

            with patch.dict("os.environ", {"ROBOT_AGENT_USAGE_PROFILE": str(usage_profile)}, clear=True):
                code, payload = _run_json(
                    [
                        "usage-edit",
                        "upsert",
                        "preview_object",
                        "--role",
                        "movable",
                        "--skill",
                        "pick_up_object",
                        "--dry-run",
                        "--json",
                    ]
                )

            self.assertEqual(code, 0, payload)
            self.assertTrue(payload["dry_run"])
            profile = load_config_file(usage_profile)
            self.assertNotIn(
                "preview_object",
                {item["name"] for item in profile["object_registry"]["objects"]},
            )

    def test_usage_edit_rejects_unknown_skills_before_writing(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            _write_usage_profile(usage_profile, [{"name": "existing_rack", "roles": ["place_target"], "skills": []}])

            with patch.dict("os.environ", {"ROBOT_AGENT_USAGE_PROFILE": str(usage_profile)}, clear=True):
                code, payload = _run_json(
                    [
                        "usage-edit",
                        "upsert",
                        "bad_object",
                        "--role",
                        "movable",
                        "--skill",
                        "not_a_real_skill",
                        "--json",
                    ]
                )

            self.assertEqual(code, 1)
            self.assertIn("unknown skill", payload["message"])
            profile = load_config_file(usage_profile)
            self.assertNotIn(
                "bad_object",
                {item["name"] for item in profile["object_registry"]["objects"]},
            )

    def test_usage_edit_rejects_removed_metadata_fields(self):
        with TemporaryDirectory() as tmp:
            usage_profile = Path(tmp) / "usage_profile.yaml"
            _write_usage_profile(usage_profile, [{"name": "existing_rack", "roles": ["place_target"], "skills": []}])

            with patch.dict("os.environ", {"ROBOT_AGENT_USAGE_PROFILE": str(usage_profile)}, clear=True):
                code, payload = _run_json(
                    [
                        "usage-edit",
                        "upsert",
                        "bad_object",
                        "--role",
                        "movable",
                        "--metadata",
                        "aliases=[\"demo\"]",
                        "--json",
                    ]
                )

            self.assertEqual(code, 1)
            self.assertIn("no longer supported", payload["message"])

    def test_calibration_wizard_json_cancel_is_machine_readable(self):
        with patch.dict("os.environ", {}, clear=True), patch("builtins.input", return_value="no"):
            code, payload = _run_json(["--calibration-wizard", "--json"], main_func=runtime_main)

        self.assertEqual(code, 1)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["message"], "wizard cancelled before editing calibration")


def _run_json(argv: list[str], *, main_func=open_main) -> tuple[int, dict]:
    output = io.StringIO()
    with redirect_stdout(output):
        code = main_func(argv)
    return code, json.loads(output.getvalue())


def _write_usage_profile(path: Path, objects: list[dict]) -> None:
    path.write_text(
        json.dumps(
            {
                "enabled": True,
                "profile_type": "scene_usage",
                "object_registry": {"objects": objects},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
