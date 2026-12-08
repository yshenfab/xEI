import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from perception.offline_object_modeling.installer import run_install


class CliInstallTest(unittest.TestCase):
    def test_install_blocks_unapproved_object_capture_quality_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            (model_dir / "report.json").write_text(
                json.dumps(
                    {
                        "object_name": "warning_object",
                        "object_capture": {
                            "quality": {"automatic_install_allowed": False}
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "quality gate has warnings"):
                run_install(
                    SimpleNamespace(
                        model_dir=str(model_dir),
                        object_name=None,
                        allow_quality_warning=False,
                    )
                )

    def test_install_blocks_unapproved_parametric_quality_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            (model_dir / "report.json").write_text(
                json.dumps(
                    {
                        "backend": "parametric",
                        "object_name": "warning_vessel",
                        "quality": {"automatic_install_allowed": False},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "quality gate has warnings"):
                run_install(
                    SimpleNamespace(
                        model_dir=str(model_dir),
                        object_name=None,
                        allow_quality_warning=False,
                    )
                )

    def test_install_copies_assets_and_updates_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "outputs" / "cup_001"
            model_dir.mkdir(parents=True)
            (model_dir / "object_mesh.ply").write_text("mesh", encoding="utf-8")
            (model_dir / "object_clean.ply").write_text("cloud", encoding="utf-8")
            (model_dir / "object_frame.json").write_text(
                json.dumps({"T_foundationpose_from_mesh": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}),
                encoding="utf-8",
            )
            (model_dir / "object.json").write_text(
                json.dumps({"template": "beaker", "units": "millimetres"}),
                encoding="utf-8",
            )
            (model_dir / "object_collision.ply").write_text(
                "collision", encoding="utf-8"
            )
            (model_dir / "object_registration.ply").write_text(
                "registration", encoding="utf-8"
            )
            (model_dir / "report.json").write_text(
                json.dumps({"object_name": "cup_001"}, ensure_ascii=False),
                encoding="utf-8",
            )
            usage_profile = root / "agent" / "open" / "profiles" / "usage_profile.yaml"
            usage_profile.parent.mkdir(parents=True)
            usage_profile.write_text(
                json.dumps({"enabled": True, "object_registry": {"objects": []}}, ensure_ascii=False),
                encoding="utf-8",
            )
            service_config = root / "service.local.json"
            service_config.write_text(
                json.dumps({"foundationpose": {"object_mesh_root": "/models"}, "objects": []}, ensure_ascii=False),
                encoding="utf-8",
            )

            with redirect_stdout(StringIO()):
                result = run_install(
                    SimpleNamespace(
                        model_dir=str(model_dir),
                        object_name=None,
                        asset_root=str(root / "agent" / "assets" / "object_models"),
                        mesh_file="object_mesh.ply",
                        point_cloud_file="object_clean.ply",
                        overwrite=False,
                        update_usage_profile=str(usage_profile),
                        usage_asset_prefix="assets/object_models",
                        skip_usage_check=False,
                        foundationpose_root=str(root / "foundationpose_meshes"),
                        foundationpose_config=str(service_config),
                        role=["movable"],
                        skill=["pick_up_object"],
                        metadata=["capacity_ml=250"],
                        json=False,
                    )
                )

            self.assertEqual(result, 0)
            asset_dir = root / "agent" / "assets" / "object_models" / "cup_001"
            self.assertEqual((asset_dir / "object_mesh.ply").read_text(encoding="utf-8"), "mesh")
            self.assertEqual((asset_dir / "object_clean.ply").read_text(encoding="utf-8"), "cloud")
            self.assertTrue((asset_dir / "object_frame.json").is_file())
            self.assertTrue((asset_dir / "object.json").is_file())
            self.assertTrue((asset_dir / "object_collision.ply").is_file())
            self.assertTrue((asset_dir / "object_registration.ply").is_file())
            self.assertTrue((asset_dir / "install_report.json").exists())
            self.assertEqual(
                (root / "foundationpose_meshes" / "cup_001" / "object_mesh.ply").read_text(encoding="utf-8"),
                "mesh",
            )
            self.assertTrue(
                (root / "foundationpose_meshes" / "cup_001" / "object_frame.json").is_file()
            )

            usage = json.loads(usage_profile.read_text(encoding="utf-8"))
            usage_object = usage["object_registry"]["objects"][0]
            self.assertEqual(usage_object["name"], "cup_001")
            self.assertEqual(usage_object["mesh_path"], "assets/object_models/cup_001/object_mesh.ply")
            self.assertEqual(usage_object["point_cloud_path"], "assets/object_models/cup_001/object_clean.ply")
            self.assertNotIn("label", usage_object["metadata"])
            self.assertNotIn("aliases", usage_object["metadata"])
            self.assertEqual(usage_object["metadata"]["capacity_ml"], 250)

            install_report = json.loads((asset_dir / "install_report.json").read_text(encoding="utf-8"))
            self.assertTrue(install_report["usage_check"]["ok"])

            service = json.loads(service_config.read_text(encoding="utf-8"))
            service_object = service["objects"][0]
            self.assertEqual(service_object["name"], "cup_001")
            self.assertEqual(service_object["mesh_path"], "cup_001/object_mesh.ply")
            self.assertEqual(
                service_object["mesh_transform_path"],
                "cup_001/object_frame.json",
            )


if __name__ == "__main__":
    unittest.main()
