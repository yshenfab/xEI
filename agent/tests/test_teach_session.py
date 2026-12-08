from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from core.gui.teach_session import TeachSessionManager
from open.config import load_config_file


def _write_annotation(path: Path, *, arm: str = "right") -> None:
    path.write_text(
        json.dumps(
            {
                "object": "beaker",
                "skill": "pick_up_object",
                "arm": arm,
                "object_mobility": "movable",
                "object_pose_source": "teach_mat_apriltag",
                "object_pose_at_teach": {
                    "frame_id": "openarm_body_link0",
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )


def _append_sample(
    path: Path,
    *,
    index: int,
    phase: str,
    arm: str = "right",
    joint8: float = 0.02,
) -> None:
    header = [
        "session_id",
        "index",
        "phase",
        "arm",
        "base_frame",
        "x",
        "y",
        "z",
        "qx",
        "qy",
        "qz",
        "qw",
        "joint8",
    ]
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "session_id": "session",
                "index": index,
                "phase": phase,
                "arm": arm,
                "base_frame": "openarm_body_link0",
                "x": 0.4 + index * 0.01,
                "y": 0.0,
                "z": 0.2,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "qw": 1.0,
                "joint8": joint8,
            }
        )


class TeachSessionManagerTest(unittest.TestCase):
    def test_each_phase_accepts_multiple_manual_waypoints(self):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            teach_dir = root / "beaker" / "pick_up_object" / "v1"
            teach_dir.mkdir(parents=True)
            annotation_path = teach_dir / "annotation.yaml"
            _write_annotation(annotation_path)
            configured: list[Path] = []
            phase_state = {"name": "", "active": False}
            applied: list[object] = []

            def set_phase(_prefix: str, phase: str | None, *, active: bool) -> None:
                phase_state["name"] = phase or ""
                phase_state["active"] = active

            def record(_prefix: str) -> bool:
                self.assertTrue(phase_state["active"])
                _append_sample(
                    configured[0],
                    index=len(TeachSessionManager._recorded_indices(configured[0])),
                    phase=str(phase_state["name"]),
                )
                return True

            manager = TeachSessionManager(
                mode_guard=lambda: {"ok": True, "mode": "teach", "teach_ready": True},
                configure_teach=lambda _prefix, path, _arm: configured.append(path),
                set_phase=set_phase,
                record_point=record,
                apply_teach=lambda args: applied.append(args)
                or {"ok": True, "message": "applied", "profile": "/tmp/profile.yaml"},
            )
            args = {
                "object": "beaker",
                "skill": "pick_up_object",
                "variant": "v1",
                "arm": "right",
                "dataDir": str(root),
                "phases": ["approach", "grasp"],
            }

            started = manager.start(args)
            self.assertEqual(started["current_phase"], "approach")
            self.assertEqual(started["captured_count"], 0)
            self.assertEqual(manager.status()["captured_count"], 0)

            manager.record()
            second_point = manager.record()
            self.assertEqual(second_point["current_phase_waypoint_count"], 2)
            first_finished = manager.finish()
            self.assertEqual(first_finished["status"], "ready")
            self.assertEqual(first_finished["current_phase"], "grasp")

            manager.start(args)
            self.assertEqual(
                configured,
                [(teach_dir / "waypoints.csv").resolve()] * 2,
            )
            manager.record()
            completed = manager.finish()
            self.assertEqual(completed["status"], "complete")
            self.assertEqual(completed["captured_count"], 3)
            self.assertEqual(len(applied), 1)

            annotation = load_config_file(annotation_path)
            self.assertEqual(
                [(item["index"], item["phase"]) for item in annotation["waypoints"]],
                [(0, "approach"), (1, "approach"), (2, "grasp")],
            )

    def test_status_never_records_automatically(self):
        with TemporaryDirectory() as temporary_dir:
            manager = TeachSessionManager(mock=True)
            manager.start(
                {
                    "object": "mock_object",
                    "skill": "mock_skill",
                    "variant": "manual",
                    "arm": "right",
                    "dataDir": temporary_dir,
                    "phases": ["one"],
                }
            )
            self.assertEqual(manager.status()["captured_count"], 0)
            self.assertEqual(manager.status()["captured_count"], 0)
            self.assertEqual(manager.record()["captured_count"], 1)

    def test_phase_cannot_finish_without_manual_waypoint(self):
        with TemporaryDirectory() as temporary_dir:
            manager = TeachSessionManager(mock=True)
            manager.start(
                {
                    "object": "mock_object",
                    "skill": "mock_skill",
                    "arm": "left",
                    "dataDir": temporary_dir,
                    "phases": ["one"],
                }
            )
            with self.assertRaisesRegex(RuntimeError, "还没有示教点"):
                manager.finish()

    def test_leaving_teach_mode_cancels_unfinished_skill(self):
        with TemporaryDirectory() as temporary_dir:
            manager = TeachSessionManager(mock=True)
            manager.start(
                {
                    "object": "mock_object",
                    "skill": "mock_skill",
                    "arm": "left",
                    "dataDir": temporary_dir,
                    "phases": ["one", "two"],
                }
            )
            manager.record()
            manager.finish()
            cancelled = manager.finish_active()
            self.assertIsNotNone(cancelled)
            assert cancelled is not None
            self.assertEqual(cancelled["status"], "cancelled")

    def test_state_file_allows_separate_cli_processes(self):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            state_path = root / "active.json"
            first = TeachSessionManager(mock=True, state_path=state_path)
            first.start(
                {
                    "object": "mock_object",
                    "skill": "mock_skill",
                    "arm": "right",
                    "dataDir": str(root),
                    "phases": ["one"],
                }
            )
            restored = TeachSessionManager(mock=True, state_path=state_path)
            restored.record()
            self.assertEqual(restored.status()["captured_count"], 1)

    def test_start_requires_explicit_arm(self):
        with TemporaryDirectory() as temporary_dir:
            manager = TeachSessionManager(mock=True)
            with self.assertRaisesRegex(ValueError, "左臂或右臂"):
                manager.start(
                    {
                        "object": "mock_object",
                        "skill": "mock_skill",
                        "dataDir": temporary_dir,
                        "phases": ["one"],
                    }
                )


if __name__ == "__main__":
    unittest.main()
