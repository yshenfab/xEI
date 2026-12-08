import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from core.execution.moveit_executor import MoveItExecutor
from core.perception.operation_parameter_planner import OperationParameterPlanner
from core.runtime.embodied_skill_runtime import EmbodiedSkillRuntime
from open.teaching.teach_csv_importer import apply_teach_patch, import_teach_csv
from open.types import SkillCall, SkillPlan, WorldObject


class TeachCsvImporterTest(unittest.TestCase):
    def test_importer_converts_waypoint_to_object_relative_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "teach.csv"
            annotation_path = root / "teach.annotation.json"
            _write_csv(
                csv_path,
                [
                    {
                        "index": 0,
                        "arm": "right",
                        "x": 1.0,
                        "y": 3.0,
                        "z": 0.5,
                        **_quat_z(math.pi / 2.0),
                    }
                ],
            )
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

            result = import_teach_csv(csv_path, annotation_path)

        patch_object = result.patch["object_registry"]["objects"][0]
        offset = patch_object["metadata"]["taught_skill_offsets"]["pick_up_object"]["pick_pose"]
        pose_source = patch_object["metadata"]["taught_pose_sources"]["pick_up_object"]["pick_pose"]
        self.assertEqual(patch_object["name"], "handled_beaker_250ml")
        self.assertAlmostEqual(offset["x"], 1.0)
        self.assertAlmostEqual(offset["y"], 0.0)
        self.assertAlmostEqual(offset["z"], 0.0)
        self.assertAlmostEqual(offset["yaw"], 0.0)
        self.assertEqual(offset["source_index"], 0)
        self.assertEqual(pose_source["object_mobility"], "movable")
        self.assertEqual(pose_source["object_pose_source"], "teach_mat_apriltag")
        self.assertEqual(pose_source["frame_id"], "robot_base")

    def test_importer_groups_target_reference_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "teach.csv"
            annotation_path = root / "teach.annotation.json"
            _write_csv(
                csv_path,
                [
                    {
                        "index": 1,
                        "arm": "right",
                        "x": 2.0,
                        "y": 0.1,
                        "z": 0.2,
                        **_quat_z(0.0),
                    }
                ],
            )
            annotation_path.write_text(
                json.dumps(
                    {
                        "object": "dropper_bottle_125ml",
                        "object_mobility": "movable",
                        "object_pose_source": "teach_mat_apriltag",
                        "skill": "transfer_liquid",
                        "arm": "right",
                        "object_pose_at_teach": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        "object_poses_at_teach": {
                            "handled_beaker_250ml": {"x": 2.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                        },
                        "object_pose_sources_at_teach": {
                            "handled_beaker_250ml": {
                                "object_mobility": "movable",
                                "object_pose_source": "teach_mat_apriltag",
                            }
                        },
                        "waypoints": [{"index": 1, "phase": "pour_pose", "reference_object": "handled_beaker_250ml"}],
                    }
                ),
                encoding="utf-8",
            )

            result = import_teach_csv(csv_path, annotation_path)

        patch_object = result.patch["object_registry"]["objects"][0]
        offset = patch_object["metadata"]["taught_target_offsets"]["transfer_liquid"]["pour_pose"]
        self.assertEqual(patch_object["name"], "handled_beaker_250ml")
        self.assertAlmostEqual(offset["x"], 0.0)
        self.assertAlmostEqual(offset["y"], 0.1)
        self.assertAlmostEqual(offset["z"], 0.2)

    def test_importer_rejects_v3_csv_phase_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "teach.csv"
            annotation_path = root / "teach.annotation.json"
            _write_csv(
                csv_path,
                [
                    {
                        "format_version": 3,
                        "index": 0,
                        "phase": "wrong_phase",
                        "arm": "right",
                        "x": 1.0,
                        "y": 0.0,
                        "z": 0.0,
                        **_quat_z(0.0),
                    }
                ],
            )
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
                            "x": 0.0,
                            "y": 0.0,
                            "z": 0.0,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": 0.0,
                        },
                        "waypoints": [
                            {"index": 0, "phase": "pick_pose", "arm": "right"}
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "does not match"):
                import_teach_csv(csv_path, annotation_path)

    def test_importer_rejects_foundationpose_for_movable_teach_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "teach.csv"
            annotation_path = root / "teach.annotation.json"
            _write_csv(
                csv_path,
                [
                    {
                        "index": 0,
                        "arm": "right",
                        "x": 1.0,
                        "y": 0.0,
                        "z": 0.0,
                        **_quat_z(0.0),
                    }
                ],
            )
            annotation_path.write_text(
                json.dumps(
                    {
                        "object": "handled_beaker_250ml",
                        "object_mobility": "movable",
                        "object_pose_source": "foundationpose",
                        "skill": "pick_up_object",
                        "arm": "right",
                        "object_pose_at_teach": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        "waypoints": [{"index": 0, "phase": "pick_pose"}],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "movable objects must use"):
                import_teach_csv(csv_path, annotation_path)

    def test_importer_allows_foundationpose_for_immovable_teach_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "teach.csv"
            annotation_path = root / "teach.annotation.json"
            _write_csv(
                csv_path,
                [
                    {
                        "index": 0,
                        "arm": "right",
                        "x": 0.1,
                        "y": 0.2,
                        "z": 0.3,
                        **_quat_z(0.0),
                    }
                ],
            )
            annotation_path.write_text(
                json.dumps(
                    {
                        "object": "fixed_button_panel",
                        "object_mobility": "immovable",
                        "object_pose_source": "foundationpose",
                        "skill": "press_button",
                        "arm": "right",
                        "object_pose_at_teach": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        "waypoints": [{"index": 0, "phase": "press_pose"}],
                    }
                ),
                encoding="utf-8",
            )

            result = import_teach_csv(csv_path, annotation_path)

        patch_object = result.patch["object_registry"]["objects"][0]
        pose_source = patch_object["metadata"]["taught_pose_sources"]["press_button"]["press_pose"]
        self.assertEqual(patch_object["name"], "fixed_button_panel")
        self.assertEqual(pose_source["object_mobility"], "immovable")
        self.assertEqual(pose_source["object_pose_source"], "foundationpose")

    def test_importer_rejects_object_pose_frame_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "teach.csv"
            annotation_path = root / "teach.annotation.json"
            _write_csv(
                csv_path,
                [
                    {
                        "index": 0,
                        "arm": "right",
                        "base_frame": "robot_base",
                        "x": 1.0,
                        "y": 0.0,
                        "z": 0.0,
                        **_quat_z(0.0),
                    }
                ],
            )
            annotation_path.write_text(
                json.dumps(
                    {
                        "object": "handled_beaker_250ml",
                        "object_mobility": "movable",
                        "object_pose_source": "teach_mat_apriltag",
                        "skill": "pick_up_object",
                        "arm": "right",
                        "object_pose_at_teach": {
                            "frame_id": "camera_color_optical_frame",
                            "x": 0.0,
                            "y": 0.0,
                            "z": 0.0,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": 0.0,
                        },
                        "waypoints": [{"index": 0, "phase": "pick_pose"}],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "does not match CSV base_frame"):
                import_teach_csv(csv_path, annotation_path)

    def test_operation_parameter_planner_turns_taught_offsets_into_current_skill_args(self):
        obj = WorldObject(
            name="handled_beaker_250ml",
            pose={"x": 10.0, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": math.pi / 2.0},
            skills=["pick_up_object"],
            roles=["movable"],
            metadata={
                "taught_skill_offsets": {
                    "pick_up_object": {
                        "pick_pose": {"x": 1.0, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                    }
                }
            },
        )

        enriched = OperationParameterPlanner().enrich([obj])[0]

        pick_pose = enriched.metadata["skill_args"]["pick_up_object"]["pick_pose"]
        self.assertAlmostEqual(pick_pose["x"], 10.0)
        self.assertAlmostEqual(pick_pose["y"], 1.0)
        self.assertAlmostEqual(pick_pose["z"], 0.6)
        self.assertAlmostEqual(pick_pose["yaw"], math.pi / 2.0)

    def test_importer_preserves_alpha_gripper_position_for_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "teach.csv"
            annotation_path = root / "teach.annotation.json"
            _write_csv(
                csv_path,
                [
                    {
                        "index": 0,
                        "arm": "right",
                        "x": 1.0,
                        "y": 3.0,
                        "z": 0.5,
                        "joint8": 0.031,
                        **_quat_z(math.pi / 2.0),
                    }
                ],
            )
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

            result = import_teach_csv(csv_path, annotation_path)

        patch_object = result.patch["object_registry"]["objects"][0]
        gripper = patch_object["metadata"]["taught_skill_gripper_positions"][
            "pick_up_object"
        ]["pick_pose"]
        self.assertAlmostEqual(gripper["position"], 0.031)
        self.assertEqual(gripper["source_index"], 0)
        self.assertEqual(gripper["arm"], "right")

        obj = WorldObject(
            name="handled_beaker_250ml",
            pose={
                "x": 10.0,
                "y": 0.0,
                "z": 0.5,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
            skills=["pick_up_object"],
            roles=["movable"],
            metadata=patch_object["metadata"],
        )
        enriched = OperationParameterPlanner().enrich([obj])[0]
        pick_args = enriched.metadata["skill_args"]["pick_up_object"]
        self.assertAlmostEqual(pick_args["gripper_positions"]["pick_pose"], 0.031)
        self.assertAlmostEqual(pick_args["pick_pose_gripper_position"], 0.031)

    def test_operation_parameter_planner_accepts_press_phase_aliases(self):
        obj = WorldObject(
            name="fixed_button_panel",
            pose={"x": 1.0, "y": 2.0, "z": 0.3, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            skills=["press"],
            roles=["screen_target"],
            metadata={
                "taught_skill_offsets": {
                    "press": {
                        "press_pose": {"x": 0.02, "y": 0.01, "z": 0.03, "roll": 0.0, "pitch": 1.57, "yaw": 0.0}
                    }
                }
            },
        )

        enriched = OperationParameterPlanner().enrich([obj])[0]

        press_args = enriched.metadata["skill_args"]["press"]
        self.assertAlmostEqual(press_args["press_pose"]["x"], 1.02)
        self.assertAlmostEqual(press_args["press_pose"]["y"], 2.01)
        self.assertAlmostEqual(press_args["press_pose"]["z"], 0.33)
        self.assertIn("tap_pose", press_args)

    def test_multi_waypoint_phase_reaches_runtime_in_recorded_order(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            csv_path = root / "waypoints.csv"
            annotation_path = root / "annotation.json"
            samples = [
                ("pick_approach_pose", 0.10, 0.30, 0.040),
                ("pick_pose", 0.11, 0.18, 0.030),
                ("pick_pose", 0.12, 0.15, 0.020),
                ("pick_lift_pose", 0.12, 0.35, 0.020),
            ]
            _write_csv(
                csv_path,
                [
                    {
                        "index": index,
                        "phase": phase,
                        "arm": "right",
                        "x": x,
                        "y": 0.0,
                        "z": z,
                        "joint8": gripper,
                        **_quat_z(0.0),
                    }
                    for index, (phase, x, z, gripper) in enumerate(samples)
                ],
            )
            annotation_path.write_text(
                json.dumps(
                    {
                        "object": "demo_tube",
                        "object_mobility": "movable",
                        "object_pose_source": "teach_mat_apriltag",
                        "skill": "pick_up_object",
                        "arm": "right",
                        "object_pose_at_teach": {
                            "frame_id": "robot_base",
                            "x": 0.0,
                            "y": 0.0,
                            "z": 0.0,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": 0.0,
                        },
                        "waypoints": [
                            {
                                "index": index,
                                "phase": phase,
                                "arm": "right",
                            }
                            for index, (phase, *_rest) in enumerate(samples)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            imported = import_teach_csv(csv_path, annotation_path)

        patch_object = imported.patch["object_registry"]["objects"][0]
        recorded_phase = patch_object["metadata"][
            "taught_skill_phase_trajectories"
        ]["pick_up_object"]["pick_pose"]
        self.assertEqual([point["source_index"] for point in recorded_phase], [1, 2])

        current = WorldObject(
            name="demo_tube",
            pose={
                "x": 0.40,
                "y": 0.10,
                "z": 0.05,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
            skills=["pick_up_object"],
            roles=["movable"],
            metadata=patch_object["metadata"],
        )
        enriched = OperationParameterPlanner().enrich([current])[0]
        compiled = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True)).compile(
            SkillPlan(
                [
                    SkillCall(
                        owner="arm",
                        target="demo_tube",
                        skill="pick_up_object",
                        arm_side="right",
                    )
                ]
            ),
            [enriched],
        )[0]
        phase_moves = [
            goal
            for goal in compiled.motion_goals
            if goal.action == "move_to"
            and goal.metadata.get("source_phase") == "pick_pose"
        ]
        phase_gripper = [
            goal
            for goal in compiled.motion_goals
            if goal.action == "set_gripper"
            and goal.metadata.get("source_phase") == "pick_pose"
        ]
        self.assertEqual(len(phase_moves), 2)
        self.assertEqual(len(phase_gripper), 2)
        self.assertEqual(
            [round(goal.pose["x"], 3) for goal in phase_moves],
            [0.51, 0.52],
        )
        self.assertEqual(
            [goal.gripper_position for goal in phase_gripper],
            [0.03, 0.02],
        )
        self.assertTrue(
            all(goal.metadata["arm_side"] == "right" for goal in phase_moves)
        )

    def test_recorded_csv_reaches_agent_runtime_as_current_object_motion(self):
        """Dry-run acceptance path: recorder CSV -> profile -> Agent runtime goals."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "waypoints.csv"
            annotation_path = root / "annotation.json"
            phases = [
                ("pick_approach_pose", 0.10, 0.0, 0.30, 0.04),
                ("pick_pose", 0.10, 0.0, 0.15, 0.02),
                ("pick_lift_pose", 0.10, 0.0, 0.35, 0.02),
            ]
            _write_csv(
                csv_path,
                [
                    {
                        "index": index,
                        "arm": "right",
                        "x": x,
                        "y": y,
                        "z": z,
                        "joint8": gripper,
                        **_quat_z(0.0),
                    }
                    for index, (_phase, x, y, z, gripper) in enumerate(phases)
                ],
            )
            annotation_path.write_text(
                json.dumps(
                    {
                        "object": "demo_tube",
                        "object_mobility": "movable",
                        "object_pose_source": "teach_mat_apriltag",
                        "skill": "pick_up_object",
                        "arm": "right",
                        "object_pose_at_teach": {
                            "frame_id": "robot_base",
                            "x": 0.0,
                            "y": 0.0,
                            "z": 0.0,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": 0.0,
                        },
                        "waypoints": [
                            {"index": index, "phase": phase, "arm": "right"}
                            for index, (phase, *_rest) in enumerate(phases)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            imported = import_teach_csv(csv_path, annotation_path)

        profile = apply_teach_patch(
            {
                "object_registry": {
                    "objects": [
                        {
                            "name": "demo_tube",
                            "roles": ["movable"],
                            "skills": ["pick_up_object"],
                        }
                    ]
                }
            },
            imported.patch,
        )
        saved = profile["object_registry"]["objects"][0]
        current = WorldObject(
            name="demo_tube",
            pose={"x": 0.40, "y": 0.10, "z": 0.05, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            skills=saved["skills"],
            roles=saved["roles"],
            metadata=saved["metadata"],
        )
        enriched = OperationParameterPlanner().enrich([current])[0]
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        compiled = runtime.compile(
            SkillPlan([SkillCall(owner="arm", target="demo_tube", skill="pick_up_object", arm_side="right")]),
            [enriched],
        )[0]

        motion_by_phase = {
            goal.metadata.get("source_phase", goal.metadata.get("phase")): goal
            for goal in compiled.motion_goals
        }
        self.assertAlmostEqual(motion_by_phase["pick_down"].pose["x"], 0.50)
        self.assertAlmostEqual(motion_by_phase["pick_down"].pose["z"], 0.20)
        self.assertAlmostEqual(motion_by_phase["pick_pose"].gripper_position, 0.02)
        self.assertEqual(motion_by_phase["pick_pose"].metadata["arm_side"], "right")


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "index",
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
    ]
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            complete = {
                "stamp_sec": 0,
                "stamp_nanosec": 0,
                "base_frame": "robot_base",
                "tip_frame": "tool0",
                **row,
            }
            writer.writerow(complete)


def _quat_z(yaw: float) -> dict[str, float]:
    return {
        "qx": 0.0,
        "qy": 0.0,
        "qz": math.sin(yaw / 2.0),
        "qw": math.cos(yaw / 2.0),
    }


if __name__ == "__main__":
    unittest.main()
