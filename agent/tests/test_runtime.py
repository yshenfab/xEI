import math
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from open.config import AgentConfig
from core.execution.moveit_executor import MoveItExecutor
from core.execution.executor_factory import build_motion_executor_router
from core.execution.ros2_agent_node import _side_to_int
from core.execution.executor_router import MotionExecutorRouter
from core.execution.camera_executor import CameraCaptureExecutor, CameraExecutorConfig
from core.execution.io_adapter import DigitalIOAdapter
from core.execution.nav2_executor import (
    Nav2Executor,
    Nav2ExecutorConfig,
    RelativeBaseRequest,
)
from core.execution.base_command_policy import sanitize_planar_twist
from core.execution.moveit_parameters import validate_moveit_tuning
from core.execution.slide_executor import RosSlideExecutor, RosSlideExecutorConfig
from core.perception.operation_parameter_planner import OperationParameterPlanner
from core.runtime.embodied_skill_runtime import EmbodiedSkillRuntime, SkillRuntimeError
from core.runtime.frames import FrameTransformer, compose_pose, normalize_pose
from core.runtime.safety import RuntimeSafetyGate, RuntimeSafetyLimits
from core.runtime.skills import MotionGoal, transform_object_offset
from open.types import RobotState, SkillCall, SkillPlan, WorldObject
from core.perception.world_grounding.schemas import CameraInfo, RGBDFrame


class RuntimeTest(unittest.TestCase):
    def test_frame_composition_applies_full_3d_rotation(self):
        result = compose_pose(
            {
                "x": 1.0,
                "y": 2.0,
                "z": 3.0,
                "roll": math.pi / 2.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
            {"x": 0.0, "y": 1.0, "z": 0.0},
        )

        self.assertAlmostEqual(result["x"], 1.0)
        self.assertAlmostEqual(result["y"], 2.0)
        self.assertAlmostEqual(result["z"], 4.0)
        self.assertAlmostEqual(result["roll"], math.pi / 2.0)

    def test_frame_transform_rejects_typos_non_finite_values_and_empty_frames(self):
        for pose in ({"yaaw": 0.0}, {"x": float("nan")}, {"x": True}):
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                normalize_pose(pose)
        with self.assertRaises(ValueError):
            FrameTransformer("")

    def test_skill_templates_reject_malformed_pose_arguments_before_motion(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="source",
                pose={"x": 0.4, "y": 0.0, "z": 0.2},
                skills=["pick", "grasp_body"],
                roles=["movable"],
            )
        ]

        invalid_calls = [
            SkillCall(
                owner="arm",
                target="source",
                skill="pick",
                args={"pick_pose": {"x": 0.4, "yaaw": 0.0}},
            ),
            SkillCall(
                owner="arm",
                target="source",
                skill="grasp_body",
                args={"body_grasp_offset": "use default"},
            ),
            SkillCall(
                owner="arm",
                target="source",
                skill="pick",
                args={"settle_ms": True},
            ),
        ]
        for call in invalid_calls:
            with self.subTest(args=call.args), self.assertRaises(ValueError):
                runtime.compile(SkillPlan([call]), world)

    def test_transform_object_offset_rotates_xy_by_yaw(self):
        pose = {"x": 1.0, "y": 2.0, "z": 3.0, "roll": 0.0, "pitch": 0.0, "yaw": 1.57079632679}
        result = transform_object_offset(pose, {"x": 1.0, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.0})

        self.assertEqual(round(result["x"], 4), 1.0)
        self.assertEqual(round(result["y"], 4), 3.0)
        self.assertEqual(result["z"], 3.5)

    def test_transform_object_offset_uses_full_3d_orientation(self):
        result = transform_object_offset(
            {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": math.pi / 2.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
            {
                "x": 0.0,
                "y": 1.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
        )

        self.assertAlmostEqual(result["x"], 0.0)
        self.assertAlmostEqual(result["y"], 0.0)
        self.assertAlmostEqual(result["z"], 1.0)

    def test_skill_pose_and_gripper_values_reject_booleans(self):
        world = [
            WorldObject(
                name="source",
                pose={"x": 0.4, "y": 0.0, "z": 0.2},
                skills=["pick"],
                roles=["movable"],
            )
        ]
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))

        with self.assertRaisesRegex(ValueError, "non-numeric"):
            runtime.compile(
                SkillPlan(
                    [
                        SkillCall(
                            owner="arm",
                            target="source",
                            skill="pick",
                            args={"pick_pose": {"x": True}},
                        )
                    ]
                ),
                world,
            )
        with self.assertRaisesRegex(ValueError, "gripper position"):
            runtime.compile(
                SkillPlan(
                    [
                        SkillCall(
                            owner="arm",
                            target="source",
                            skill="pick",
                            args={"pick_pose_gripper_position": True},
                        )
                    ]
                ),
                world,
            )

    def test_runtime_compiles_transfer_into_robot_frame_motion_goals(self):
        frame_transformer = FrameTransformer()
        frame_transformer.add_static_transform(
            "camera_frame",
            "robot_base",
            {"x": 0.3, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True), frame_transformer=frame_transformer)
        world = [
            WorldObject(name="source_object", frame_id="camera_frame", pose={"x": 0.1, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, skills=["transfer"], roles=["movable"]),
            WorldObject(name="destination_object", frame_id="robot_base", pose={"x": 0.5, "y": 0.2, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, skills=["place"], roles=["surface", "place_target"]),
        ]
        plan = SkillPlan([SkillCall(owner="arm", target="source_object", skill="transfer", args={"destination": "destination_object"})])

        compiled = runtime.compile(plan, world)

        self.assertEqual(len(compiled), 1)
        self.assertEqual(compiled[0].motion_goals[0].pose["x"], 0.4)
        self.assertEqual(compiled[0].resolved_args["target_pose"]["x"], 0.5)

    def test_runtime_maps_semantic_skill_to_action_template(self):
        runtime = EmbodiedSkillRuntime(
            MoveItExecutor(dry_run=True),
            skill_action_bindings={
                "open_screw_cap": {
                    "action_template": "twist_control",
                    "default_args": {"angle_deg": 45},
                }
            },
        )
        world = [
            WorldObject(
                name="cap",
                pose={"x": 0.4, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["open_screw_cap"],
                roles=["closure"],
            )
        ]
        plan = SkillPlan([SkillCall(owner="arm", target="cap", skill="open_screw_cap")])

        compiled = runtime.compile(plan, world)

        self.assertEqual(compiled[0].skill_call.skill, "twist_control")
        self.assertEqual(compiled[0].resolved_args["angle_deg"], 45)

    def test_runtime_attaches_arm_side_to_motion_goals(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(name="twist_target_object", pose={"x": 0.5, "y": 0.2, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, skills=["twist"], roles=["valve"])
        ]
        plan = SkillPlan([SkillCall(owner="arm", target="twist_target_object", skill="twist", arm_side="left")])

        compiled = runtime.compile(plan, world)

        self.assertEqual(compiled[0].resolved_args["arm_side"], "left")
        self.assertEqual(compiled[0].motion_goals[0].metadata["arm_side"], "left")

    def test_runtime_uses_perception_skill_args_for_grasp_body(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="target_container",
                pose={"x": 0.4, "y": 0.1, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["grasp_body"],
                roles=["movable"],
                metadata={
                    "skill_args": {
                        "grasp_body": {
                            "body_approach_offset": {"x": 0.0, "y": -0.1, "z": 0.2, "pitch": 1.2},
                            "body_grasp_offset": {"x": 0.0, "y": -0.05, "z": 0.03, "pitch": 1.2},
                            "lift_pose": {"x": 0.4, "y": 0.0, "z": 0.55, "roll": 0.0, "pitch": 1.2, "yaw": 0.0},
                        }
                    }
                },
            )
        ]

        compiled = runtime.compile(SkillPlan([SkillCall(owner="arm", target="target_container", skill="grasp_body")]), world)
        goals = compiled[0].motion_goals

        self.assertAlmostEqual(goals[0].pose["y"], 0.0)
        self.assertAlmostEqual(goals[0].pose["z"], 0.4)
        self.assertAlmostEqual(goals[2].pose["y"], 0.05)
        self.assertAlmostEqual(goals[4].pose["z"], 0.55)

        overridden = runtime.compile(
            SkillPlan(
                [
                    SkillCall(
                        owner="arm",
                        target="target_container",
                        skill="grasp_body",
                        args={"body_grasp_offset": {"y": 0.2, "z": 0.05}},
                    )
                ]
            ),
            world,
        )

        self.assertAlmostEqual(overridden[0].motion_goals[2].pose["y"], 0.3)
        self.assertAlmostEqual(overridden[0].motion_goals[2].pose["z"], 0.25)

    def test_runtime_uses_perception_pick_pose_when_available(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="source_object",
                pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["pick"],
                roles=["movable"],
                metadata={
                    "perception_args": {
                        "pick": {
                            "pick_approach_pose": {"x": 0.42, "y": 0.03, "z": 0.32, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "pick_pose": {"x": 0.42, "y": 0.03, "z": 0.18, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "pick_lift_pose": {"x": 0.42, "y": 0.03, "z": 0.36, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        }
                    }
                },
            )
        ]

        compiled = runtime.compile(SkillPlan([SkillCall(owner="arm", target="source_object", skill="pick")]), world)
        goals = compiled[0].motion_goals

        self.assertEqual(goals[1].action, "move_to")
        self.assertAlmostEqual(goals[1].pose["z"], 0.18)
        self.assertEqual(goals[4].action, "move_to")
        self.assertAlmostEqual(goals[4].pose["z"], 0.36)

    def test_runtime_replays_taught_gripper_position_for_pick_pose(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="source_object",
                pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["pick"],
                roles=["movable"],
                metadata={
                    "skill_args": {
                        "pick": {
                            "pick_approach_pose": {"x": 0.42, "y": 0.03, "z": 0.32, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "pick_pose": {"x": 0.42, "y": 0.03, "z": 0.18, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "pick_lift_pose": {"x": 0.42, "y": 0.03, "z": 0.36, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "gripper_positions": {"pick_pose": 0.031},
                        }
                    }
                },
            )
        ]

        compiled = runtime.compile(
            SkillPlan([SkillCall(owner="arm", target="source_object", skill="pick", arm_side="right")]),
            world,
        )
        goals = compiled[0].motion_goals
        actions = [goal.action for goal in goals]
        set_goals = [goal for goal in goals if goal.action == "set_gripper"]

        self.assertNotIn("close_gripper", actions)
        self.assertEqual(len(set_goals), 1)
        self.assertAlmostEqual(set_goals[0].gripper_position, 0.031)
        self.assertEqual(set_goals[0].metadata["source_phase"], "pick_pose")
        self.assertEqual(set_goals[0].metadata["arm_side"], "right")

    def test_runtime_uses_target_operation_args_for_transfer_place(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="source_object",
                pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["transfer"],
                roles=["movable"],
                metadata={
                    "perception_args": {
                        "pick_pose": {"x": 0.4, "y": 0.0, "z": 0.18, "roll": 0.0, "pitch": 1.57, "yaw": 0.0}
                    }
                },
            ),
            WorldObject(
                name="destination_object",
                pose={"x": 0.5, "y": 0.2, "z": 0.08, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["place"],
                roles=["surface", "place_target"],
                metadata={
                    "target_perception_args": {
                        "place_pose": {"x": 0.52, "y": 0.22, "z": 0.12, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        "place_approach_pose": {"x": 0.52, "y": 0.22, "z": 0.28, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                    }
                },
            ),
        ]

        compiled = runtime.compile(
            SkillPlan([SkillCall(owner="arm", target="source_object", skill="transfer", args={"destination": "destination_object"})]),
            world,
        )
        goals = compiled[0].motion_goals

        self.assertEqual(goals[1].action, "move_to")
        self.assertAlmostEqual(goals[1].pose["z"], 0.18)
        self.assertEqual(goals[5].action, "move_to")
        self.assertAlmostEqual(goals[5].pose["z"], 0.28)
        self.assertEqual(goals[6].action, "move_to")
        self.assertAlmostEqual(goals[6].pose["x"], 0.52)

    def test_runtime_uses_insert_target_operation_args(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="insert_tool_object",
                pose={"x": 0.3, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["insert_electrode"],
                roles=["movable", "insert_tool"],
            ),
            WorldObject(
                name="target_container",
                pose={"x": 0.5, "y": 0.1, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["place"],
                roles=["insert_target", "reaction_vessel"],
                metadata={
                    "target_skill_args": {
                        "insert_electrode": {
                            "target_pose": {"x": 0.52, "y": 0.11, "z": 0.2, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "insert_approach_pose": {"x": 0.52, "y": 0.11, "z": 0.36, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "insert_depth": 0.035,
                        }
                    }
                },
            ),
        ]

        compiled = runtime.compile(
            SkillPlan([SkillCall(owner="arm", target="insert_tool_object", skill="insert_electrode", args={"destination": "target_container"})]),
            world,
        )
        goals = compiled[0].motion_goals

        self.assertAlmostEqual(compiled[0].resolved_args["target_pose"]["x"], 0.52)
        self.assertAlmostEqual(compiled[0].resolved_args["insert_depth"], 0.035)
        self.assertAlmostEqual(goals[5].pose["z"], 0.36)
        insert_goal = next(
            goal for goal in goals if (goal.metadata or {}).get("phase") == "insert"
        )
        self.assertEqual(insert_goal.relative["z"], -0.035)

    def test_runtime_uses_pour_and_controlled_transfer_operation_args(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        bottle = WorldObject(
            name="target_container",
            pose={"x": 0.5, "y": 0.1, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            skills=["place"],
            roles=["reaction_vessel", "liquid_container"],
            metadata={
                "target_skill_args": {
                    "pour_bottle": {
                        "target_pose": {"x": 0.5, "y": 0.1, "z": 0.18, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        "pour_approach_pose": {"x": 0.5, "y": 0.1, "z": 0.34, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        "pour_pose": {"x": 0.5, "y": 0.1, "z": 0.26, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                    },
                    "transfer_liquid": {
                        "target_pose": {"x": 0.5, "y": 0.1, "z": 0.18, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        "dispense_approach_pose": {"x": 0.5, "y": 0.1, "z": 0.31, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        "dispense_pose": {"x": 0.5, "y": 0.1, "z": 0.23, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        "dispense_retract_pose": {"x": 0.5, "y": 0.1, "z": 0.31, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                    },
                }
            },
        )
        world = [
            WorldObject(
                name="liquid_source_object",
                pose={"x": 0.3, "y": -0.1, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["pour_bottle"],
                roles=["movable", "liquid_source"],
                metadata={"skill_args": {"pour_bottle": {"angle_deg": 100.0}}},
            ),
            WorldObject(
                name="dispenser_object",
                pose={"x": 0.4, "y": -0.2, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["transfer_liquid"],
                roles=["liquid_dispenser"],
                metadata={"pump_do": 3},
            ),
            bottle,
        ]

        pour = runtime.compile(
            SkillPlan([SkillCall(owner="arm", target="liquid_source_object", skill="pour_bottle", args={"destination": "target_container", "return_to_source": False})]),
            world,
        )[0].motion_goals
        controlled = runtime.compile(
            SkillPlan([SkillCall(owner="arm", target="dispenser_object", skill="transfer_liquid", args={"destination": "target_container"})]),
            world,
        )[0].motion_goals

        self.assertAlmostEqual(pour[5].pose["z"], 0.34)
        self.assertAlmostEqual(pour[6].pose["z"], 0.26)
        self.assertAlmostEqual(pour[7].relative["roll"], math.radians(100.0))
        self.assertAlmostEqual(controlled[0].pose["z"], 0.31)
        self.assertAlmostEqual(controlled[1].pose["z"], 0.23)
        self.assertEqual(controlled[2].io["channel"], 3)
        self.assertAlmostEqual(controlled[-1].pose["z"], 0.31)

    def test_runtime_does_not_guess_dropper_actuator_channel(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="dropper_object",
                pose={"x": 0.3, "y": -0.1, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                roles=["movable", "liquid_dispenser", "dropper"],
                metadata={"dispense_mode": "dropper"},
            ),
            WorldObject(
                name="target_container",
                pose={"x": 0.5, "y": 0.1, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                roles=["reaction_vessel", "liquid_container"],
            ),
        ]

        pour_goals = runtime.compile(
            SkillPlan([SkillCall(owner="arm", target="dropper_object", skill="transfer_liquid", args={"destination": "target_container"})]),
            world,
        )[0].motion_goals
        self.assertNotIn("set_do", {goal.action for goal in pour_goals})
        self.assertIn("pour", {goal.metadata.get("atomic_action") for goal in pour_goals})

        dropwise_goals = runtime.compile(
            SkillPlan(
                [
                    SkillCall(
                        owner="arm",
                        target="dropper_object",
                        skill="transfer_liquid",
                        args={"destination": "target_container", "transfer_method": "dropwise"},
                    )
                ]
            ),
            world,
        )[0].motion_goals
        self.assertNotIn("set_do", {goal.action for goal in dropwise_goals})
        self.assertIn(
            math.radians(35.0),
            [goal.relative.get("roll") for goal in dropwise_goals if goal.relative],
        )

        with self.assertRaisesRegex(ValueError, "pump_do"):
            runtime.compile(
                SkillPlan(
                    [
                        SkillCall(
                            owner="arm",
                            target="dropper_object",
                            skill="transfer_liquid",
                            args={"destination": "target_container", "transfer_method": "pump"},
                        )
                    ]
                ),
                world,
            )

    def test_runtime_applies_move_object_placement_relation(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        world = [
            WorldObject(name="source_object", pose=pose, roles=["movable"]),
            WorldObject(name="rack_object", pose={**pose, "x": 0.6, "y": 0.2}, roles=["surface", "place_target"]),
            WorldObject(name="beaker_object", pose={**pose, "x": 0.8, "y": -0.2}, roles=["surface", "place_target"]),
        ]

        left = runtime.compile(
            SkillPlan(
                [
                    SkillCall(
                        owner="arm",
                        target="source_object",
                        skill="move_object",
                        args={"destination": "rack_object", "placement_relation": "left_of"},
                    )
                ]
            ),
            world,
        )[0]
        between = runtime.compile(
            SkillPlan(
                [
                    SkillCall(
                        owner="arm",
                        target="source_object",
                        skill="move_object",
                        args={
                            "destination": "rack_object",
                            "secondary_reference": "beaker_object",
                            "placement_relation": "between",
                        },
                    )
                ]
            ),
            world,
        )[0]

        self.assertAlmostEqual(left.resolved_args["target_pose"]["y"], 0.3)
        self.assertAlmostEqual(between.resolved_args["target_pose"]["x"], 0.7)
        self.assertAlmostEqual(between.resolved_args["target_pose"]["y"], 0.0)

    def test_runtime_compiles_split_control_skills(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        world = [
            WorldObject(name="cap", pose=pose, skills=["twist_control"], roles=["closure"]),
            WorldObject(name="toggle", pose={**pose, "x": 0.5}, skills=["toggle_control"], roles=["switch"]),
            WorldObject(name="slider", pose={**pose, "x": 0.6}, skills=["slide_control"], roles=["slider"]),
            WorldObject(name="drawer", pose={**pose, "x": 0.7}, skills=["push_pull_control"], roles=["drawer"]),
        ]

        compiled = runtime.compile(
            SkillPlan(
                [
                    SkillCall(owner="arm", target="cap", skill="twist_control", args={"angle_deg": 45}),
                    SkillCall(owner="arm", target="toggle", skill="toggle_control", args={"target_state": "on"}),
                    SkillCall(owner="arm", target="slider", skill="slide_control", args={"direction": "left", "displacement_m": 0.04}),
                    SkillCall(owner="arm", target="drawer", skill="push_pull_control", args={"direction": "pull", "distance_m": 0.05}),
                ]
            ),
            world,
        )

        self.assertIn(
            math.radians(45.0),
            [
                goal.relative.get("roll")
                for goal in compiled[0].motion_goals
                if goal.relative
            ],
        )
        self.assertIn("toggle", {goal.metadata.get("atomic_action") for goal in compiled[1].motion_goals})
        self.assertIn("slide", {goal.metadata.get("atomic_action") for goal in compiled[2].motion_goals})
        self.assertEqual(compiled[3].motion_goals[2].relative["x"], -0.05)

    def test_runtime_observe_motion_goal_includes_observed_object(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        world = [
            WorldObject(name="camera", pose=pose, roles=["vision_sensor"], metadata={"cam_name": "Camera1"}),
            WorldObject(name="beaker", pose=pose, roles=["liquid_container"]),
        ]

        compiled = runtime.compile(SkillPlan([SkillCall(owner="camera", target="beaker", skill="observe")]), world)

        self.assertEqual(compiled[0].motion_goals[0].metadata["observed_object"], "beaker")

    def test_runtime_uses_screen_and_twist_operation_args(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="screen_object",
                pose={"x": 0.7, "y": -0.2, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["screen_tap", "screen_swipe"],
                roles=["screen_target"],
                metadata={
                    "skill_args": {
                        "screen_tap": {
                            "tap_approach_pose": {"x": 0.7, "y": -0.2, "z": 0.27, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "tap_pose": {"x": 0.7, "y": -0.2, "z": 0.21, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "tap_retract_pose": {"x": 0.7, "y": -0.2, "z": 0.27, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "press_depth": 0.008,
                        },
                        "screen_swipe": {
                            "start_pose": {"x": 0.68, "y": -0.2, "z": 0.21, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "end_pose": {"x": 0.74, "y": -0.2, "z": 0.21, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "swipe_start_approach_pose": {"x": 0.68, "y": -0.2, "z": 0.27, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        },
                    }
                },
            ),
            WorldObject(
                name="twist_target_object",
                pose={"x": 0.6, "y": 0.2, "z": 0.18, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["twist"],
                roles=["valve"],
                metadata={
                    "skill_args": {
                        "twist": {
                            "twist_approach_pose": {"x": 0.6, "y": 0.2, "z": 0.29, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "twist_pose": {"x": 0.6, "y": 0.2, "z": 0.19, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "twist_retract_pose": {"x": 0.6, "y": 0.2, "z": 0.29, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        }
                    }
                },
            ),
        ]

        tap = runtime.compile(SkillPlan([SkillCall(owner="arm", target="screen_object", skill="screen_tap")]), world)[0].motion_goals
        swipe = runtime.compile(SkillPlan([SkillCall(owner="arm", target="screen_object", skill="screen_swipe")]), world)[0].motion_goals
        twist = runtime.compile(SkillPlan([SkillCall(owner="arm", target="twist_target_object", skill="twist")]), world)[0].motion_goals

        self.assertAlmostEqual(tap[0].pose["z"], 0.27)
        self.assertEqual(tap[1].action, "move_to")
        self.assertAlmostEqual(swipe[0].pose["x"], 0.68)
        self.assertAlmostEqual(swipe[2].relative["x"], 0.06)
        self.assertEqual(twist[1].metadata["phase"], "twist_contact")
        self.assertIn("twist", {goal.metadata.get("atomic_action") for goal in twist})

    def test_runtime_accepts_press_phase_aliases(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="button_object",
                pose={"x": 0.4, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["press"],
                roles=["screen_target"],
                metadata={
                    "skill_args": {
                        "press": {
                            "press_approach_pose": {"x": 0.5, "y": 0.1, "z": 0.28, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "press_pose": {"x": 0.5, "y": 0.1, "z": 0.22, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                            "press_retract_pose": {"x": 0.5, "y": 0.1, "z": 0.29, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                        }
                    }
                },
            )
        ]

        goals = runtime.compile(SkillPlan([SkillCall(owner="arm", target="button_object", skill="press")]), world)[0].motion_goals

        self.assertAlmostEqual(goals[0].pose["x"], 0.5)
        self.assertAlmostEqual(goals[1].pose["z"], 0.22)
        self.assertEqual(goals[1].action, "move_to")
        self.assertAlmostEqual(goals[-1].pose["z"], 0.29)

    def test_runtime_stops_on_executor_failure_without_generic_recovery(self):
        class FailingExecutor(MoveItExecutor):
            def __init__(self):
                super().__init__(dry_run=True)
                self.count = 0

            def execute(self, goal):
                self.count += 1
                if self.count == 1:
                    return {"ok": False, "message": "planned failure"}
                return {"ok": True, "message": "should not run"}

        runtime = EmbodiedSkillRuntime(FailingExecutor())
        world = [WorldObject(name="source_object", pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, skills=["pick"], roles=["movable"])]
        plan = SkillPlan([SkillCall(owner="arm", target="source_object", skill="pick")])

        with self.assertRaises(SkillRuntimeError) as ctx:
            runtime.execute(plan, world)

        self.assertEqual(len(ctx.exception.executed), 1)
        self.assertEqual(ctx.exception.executed[0]["result"]["message"], "planned failure")
        self.assertEqual(ctx.exception.feedback.details["policy"], "stop_on_failure")
        self.assertNotIn("recover", ctx.exception.feedback.suggested_recovery)
        self.assertEqual(runtime.state.status, "failed")

    def test_runtime_validates_complete_atomic_skill_before_first_motion(self):
        class RejectLaterGoal:
            def __init__(self):
                self.executed = []

            def validate_goal(self, goal):
                if (goal.metadata or {}).get("phase") == "press_down":
                    raise ValueError("invalid late contact goal")

            def execute(self, goal):
                self.executed.append(goal)
                return {"ok": True, "message": "should not run"}

        executor = RejectLaterGoal()
        runtime = EmbodiedSkillRuntime(executor)
        world = [
            WorldObject(
                name="screen_object",
                pose={"x": 0.5, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                roles=["screen_target"],
            )
        ]

        with self.assertRaises(SkillRuntimeError) as caught:
            runtime.execute(
                SkillPlan(
                    [SkillCall(owner="arm", target="screen_object", skill="screen_tap")]
                ),
                world,
            )

        self.assertEqual(executor.executed, [])
        self.assertEqual(caught.exception.executed, [])
        self.assertEqual(caught.exception.feedback.stage, "validate_motion_goals")

    def test_runtime_turns_pump_off_when_later_goal_fails(self):
        class FailDuringDispense:
            def __init__(self):
                self.goals = []

            def validate_goal(self, goal):
                MoveItExecutor(dry_run=True).validate_goal(goal)

            def execute(self, goal):
                self.goals.append(goal)
                if (goal.metadata or {}).get("phase") == "dispense_dwell":
                    return {"ok": False, "message": "dwell failed"}
                return {"ok": True, "message": "ok"}

        executor = FailDuringDispense()
        runtime = EmbodiedSkillRuntime(executor)
        pose = {"x": 0.4, "y": 0.0, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        world = [
            WorldObject(
                name="dispenser_object",
                pose=pose,
                roles=["liquid_dispenser"],
                metadata={"pump_do": 3},
            ),
            WorldObject(
                name="target_container",
                pose={**pose, "x": 0.55},
                roles=["liquid_container"],
            ),
        ]

        with self.assertRaises(SkillRuntimeError) as caught:
            runtime.execute(
                SkillPlan(
                    [
                        SkillCall(
                            owner="arm",
                            target="dispenser_object",
                            skill="transfer_liquid",
                            args={"destination": "target_container"},
                        )
                    ]
                ),
                world,
            )

        cleanup_goal = executor.goals[-1]
        self.assertEqual(cleanup_goal.action, "set_do")
        self.assertEqual(cleanup_goal.io, {"channel": 3, "value": 0})
        self.assertEqual(cleanup_goal.metadata["phase"], "failure_cleanup")
        self.assertTrue(caught.exception.executed[-1]["runtime_state"]["cleanup"])

    def test_runtime_regrounds_before_each_skill_call(self):
        class RecordingExecutor:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True, "message": "ok"}

        executor = RecordingExecutor()
        runtime = EmbodiedSkillRuntime(executor)
        plan = SkillPlan(
            [
                SkillCall(owner="arm", target="screen_object", skill="screen_tap"),
                SkillCall(owner="arm", target="screen_object", skill="screen_tap"),
            ]
        )
        positions = [0.40, 0.62]
        calls = []

        def world_provider():
            x = positions[len(calls)]
            calls.append(x)
            return [
                WorldObject(
                    name="screen_object",
                    pose={"x": x, "y": -0.2, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                    skills=["screen_tap"],
                    roles=["screen_target"],
                )
            ]

        initial_world = [
            WorldObject(
                name="screen_object",
                pose={"x": 0.2, "y": -0.2, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["screen_tap"],
                roles=["screen_target"],
            )
        ]

        executed = runtime.execute(plan, initial_world, world_provider=world_provider)

        self.assertEqual(calls, positions)
        self.assertEqual(len(executed), 10)
        self.assertAlmostEqual(executed[0]["motion_goal"]["pose"]["x"], 0.40)
        self.assertAlmostEqual(executed[5]["motion_goal"]["pose"]["x"], 0.62)
        self.assertAlmostEqual(executed[5]["runtime_state"]["grounded_object"]["pose"]["x"], 0.62)

    def test_runtime_passes_planner_objects_to_grounding_provider(self):
        class RecordingExecutor:
            def execute(self, goal):
                return {"ok": True, "message": "ok"}

        runtime = EmbodiedSkillRuntime(RecordingExecutor())
        plan = SkillPlan(
            [SkillCall(owner="arm", target="screen_object", skill="screen_tap")]
        )
        received = []

        def world_provider(target_queries):
            received.append(list(target_queries))
            return [
                WorldObject(
                    name="screen_object",
                    pose={"x": 0.4, "y": -0.2, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                    skills=["screen_tap"],
                    roles=["screen_target"],
                )
            ]

        runtime.execute(plan, [], world_provider=world_provider)
        self.assertEqual(received, [["screen_object"]])

    def test_runtime_stops_before_execution_when_required_object_is_missing(self):
        class RecordingExecutor:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True, "message": "should not run"}

        executor = RecordingExecutor()
        runtime = EmbodiedSkillRuntime(executor)
        plan = SkillPlan(
            [
                SkillCall(
                    owner="arm",
                    target="liquid_source_object",
                    skill="pour_bottle",
                    args={"destination": "target_container"},
                )
            ]
        )

        def world_provider():
            return [
                WorldObject(
                    name="liquid_source_object",
                    pose={"x": 0.3, "y": -0.1, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                    skills=["pour_bottle"],
                    roles=["movable", "liquid_source"],
                )
            ]

        with self.assertRaises(SkillRuntimeError) as ctx:
            runtime.execute(plan, [], world_provider=world_provider)

        self.assertEqual(executor.goals, [])
        self.assertEqual(ctx.exception.feedback.stage, "precondition_check")
        self.assertIn("target_container", ctx.exception.feedback.details["missing_objects"])
        self.assertNotIn("re_plan", ctx.exception.feedback.suggested_recovery)

    def test_runtime_does_not_require_target_object_to_own_skill(self):
        class RecordingExecutor:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True, "message": "ok"}

        executor = RecordingExecutor()
        runtime = EmbodiedSkillRuntime(executor)
        plan = SkillPlan([SkillCall(owner="arm", target="screen_object", skill="screen_tap")])

        def world_provider():
            return [
                WorldObject(
                    name="screen_object",
                    pose={"x": 0.7, "y": -0.2, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                    skills=["screen_swipe"],
                    roles=["screen_target"],
                )
            ]

        executed = runtime.execute(plan, [], world_provider=world_provider)

        self.assertGreater(len(executed), 0)
        self.assertGreater(len(executor.goals), 0)

    def test_runtime_accepts_held_object_from_robot_state(self):
        class RecordingExecutor:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True, "message": "ok"}

        executor = RecordingExecutor()
        runtime = EmbodiedSkillRuntime(executor)
        plan = SkillPlan([SkillCall(owner="arm", target="destination_object", skill="place", args={"held": "source_object"})])
        world = [
            WorldObject(
                name="destination_object",
                pose={"x": 0.5, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["place"],
                roles=["surface", "place_target"],
            )
        ]
        robot_state = RobotState()
        robot_state.arms["right"].holding_object = "source_object"
        robot_state.arms["right"].gripper_open = False

        executed = runtime.execute(plan, world, robot_state_provider=lambda: robot_state)

        self.assertGreater(len(executed), 0)
        self.assertEqual(executed[0]["runtime_state"]["robot_state"]["arms"]["right"]["holding_object"], "source_object")

    def test_runtime_rejects_held_object_when_robot_is_not_holding_it(self):
        class RecordingExecutor:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True, "message": "should not run"}

        executor = RecordingExecutor()
        runtime = EmbodiedSkillRuntime(executor, grounding_attempts=3)
        plan = SkillPlan([SkillCall(owner="arm", target="destination_object", skill="place", args={"held": "source_object"})])
        world = [
            WorldObject(
                name="destination_object",
                pose={"x": 0.5, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["place"],
                roles=["surface", "place_target"],
            )
        ]
        grounding_calls = []

        def world_provider():
            grounding_calls.append(len(grounding_calls) + 1)
            return world

        with self.assertRaises(SkillRuntimeError) as ctx:
            runtime.execute(plan, [], world_provider=world_provider, robot_state_provider=lambda: RobotState())

        self.assertEqual(grounding_calls, [1])
        self.assertEqual(executor.goals, [])
        self.assertFalse(ctx.exception.feedback.details["retryable"])
        invalid = ctx.exception.feedback.details["invalid_objects"][0]
        self.assertEqual(invalid["object_name"], "source_object")
        self.assertIn("not currently holding", invalid["reason"])

    def test_runtime_precheck_checks_held_state_and_simulates_pick_then_place(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        world = [
            WorldObject(name="source_object", pose=pose, roles=["movable"]),
            WorldObject(name="destination_object", pose={**pose, "x": 0.55}, roles=["surface", "place_target"]),
        ]

        missing_hold = runtime.precheck(
            SkillPlan([SkillCall(owner="arm", target="destination_object", skill="place_held_object", args={"held": "source_object"})]),
            world,
            robot_state=RobotState(),
        )
        self.assertIsNotNone(missing_hold)
        self.assertIn("not currently holding", missing_hold.message)

        pick_then_place = runtime.precheck(
            SkillPlan(
                [
                    SkillCall(owner="arm", target="source_object", skill="pick_up_object"),
                    SkillCall(owner="arm", target="destination_object", skill="place_held_object", args={"held": "source_object"}),
                ]
            ),
            world,
            robot_state=RobotState(),
        )
        self.assertIsNone(pick_then_place)

    def test_runtime_retries_transient_grounding_miss_before_stopping(self):
        class RecordingExecutor:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True, "message": "ok"}

        executor = RecordingExecutor()
        runtime = EmbodiedSkillRuntime(executor)
        plan = SkillPlan(
            [SkillCall(owner="arm", target="liquid_source_object", skill="pour_bottle", args={"destination": "target_container"})]
        )
        calls = []

        def world_provider():
            calls.append(len(calls) + 1)
            reagent = WorldObject(
                name="liquid_source_object",
                pose={"x": 0.3, "y": -0.1, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["pour_bottle"],
                roles=["movable", "liquid_source"],
            )
            if len(calls) == 1:
                return [reagent]
            return [
                reagent,
                WorldObject(
                    name="target_container",
                    pose={"x": 0.5, "y": 0.0, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                    skills=["place"],
                    roles=["reaction_vessel", "liquid_container"],
                ),
            ]

        executed = runtime.execute(plan, [], world_provider=world_provider)

        self.assertEqual(calls, [1, 2])
        self.assertGreater(len(executed), 0)
        self.assertIn("target_container", {item["name"] for item in runtime.state.final_world})
        retry_feedback = [item for item in runtime.state.feedback if item.stage == "precondition_check" and item.status == "running"]
        self.assertTrue(retry_feedback)

    def test_moveit_executor_delegates_to_real_executor(self):
        class Recorder:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True, "message": "delegated"}

        recorder = Recorder()
        executor = MoveItExecutor(dry_run=False, real_executor=recorder)

        result = executor.execute(MotionGoal("wait", duration_ms=1))

        self.assertTrue(result["ok"])
        self.assertEqual(recorder.goals[0].action, "wait")

    def test_slide_executor_sends_slide_goals_through_ros_backend(self):
        ros_executor = RosSlideExecutor.from_config({}, dry_run=True)

        self.assertIsInstance(ros_executor, RosSlideExecutor)

        result = ros_executor.execute(
            MotionGoal("slide_move_abs", metadata={"position_mm": 10.0, "velocity_mm_s": 5.0})
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["backend"], "ros_slide_dry_run")
        self.assertEqual(result["details"]["command"], "move_abs")

    def test_slide_executor_rejects_out_of_range_absolute_and_relative_moves(self):
        executor = RosSlideExecutor.from_config({}, dry_run=True)

        absolute = executor.execute(
            MotionGoal("slide_move_abs", metadata={"position_mm": 91.0})
        )
        relative = executor.execute(
            MotionGoal("slide_move_rel", metadata={"delta_mm": -20.1})
        )

        self.assertFalse(absolute["ok"])
        self.assertEqual(absolute["status"], "rejected")
        self.assertFalse(relative["ok"])
        self.assertEqual(relative["status"], "rejected")

    def test_executor_factory_builds_ros_backed_router(self):
        router = build_motion_executor_router(AgentConfig.from_env(dry_run=True), dry_run=True)

        slide_result = router.execute(MotionGoal("slide_stop"))
        base_result = router.execute(MotionGoal("base_stop"))
        nav_result = router.execute(MotionGoal("nav_to_pose", pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}))
        nav_stop_result = router.execute(MotionGoal("stop_navigation"))
        camera_result = router.execute(MotionGoal("capture_image"))

        self.assertEqual(slide_result["backend"], "ros_slide_dry_run")
        self.assertEqual(base_result["backend"], "nav2_dry_run")
        self.assertEqual(nav_result["backend"], "nav2_dry_run")
        self.assertEqual(nav_stop_result["backend"], "nav2_dry_run")
        self.assertEqual(camera_result["backend"], "camera_dry_run")

    def test_component_dry_run_strings_are_parsed_not_truthy_cast(self):
        self.assertFalse(Nav2Executor.from_config({"dry_run": "false"}).dry_run)
        self.assertFalse(
            RosSlideExecutor.from_config({"dry_run": "false"}).dry_run
        )

    def test_invalid_default_arm_side_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "left or right"):
            _side_to_int("centre")

    def test_camera_executor_requires_a_fresh_synchronized_frame(self):
        frame = RGBDFrame(
            rgb=[[0]],
            depth=[[1]],
            camera_info=CameraInfo(
                frame_id="camera_color_optical_frame",
                width=640,
                height=480,
                fx=600.0,
                fy=600.0,
                cx=320.0,
                cy=240.0,
            ),
            timestamp=time.time(),
        )
        executor = CameraCaptureExecutor(lambda: frame, dry_run=False)

        result = executor.execute(MotionGoal("capture_image"))

        self.assertTrue(result["ok"])
        self.assertEqual(result["backend"], "camera")
        self.assertEqual(result["details"]["frame_id"], "camera_color_optical_frame")

    def test_camera_executor_rejects_incomplete_or_unstamped_frames(self):
        camera_info = SimpleNamespace(
            frame_id="camera_color_optical_frame",
            width=640,
            height=480,
            fx=600.0,
            fy=600.0,
            cx=320.0,
            cy=240.0,
        )
        invalid_frames = (
            SimpleNamespace(
                rgb=[[0]], depth=[[1]], camera_info=camera_info, timestamp=0.0
            ),
            SimpleNamespace(
                rgb=None,
                depth=[[1]],
                camera_info=camera_info,
                timestamp=time.time(),
            ),
            SimpleNamespace(
                rgb=[[0]], depth=[[1]], camera_info=None, timestamp=time.time()
            ),
        )
        for frame in invalid_frames:
            with self.subTest(frame=frame):
                result = CameraCaptureExecutor(
                    lambda value=frame: value, dry_run=False
                ).execute(MotionGoal("capture_image"))
                self.assertFalse(result["ok"])
                self.assertEqual(result["status"], "rejected")

    def test_executor_prevalidation_rejects_late_runtime_errors(self):
        with self.assertRaisesRegex(ValueError, "translation exceeds"):
            Nav2Executor(dry_run=True).validate_goal(
                MotionGoal("base_move_rel", metadata={"delta_x_m": 0.3})
            )
        with self.assertRaisesRegex(ValueError, "requires x and y"):
            Nav2Executor(dry_run=True).validate_goal(
                MotionGoal("nav_to_pose", pose={"x": 1.0})
            )
        with self.assertRaisesRegex(ValueError, "velocity_mm_s"):
            RosSlideExecutor(dry_run=True).validate_goal(
                MotionGoal("slide_move_abs", metadata={"velocity_mm_s": 0.0})
            )
        with self.assertRaisesRegex(ValueError, "Unsupported camera action"):
            CameraCaptureExecutor(dry_run=True).validate_goal(MotionGoal("wait"))

    def test_nav2_stop_cancels_the_active_goal(self):
        class GoalHandle:
            def cancel_goal_async(self):
                return object()

        executor = Nav2Executor(dry_run=False)
        executor._active_goal_handle = GoalHandle()
        executor._spin_until_future_complete = lambda _future, timeout_s: SimpleNamespace(
            return_code=0,
            goals_canceling=[object()],
        )

        result = executor.execute(MotionGoal("stop_navigation"))

        self.assertTrue(result["ok"])
        self.assertTrue(result["details"]["cancelled"])

    def test_nav2_rejects_non_finite_pose_before_ros(self):
        executor = Nav2Executor(dry_run=True)

        result = executor.execute(
            MotionGoal(
                "nav_to_pose",
                pose={"x": float("nan"), "y": 0.0, "z": 0.0, "yaw": 0.0},
            )
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "rejected")

    def test_nav2_relative_base_rejects_invalid_motion(self):
        executor = Nav2Executor(dry_run=True)

        zero_speed = executor.execute(
            MotionGoal(
                "base_move_rel",
                metadata={"delta_x_m": 0.05, "linear_speed_m_s": 0.0},
            )
        )
        invalid_delta = executor.execute(
            MotionGoal(
                "base_move_rel",
                metadata={"delta_x_m": float("inf")},
            )
        )

        self.assertFalse(zero_speed["ok"])
        self.assertEqual(zero_speed["status"], "rejected")
        self.assertFalse(invalid_delta["ok"])
        self.assertEqual(invalid_delta["status"], "rejected")

    def test_nav2_relative_base_rejects_lateral_motion(self):
        result = Nav2Executor(dry_run=True).execute(
            MotionGoal("base_move_rel", metadata={"delta_y_m": 0.01})
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "rejected")
        self.assertIn("lateral", result["message"])

    def test_nav2_builds_humble_drive_and_spin_goals(self):
        class Goal:
            def __init__(self):
                self.target = SimpleNamespace(x=0.0, y=0.0, z=0.0)
                self.speed = 0.0
                self.target_yaw = 0.0
                self.time_allowance = SimpleNamespace(sec=0, nanosec=0)

        action_type = SimpleNamespace(Goal=Goal)
        request = RelativeBaseRequest(
            delta_x_m=-0.1,
            delta_yaw_rad=0.25,
            linear_speed_m_s=0.05,
            timeout_s=2.5,
        )

        drive = Nav2Executor._drive_goal(action_type, request)
        spin = Nav2Executor._spin_goal(action_type, request)

        self.assertEqual(drive.target.x, -0.1)
        self.assertEqual(drive.speed, -0.05)
        self.assertEqual(drive.time_allowance.sec, 2)
        self.assertEqual(drive.time_allowance.nanosec, 500_000_000)
        self.assertEqual(spin.target_yaw, 0.25)

        dry_run = Nav2Executor(dry_run=True).execute(
            MotionGoal(
                "base_move_rel",
                metadata={"delta_x_m": -0.1, "delta_yaw_rad": 0.25},
            )
        )
        self.assertTrue(dry_run["ok"])
        self.assertEqual(
            dry_run["details"]["behaviors"],
            ["drive_on_heading", "spin"],
        )

    def test_nav2_executor_does_not_implement_a_cmd_vel_odom_loop(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "core"
            / "execution"
            / "nav2_executor.py"
        ).read_text(encoding="utf-8")

        self.assertNotIn("create_publisher", source)
        self.assertNotIn("create_subscription", source)
        self.assertNotIn("spin_once", source)
        self.assertNotIn("Odometry", source)

    def test_slide_requires_succeeded_action_status_and_boolean_success(self):
        class SlideMove:
            class Goal:
                pass

        class GoalHandle:
            accepted = True

            def get_result_async(self):
                return object()

        class Client:
            @staticmethod
            def wait_for_server(timeout_sec):
                return timeout_sec > 0.0

            @staticmethod
            def send_goal_async(_goal):
                return object()

        for status, success in ((5, True), (4, "true")):
            with self.subTest(status=status, success=success):
                executor = RosSlideExecutor(dry_run=False)
                executor._ensure_imports = lambda: (SimpleNamespace(), SlideMove)
                executor._ensure_node = lambda _rclpy: None
                executor._action_client = lambda **_kwargs: Client()
                results = iter(
                    (
                        GoalHandle(),
                        SimpleNamespace(
                            status=status,
                            result=SimpleNamespace(
                                success=success,
                                position_mm=1.0,
                                message="driver response",
                            ),
                        ),
                    )
                )
                executor._spin_until_future_complete = (
                    lambda _future, timeout_s: next(results)
                )

                result = executor.execute(
                    MotionGoal("slide_move_abs", metadata={"position_mm": 1.0})
                )

                self.assertFalse(result["ok"])

    def test_base_command_gate_policy_clamps_vector_speed_and_rejects_nan(self):
        command = sanitize_planar_twist(
            0.3,
            0.4,
            2.0,
            max_linear_speed_m_s=0.1,
            max_angular_speed_rad_s=0.5,
        )

        self.assertAlmostEqual(
            (command.linear_x**2 + command.linear_y**2) ** 0.5,
            0.1,
        )
        self.assertAlmostEqual(command.angular_z, 0.5)
        with self.assertRaisesRegex(ValueError, "finite"):
            sanitize_planar_twist(
                float("nan"),
                0.0,
                0.0,
                max_linear_speed_m_s=0.1,
                max_angular_speed_rad_s=0.5,
            )
        with self.assertRaisesRegex(ValueError, "finite numbers"):
            sanitize_planar_twist(
                True,
                0.0,
                0.0,
                max_linear_speed_m_s=0.1,
                max_angular_speed_rad_s=0.5,
            )
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            sanitize_planar_twist(
                0.0,
                0.0,
                0.0,
                max_linear_speed_m_s=-0.1,
                max_angular_speed_rad_s=0.5,
            )

    def test_moveit_workspace_rejects_non_finite_pose(self):
        executor = MoveItExecutor(dry_run=True)

        with self.assertRaisesRegex(ValueError, "must be finite"):
            executor.execute(
                MotionGoal(
                    "move_to",
                    pose={"x": float("nan"), "y": 0.0, "z": 0.2},
                )
            )

    def test_moveit_dry_run_rejects_unsupported_actions_and_pose_typos(self):
        executor = MoveItExecutor(dry_run=True)

        with self.assertRaisesRegex(ValueError, "Unsupported MoveIt action"):
            executor.execute(MotionGoal("unknown_action"))
        with self.assertRaisesRegex(ValueError, "unsupported axes"):
            executor.execute(
                MotionGoal(
                    "move_to",
                    pose={"x": 0.4, "y": 0.0, "z": 0.2, "yaaw": 0.0},
                )
            )

    def test_digital_io_rejects_non_binary_value_without_caching_it(self):
        adapter = DigitalIOAdapter(dry_run=True)

        result = adapter.set_do(3, 0.5)

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "rejected")
        self.assertNotIn(3, adapter.last_outputs)

    def test_digital_io_requires_boolean_backend_success(self):
        class Backend:
            @staticmethod
            def set_do(_channel, _value):
                return "false"

        adapter = DigitalIOAdapter(backend=Backend(), dry_run=False)

        result = adapter.set_do(3, 1)

        self.assertFalse(result["ok"])
        self.assertNotIn(3, adapter.last_outputs)

    def test_runtime_safety_uses_vector_magnitude_and_rejects_axis_typos(self):
        gate = RuntimeSafetyGate(
            RuntimeSafetyLimits.from_config(
                {"motion": {"max_relative_translation_m": 0.2}}
            )
        )

        with self.assertRaisesRegex(ValueError, "relative translation"):
            gate.validate_goal(
                MotionGoal("move_relative", relative={"x": 0.15, "y": 0.15})
            )
        with self.assertRaisesRegex(ValueError, "unsupported relative axes"):
            gate.validate_goal(
                MotionGoal("move_relative", relative={"xx": 0.01})
            )
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            gate.validate_goal(
                MotionGoal("move_relative", relative={"x": True})
            )

    def test_generated_screen_contact_pose_includes_press_depth_once(self):
        planner = OperationParameterPlanner()
        source = WorldObject(
            name="screen_object",
            pose={"x": 0.5, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            roles=["screen_target"],
        )
        enriched = planner.enrich_object(source)
        args = enriched.metadata["skill_args"]["screen_tap"]

        self.assertAlmostEqual(args["target_pose"]["z"], 0.2)
        self.assertAlmostEqual(args["press_pose"]["z"], 0.192)
        goals = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True)).compile(
            SkillPlan(
                [SkillCall(owner="arm", target="screen_object", skill="screen_tap")]
            ),
            [enriched],
        )[0].motion_goals
        self.assertEqual(
            [goal.metadata.get("phase") for goal in goals].count("press_down"),
            1,
        )
        self.assertFalse(any(goal.relative for goal in goals))

    def test_moveit_tuning_rejects_unsafe_scaling(self):
        with self.assertRaisesRegex(ValueError, "velocity_scaling"):
            validate_moveit_tuning(
                planning_time_s=5.0,
                planning_attempts=10,
                velocity_scaling=1.2,
                acceleration_scaling=0.35,
                server_timeout_s=5.0,
                goal_response_timeout_s=10.0,
                result_timeout_s=60.0,
            )

        tuning = validate_moveit_tuning(
            planning_time_s=5.0,
            planning_attempts=10,
            velocity_scaling=0.35,
            acceleration_scaling=0.35,
            server_timeout_s=5.0,
            goal_response_timeout_s=10.0,
            result_timeout_s=60.0,
        )
        self.assertEqual(tuning.velocity_scaling, 0.35)

    def test_control_configuration_rejects_boolean_numbers(self):
        with self.assertRaises(ValueError):
            validate_moveit_tuning(
                planning_time_s=True,
                planning_attempts=10,
                velocity_scaling=0.35,
                acceleration_scaling=0.35,
                server_timeout_s=5.0,
                goal_response_timeout_s=10.0,
                result_timeout_s=60.0,
            )
        with self.assertRaises(ValueError):
            Nav2ExecutorConfig.from_config({"behavior_timeout_s": True})
        with self.assertRaises(ValueError):
            RosSlideExecutorConfig.from_config({"move_timeout_s": True})
        with self.assertRaises(ValueError):
            Nav2ExecutorConfig.from_config({"server_timeout_s": True})
        with self.assertRaises(ValueError):
            CameraExecutorConfig(max_frame_age_s=True)

    def test_executor_factory_rejects_live_arm_without_control_authority(self):
        with self.assertRaisesRegex(ValueError, "control-authority"):
            build_motion_executor_router(AgentConfig(), dry_run="false")

    def test_router_rejects_unconfigured_bimanual_goal_instead_of_using_default_arm(self):
        class Recorder:
            def __init__(self):
                self.goals = []

            def execute(self, goal):
                self.goals.append(goal)
                return {"ok": True}

        default_arm = Recorder()
        router = MotionExecutorRouter(arm_executor=default_arm)

        result = router.execute(
            MotionGoal(
                "move_to",
                pose={"x": 0.4, "y": 0.0, "z": 0.2},
                metadata={"arm_side": "both"},
            )
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(default_arm.goals, [])

    def test_runtime_precheck_rejects_unconfigured_bimanual_plan_before_execution(self):
        router = MotionExecutorRouter(arm_executor=MoveItExecutor(dry_run=True))
        runtime = EmbodiedSkillRuntime(router)
        world = [
            WorldObject(
                name="target_object",
                pose={"x": 0.4, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                skills=["pick"],
                roles=["movable"],
            )
        ]

        feedback = runtime.precheck(
            SkillPlan(
                [
                    SkillCall(
                        owner="arm",
                        target="target_object",
                        skill="pick",
                        arm_side="both",
                    )
                ]
            ),
            world,
        )

        self.assertIsNotNone(feedback)
        assert feedback is not None
        self.assertIn("bimanual", feedback.message.lower())

    def test_runtime_safety_gate_rejects_relative_motion_above_physical_envelope(self):
        runtime = EmbodiedSkillRuntime(
            MoveItExecutor(dry_run=True),
            safety_gate=RuntimeSafetyGate(
                RuntimeSafetyLimits.from_config(
                    {"motion": {"max_relative_translation_m": 0.04}}
                )
            ),
        )
        world = [
            WorldObject(name="insert_tool_object", pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, skills=["insert_electrode"], roles=["movable", "insert_tool"]),
            WorldObject(name="target_container", pose={"x": 0.5, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, skills=["clean_bottle"], roles=["insert_target", "reaction_vessel"]),
        ]
        plan = SkillPlan(
            [
                SkillCall(
                    owner="arm",
                    target="insert_tool_object",
                    skill="insert_electrode",
                    args={"destination": "target_container", "insert_depth_m": 0.08},
                )
            ]
        )

        with self.assertRaises(SkillRuntimeError) as caught:
            runtime.execute(plan, world)
        self.assertEqual(caught.exception.feedback.stage, "validate_motion_goals")
        self.assertEqual(caught.exception.executed, [])


if __name__ == "__main__":
    unittest.main()
