import unittest

from robot_agent.config import AgentConfig
from robot_agent.execution.moveit_executor import MoveItExecutor
from robot_agent.execution.openarm_executor import OpenArmMotionExecutor
from robot_agent.execution.executor_factory import build_motion_executor_router
from robot_agent.execution.slide_executor import RosSlideExecutor
from robot_agent.runtime.embodied_skill_runtime import EmbodiedSkillRuntime, SkillRuntimeError
from robot_agent.runtime.frames import FrameTransformer
from robot_agent.runtime.safety import RuntimeSafetyGate, RuntimeSafetyLimits
from robot_agent.runtime.skills import MotionGoal, transform_object_offset
from robot_agent.types import RobotState, SkillCall, SkillPlan, WorldObject


class RuntimeTest(unittest.TestCase):
    def test_transform_object_offset_rotates_xy_by_yaw(self):
        pose = {"x": 1.0, "y": 2.0, "z": 3.0, "roll": 0.0, "pitch": 0.0, "yaw": 1.57079632679}
        result = transform_object_offset(pose, {"x": 1.0, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.0})

        self.assertEqual(round(result["x"], 4), 1.0)
        self.assertEqual(round(result["y"], 4), 3.0)
        self.assertEqual(result["z"], 3.5)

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

    def test_runtime_reports_external_capability_binding_without_dispatcher(self):
        runtime = EmbodiedSkillRuntime(
            MoveItExecutor(dry_run=True),
            skill_runtime_bindings={
                "weigh_object": {
                    "mode": "external_capability",
                    "provider": "bench_scale",
                    "capability": "weigh",
                }
            },
        )
        plan = SkillPlan([SkillCall(owner="external_device", target="sample_object", skill="weigh_object")])

        with self.assertRaises(ValueError) as ctx:
            runtime.compile(plan, [])

        self.assertIn("external capability", str(ctx.exception))
        self.assertIn("closed-core provider backend", str(ctx.exception))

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
        self.assertEqual(goals[6].relative["z"], -0.035)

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
        self.assertEqual(pour[7].relative["roll"], 100.0)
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
        self.assertIn(35.0, [goal.relative.get("roll") for goal in dropwise_goals if goal.relative])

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

    def test_runtime_requires_cleaning_resources_for_clean_container(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        world = [
            WorldObject(name="beaker", pose=pose, roles=["movable", "liquid_container", "reaction_vessel"]),
            WorldObject(name="waste_tub", pose={**pose, "x": 0.55}, roles=["waste_container", "dump_target"]),
            WorldObject(name="rinse_bottle", pose={**pose, "x": 0.65}, roles=["cleaning_solution", "rinse_source", "liquid_container"]),
        ]

        with self.assertRaisesRegex(ValueError, "waste"):
            runtime.compile(SkillPlan([SkillCall(owner="arm", target="beaker", skill="clean_container")]), world)

        compiled = runtime.compile(
            SkillPlan(
                [
                    SkillCall(
                        owner="arm",
                        target="beaker",
                        skill="clean_container",
                        args={"waste": "waste_tub", "cleaning_source": "rinse_bottle"},
                    )
                ]
            ),
            world,
        )

        self.assertEqual(compiled[0].resolved_args["waste_object"], "waste_tub")
        self.assertEqual(compiled[0].resolved_args["cleaning_source_object"], "rinse_bottle")
        self.assertGreater(len(compiled[0].motion_goals), 0)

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
        self.assertEqual(len(executed), 8)
        self.assertAlmostEqual(executed[0]["motion_goal"]["pose"]["x"], 0.40)
        self.assertAlmostEqual(executed[4]["motion_goal"]["pose"]["x"], 0.62)
        self.assertAlmostEqual(executed[4]["runtime_state"]["grounded_object"]["pose"]["x"], 0.62)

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

    def test_executor_factory_builds_ros_backed_router(self):
        router = build_motion_executor_router(AgentConfig.from_env(dry_run=True), dry_run=True)

        slide_result = router.execute(MotionGoal("slide_stop"))
        base_result = router.execute(MotionGoal("base_stop"))
        nav_result = router.execute(MotionGoal("nav_to_pose", pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}))

        self.assertEqual(slide_result["backend"], "ros_slide_dry_run")
        self.assertEqual(base_result["backend"], "mobile_base_dry_run")
        self.assertEqual(nav_result["backend"], "nav2_dry_run")

    def test_openarm_executor_translates_motion_goal_to_driver(self):
        class FakeDriver:
            def __init__(self):
                self.calls = []

            def go_to(self, *args, **kwargs):
                self.calls.append(("go_to", args, kwargs))
                return True

            def open_gripper(self, side=0):
                self.calls.append(("open_gripper", side))
                return True

            def close_gripper(self, force=20.0, side=0):
                self.calls.append(("close_gripper", force, side))
                return True

        driver = FakeDriver()
        executor = OpenArmMotionExecutor(driver)

        move = executor.execute(MotionGoal("move_to", pose={"x": 0.4, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}))
        grip = executor.execute(MotionGoal("open_gripper", io={"channel": 1, "value": 0}))

        self.assertTrue(move["ok"])
        self.assertTrue(grip["ok"])
        self.assertEqual(driver.calls[0][0], "go_to")
        self.assertEqual(driver.calls[-1][0], "open_gripper")

    def test_openarm_executor_uses_motion_goal_arm_side(self):
        class FakeDriver:
            def __init__(self):
                self.calls = []

            def go_to(self, *args, **kwargs):
                self.calls.append(("go_to", args, kwargs))
                return True

            def open_gripper(self, side=0):
                self.calls.append(("open_gripper", side))
                return True

            def close_gripper(self, force=20.0, side=0):
                self.calls.append(("close_gripper", force, side))
                return True

        driver = FakeDriver()
        executor = OpenArmMotionExecutor(driver)

        result = executor.execute(
            MotionGoal(
                "move_to",
                pose={"x": 0.4, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                metadata={"arm_side": "right"},
            )
        )

        self.assertTrue(result["ok"])
        self.assertEqual(driver.calls[0][2]["side"], 1)

    def test_runtime_safety_gate_rejects_unsafe_insert_depth(self):
        runtime = EmbodiedSkillRuntime(
            MoveItExecutor(dry_run=True),
            safety_gate=RuntimeSafetyGate(RuntimeSafetyLimits.from_config({"motion": {"max_insert_depth_m": 0.04}})),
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

        with self.assertRaises(ValueError):
            runtime.execute(plan, world)


if __name__ == "__main__":
    unittest.main()
