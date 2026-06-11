import unittest
from pathlib import Path

from robot_agent.planning.task_planner.planner import TaskPlanner
from robot_agent.types import RobotState, WorldObject


ROOT = Path(__file__).resolve().parents[1]
POSE = {"x": 0.4, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}


class TaskPlannerBoundaryTest(unittest.TestCase):
    def test_llm_task_planner_receives_semantic_world_without_skills(self):
        class CapturingLLM:
            enabled = True

            def chat_json(self, system, user):
                self.system = system
                self.user = user
                return """
                {
                  "intent": "acquire image",
                  "steps": [
                    {
                      "step_id": "step_001",
                      "effect_type": "observation",
                      "goal": "acquire an image with camera",
                      "target_object": "camera",
                      "primary_object": "camera",
                      "source_object": null,
                      "destination_object": null,
                      "tool_object": null,
                      "protected_objects": [],
                      "constraints": ["do not move the arm unless required"],
                      "motion_constraints": {},
                      "success_condition": "image acquisition is requested"
                    }
                  ],
                  "safety_notes": []
                }
                """

        llm = CapturingLLM()
        planner = TaskPlanner(llm, ROOT)
        world = [
            WorldObject(
                name="camera",
                pose=POSE,
                skills=["capture_image"],
                roles=["vision_sensor"],
                metadata={
                    "cam_name": "Camera1",
                    "skill_args": {"capture_image": {"img_name": "Image_All"}},
                    "perception_args": {"pick_pose": POSE},
                    "operation_parameters": {"source": "deterministic_geometry_v1"},
                },
            )
        ]

        plan = planner.plan("拍照", world, RobotState())

        self.assertEqual(plan.steps[0].target_object, "camera")
        visible_object = llm.user["world"][0]
        self.assertNotIn("skills", visible_object)
        self.assertEqual(visible_object["roles"], ["vision_sensor"])
        self.assertNotIn("skill_args", visible_object["metadata"])
        self.assertNotIn("perception_args", visible_object["metadata"])
        self.assertNotIn("cam_name", visible_object["metadata"])
        self.assertIn("operation_parameters", visible_object["metadata"])
        self.assertNotIn("capture_image", llm.system)

    def test_llm_task_planner_repairs_invalid_schema_output(self):
        class RepairingLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append((system, user))
                if len(self.calls) == 1:
                    return """
                    {
                      "intent": "move source_object",
                      "steps": [
                        {
                          "goal": "transfer source_object to destination_object",
                          "target_object": "source_object",
                          "constraints": ["destination: destination_object"],
                          "motion_constraints": {},
                          "success_condition": "source_object is on destination_object"
                        }
                      ],
                      "safety_notes": []
                    }
                    """
                return """
                {
                  "intent": "move source_object",
                  "steps": [
                    {
                      "step_id": "step_001",
                      "effect_type": "spatial_relation_change",
                      "goal": "transfer source_object to destination_object",
                      "target_object": "source_object",
                      "primary_object": "source_object",
                      "source_object": null,
                      "destination_object": "destination_object",
                      "tool_object": null,
                      "protected_objects": [],
                      "constraints": ["destination: destination_object"],
                      "motion_constraints": {},
                      "success_condition": "source_object is on destination_object"
                    }
                  ],
                  "safety_notes": []
                }
                """

        llm = RepairingLLM()
        planner = TaskPlanner(llm, ROOT)
        world = [
            WorldObject(name="source_object", pose=POSE, skills=[], roles=["movable"]),
            WorldObject(name="destination_object", pose=POSE, skills=[], roles=["surface"]),
        ]

        plan = planner.plan("move source_object to destination_object", world, RobotState())

        self.assertEqual(len(llm.calls), 2)
        self.assertIn("Validation repair request", llm.calls[1][0])
        self.assertIn("missing required field", llm.calls[1][0])
        self.assertEqual(plan.steps[0].effect_type, "spatial_relation_change")
        self.assertEqual(plan.steps[0].destination_object, "destination_object")

    def test_llm_task_planner_does_not_fallback_after_validation_failures(self):
        class AlwaysInvalidLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append((system, user))
                return """
                {
                  "intent": "acquire image",
                  "steps": [
                    {
                      "goal": "acquire an image with camera",
                      "target_object": "camera",
                      "constraints": [],
                      "motion_constraints": {},
                      "success_condition": "done"
                    }
                  ],
                  "safety_notes": []
                }
                """

        llm = AlwaysInvalidLLM()
        planner = TaskPlanner(llm, ROOT)
        world = [WorldObject(name="camera", pose=POSE, skills=[], roles=["vision_sensor"])]

        plan = planner.plan("拍照", world, RobotState())

        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(plan.steps, [])
        self.assertIn("LLM task planner failed validation", plan.safety_notes[0])

    def test_fallback_task_planner_uses_roles_instead_of_skills(self):
        class DisabledLLM:
            enabled = False

        planner = TaskPlanner(DisabledLLM(), ROOT)
        world = [
            WorldObject(
                name="camera",
                pose=POSE,
                skills=[],
                roles=["vision_sensor"],
                metadata={"cam_name": "Camera1"},
            )
        ]

        plan = planner.plan("拍照", world, RobotState())

        self.assertEqual(plan.steps[0].target_object, "camera")
        self.assertEqual(plan.steps[0].assigned_arm, "none")

    def test_fallback_task_planner_preserves_pour_source_and_destination(self):
        class DisabledLLM:
            enabled = False

        planner = TaskPlanner(DisabledLLM(), ROOT)
        world = [
            WorldObject(
                name="dropper_bottle_125ml",
                pose=POSE,
                skills=[],
                roles=["movable", "liquid_container", "liquid_source"],
            ),
            WorldObject(
                name="low_form_beaker_250ml",
                pose=POSE,
                skills=[],
                roles=["movable", "liquid_container", "reaction_vessel"],
            ),
        ]

        plan = planner.plan("pour from dropper_bottle_125ml into low_form_beaker_250ml", world, RobotState())

        self.assertEqual(plan.steps[0].target_object, "dropper_bottle_125ml")
        self.assertIn("destination: low_form_beaker_250ml", plan.steps[0].constraints)

    def test_fallback_task_planner_handles_compound_photo_transfer_pour(self):
        class DisabledLLM:
            enabled = False

        planner = TaskPlanner(DisabledLLM(), ROOT)
        world = [
            WorldObject(name="camera", pose=POSE, skills=[], roles=["vision_sensor"]),
            WorldObject(name="test_tube_15x150_silicone_stopper", pose=POSE, skills=[], roles=["movable"]),
            WorldObject(name="centrifuge_tube_rack_orange", pose=POSE, skills=[], roles=["place_target", "surface"]),
            WorldObject(name="amber_sample_vial_50ml", pose=POSE, skills=[], roles=["movable", "liquid_container", "liquid_source"]),
            WorldObject(name="handled_beaker_250ml", pose=POSE, skills=[], roles=["liquid_container", "reaction_vessel"]),
            WorldObject(name="low_form_beaker_250ml", pose=POSE, skills=[], roles=["liquid_container", "reaction_vessel"]),
        ]

        plan = planner.plan(
            "先拍照记录场景；然后把 test_tube_15x150_silicone_stopper 放进 centrifuge_tube_rack_orange；"
            "接着将 amber_sample_vial_50ml 中的液体倒入 handled_beaker_250ml；不要触碰 low_form_beaker_250ml。",
            world,
            RobotState(),
        )

        self.assertEqual([step.target_object for step in plan.steps], ["camera", "test_tube_15x150_silicone_stopper", "amber_sample_vial_50ml"])
        self.assertIn("destination: centrifuge_tube_rack_orange", plan.steps[1].constraints)
        self.assertIn("destination: handled_beaker_250ml", plan.steps[2].constraints)


if __name__ == "__main__":
    unittest.main()
