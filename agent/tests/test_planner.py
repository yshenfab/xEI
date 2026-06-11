import unittest
from pathlib import Path

from robot_agent.planning.plan_preview import render_planning_issue, render_skill_plan_preview
from robot_agent.planning.planner import Planner
from robot_agent.types import SkillCall, SkillPlan, WorldObject


ROOT = Path(__file__).resolve().parents[1]
POSE = {"x": 0.4, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}


class DisabledLLM:
    enabled = False


class PlannerTest(unittest.TestCase):
    def test_skill_plan_preview_renders_deterministic_user_text(self):
        world = [
            WorldObject(name="camera", pose=POSE, roles=["vision_sensor"]),
            WorldObject(
                name="dropper_bottle_125ml",
                pose=POSE,
                roles=["liquid_container", "liquid_source"],
                metadata={"aliases": ["dropper bottle", "透明滴瓶"]},
            ),
            WorldObject(
                name="handled_beaker_250ml",
                pose=POSE,
                roles=["liquid_container"],
                metadata={"aliases": ["handled beaker", "带柄烧杯"]},
            ),
        ]
        plan = SkillPlan(
            intent="confirm and pour",
            calls=[
                SkillCall(owner="camera", target="dropper_bottle_125ml", skill="observe", args={}, step_id="step_001"),
                SkillCall(
                    owner="arm",
                    target="dropper_bottle_125ml",
                    skill="transfer_liquid",
                    args={"destination": "handled_beaker_250ml"},
                    step_id="step_002",
                ),
            ],
        )

        text = render_skill_plan_preview(
            plan,
            world,
            instruction="先确认透明滴瓶，再把透明滴瓶里的液体倒到带柄烧杯。",
        )

        self.assertIn("1. 用相机观察或确认透明滴瓶。", text)
        self.assertIn("2. 将透明滴瓶中的液体转移到带柄烧杯。", text)
        self.assertIn("请确认是否执行", text)
        self.assertNotIn("保持竖直", text)

    def test_planning_issue_preview_renders_validation_reason(self):
        text = render_planning_issue(
            "Planner output validation failed: missing required field: owner",
            [
                {
                    "request": "move object",
                    "reason": "missing required field: owner",
                    "required_capability": "valid planner JSON",
                }
            ],
        )

        self.assertIn("Planner output validation failed", text)
        self.assertIn("原因：missing required field: owner", text)

    def test_llm_planner_receives_instruction_world_and_bank(self):
        class RecordingLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append((system, user))
                return """
                {
                  "intent": "move source_object",
                  "calls": [
                    {
                      "step_id": "step_001",
                      "owner": "arm",
                      "target": "source_object",
                      "skill": "move_object",
                      "args": {"destination": "destination_object"}
                    }
                  ],
                  "unmapped_requests": [],
                  "safety_notes": []
                }
                """

        llm = RecordingLLM()
        planner = Planner(llm, ROOT)
        world = [
            WorldObject(name="source_object", pose=POSE, roles=["movable"]),
            WorldObject(name="destination_object", pose=POSE, roles=["surface"]),
        ]

        plan = planner.plan("put source_object on destination_object", world)

        self.assertEqual(plan.calls[0].owner, "arm")
        self.assertEqual(plan.calls[0].target, "source_object")
        self.assertIn("You are planner", llm.calls[0][0])
        self.assertEqual(llm.calls[0][1]["instruction"], "put source_object on destination_object")
        self.assertIn("world", llm.calls[0][1])
        self.assertIn("skill_bank", llm.calls[0][1])
        self.assertNotIn("task_plan", llm.calls[0][1])

    def test_llm_planner_repairs_invalid_schema_output(self):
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
                      "calls": [
                        {
                          "step_id": "step_001",
                          "object": "source_object",
                          "skill": "move_object",
                          "args": {"destination": "destination_object"}
                        }
                      ],
                      "unmapped_requests": [],
                      "safety_notes": []
                    }
                    """
                return """
                {
                  "intent": "move source_object",
                  "calls": [
                    {
                      "step_id": "step_001",
                      "owner": "arm",
                      "target": "source_object",
                      "skill": "move_object",
                      "args": {"destination": "destination_object"}
                    }
                  ],
                  "unmapped_requests": [],
                  "safety_notes": []
                }
                """

        llm = RepairingLLM()
        planner = Planner(llm, ROOT)
        world = [
            WorldObject(name="source_object", pose=POSE, roles=["movable"]),
            WorldObject(name="destination_object", pose=POSE, roles=["surface"]),
        ]

        plan = planner.plan("put source_object on destination_object", world)

        self.assertEqual(len(llm.calls), 2)
        self.assertIn("Validation repair request", llm.calls[1][0])
        self.assertEqual(plan.calls[0].target, "source_object")

    def test_llm_planner_repairs_unregistered_old_skill_name(self):
        class RepairingLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append((system, user))
                if len(self.calls) == 1:
                    return """
                    {
                      "intent": "pour source_object into destination_object",
                      "calls": [
                        {
                          "step_id": "step_001",
                          "owner": "arm",
                          "target": "source_object",
                          "skill": "pour_bottle",
                          "args": {"destination": "destination_object"}
                        }
                      ],
                      "unmapped_requests": [],
                      "safety_notes": []
                    }
                    """
                return """
                {
                  "intent": "pour source_object into destination_object",
                  "calls": [
                    {
                      "step_id": "step_001",
                      "owner": "arm",
                      "target": "source_object",
                      "skill": "transfer_liquid",
                      "args": {"destination": "destination_object"}
                    }
                  ],
                  "unmapped_requests": [],
                  "safety_notes": []
                }
                """

        llm = RepairingLLM()
        planner = Planner(llm, ROOT)
        world = [
            WorldObject(name="source_object", pose=POSE, roles=["movable", "liquid_container"]),
            WorldObject(name="destination_object", pose=POSE, roles=["liquid_container"]),
        ]

        plan = planner.plan("pour source_object into destination_object", world)

        self.assertEqual(len(llm.calls), 2)
        self.assertIn("unregistered skill", llm.calls[1][0])
        self.assertEqual(plan.calls[0].skill, "transfer_liquid")

    def test_llm_planner_reports_unmapped_after_validation_failures(self):
        class AlwaysInvalidLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append((system, user))
                return """
                {
                  "intent": "image requested",
                  "calls": [
                    {
                      "step_id": "step_001",
                      "object": "camera",
                      "skill": "observe",
                      "args": {}
                    }
                  ],
                  "unmapped_requests": [],
                  "safety_notes": []
                }
                """

        llm = AlwaysInvalidLLM()
        planner = Planner(llm, ROOT)
        world = [WorldObject(name="camera", pose=POSE, roles=["vision_sensor"])]

        plan = planner.plan("拍照", world)

        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(plan.calls, [])
        self.assertEqual(plan.unmapped_requests[0]["step_id"], "step_001")
        self.assertIn("LLM planner failed validation", plan.unmapped_requests[0]["reason"])

    def test_planner_reports_unmapped_when_llm_is_disabled(self):
        planner = Planner(DisabledLLM(), ROOT)
        world = [WorldObject(name="source_object", pose=POSE, roles=["movable"])]

        plan = planner.plan("clean source_object", world)

        self.assertEqual(plan.calls, [])
        self.assertEqual(plan.unmapped_requests[0]["step_id"], "step_001")
        self.assertIn("LLM planner unavailable", plan.unmapped_requests[0]["reason"])

    def test_llm_planner_repairs_cleaning_replaced_by_transfer(self):
        class RepairingLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append((system, user))
                if len(self.calls) == 1:
                    return """
                    {
                      "intent": "clean beaker",
                      "calls": [
                        {
                          "step_id": "step_001",
                          "owner": "arm",
                          "target": "rinse_bottle",
                          "skill": "transfer_liquid",
                          "args": {"destination": "beaker"}
                        },
                        {
                          "step_id": "step_002",
                          "owner": "arm",
                          "target": "beaker",
                          "skill": "transfer_liquid",
                          "args": {"destination": "waste_tub"}
                        }
                      ],
                      "unmapped_requests": [],
                      "safety_notes": []
                    }
                    """
                return """
                {
                  "intent": "clean beaker",
                  "calls": [
                    {
                      "step_id": "step_001",
                      "owner": "arm",
                      "target": "beaker",
                      "skill": "clean_container",
                      "args": {"waste": "waste_tub", "cleaning_source": "rinse_bottle"}
                    }
                  ],
                  "unmapped_requests": [],
                  "safety_notes": []
                }
                """

        llm = RepairingLLM()
        planner = Planner(llm, ROOT)
        world = [
            WorldObject(name="beaker", pose=POSE, roles=["movable", "liquid_container", "reaction_vessel"]),
            WorldObject(name="waste_tub", pose=POSE, roles=["waste_container", "dump_target"]),
            WorldObject(name="rinse_bottle", pose=POSE, roles=["liquid_container", "cleaning_solution", "rinse_source"]),
        ]

        plan = planner.plan("请把 beaker 清洗干净，使用 rinse_bottle，废液倒到 waste_tub。", world)

        self.assertEqual(len(llm.calls), 2)
        self.assertIn("Cleaning outcomes", llm.calls[1][0])
        self.assertEqual(plan.calls[0].skill, "clean_container")

    def test_current_planner_prompts_do_not_expose_old_role_schema(self):
        prompt_dir = ROOT / "robot_agent" / "planning" / "prompts"
        text = "\n".join(path.read_text(encoding="utf-8") for path in sorted(prompt_dir.glob("*")))

        for forbidden in [
            "target_object",
            "source_object",
            "destination_object",
            "primary_object",
            "tool_object",
            "skill_planner",
            "skill planner",
            "legacy_aliases",
            "fallback",
        ]:
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
