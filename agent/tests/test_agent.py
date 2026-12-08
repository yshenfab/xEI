from __future__ import annotations

import json
import unittest
from dataclasses import replace
from typing import Any
from unittest.mock import patch

from core import RobotAgent
from open.config import AgentConfig
from open.types import RobotState, WorldObject


def _usage_config() -> AgentConfig:
    with patch.dict("os.environ", {}, clear=True):
        return replace(AgentConfig.from_env(dry_run=True), deepseek_api_key=None)


def _usage_objects(config: AgentConfig) -> list[dict[str, Any]]:
    objects = config.object_registry.get("objects", [])
    return [item for item in objects if isinstance(item, dict)]


def _find_usage_object(
    config: AgentConfig,
    *,
    skill: str | None = None,
    role: str | None = None,
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    excluded = exclude or set()
    for item in _usage_objects(config):
        name = str(item.get("name", ""))
        if name in excluded:
            continue
        if skill and skill not in item.get("skills", []):
            continue
        if role and role not in item.get("roles", []):
            continue
        return item
    raise AssertionError("usage profile does not contain an object matching the requested capability")


def _object_name(item: dict[str, Any]) -> str:
    return str(item["name"])


class ScenarioLLM:
    enabled = True

    def chat_json(self, system, user):
        instruction = str(user["instruction"])
        world = [item for item in user["world"] if isinstance(item, dict)]
        calls = []
        unmapped = []

        def mentioned(*roles: str, exclude: set[str] | None = None) -> str:
            excluded = exclude or set()
            for item in world:
                name = str(item.get("name", ""))
                item_roles = set(item.get("roles", []))
                if name in excluded or name not in instruction:
                    continue
                if not roles or item_roles.intersection(roles):
                    return name
            for item in world:
                name = str(item.get("name", ""))
                item_roles = set(item.get("roles", []))
                if name not in excluded and (not roles or item_roles.intersection(roles)):
                    return name
            raise AssertionError(f"no test object for roles: {roles}")

        def add(owner, target, skill, args):
            calls.append(
                {
                    "step_id": f"step_{len(calls) + len(unmapped) + 1:03d}",
                    "owner": owner,
                    "target": target,
                    "skill": skill,
                    "args": args,
                }
            )

        def add_unmapped(request, reason, required_capability, candidate_objects, attempted_skill=None):
            item = {
                "step_id": f"step_{len(calls) + len(unmapped) + 1:03d}",
                "request": request,
                "reason": reason,
                "required_capability": required_capability,
                "candidate_objects": candidate_objects,
            }
            if attempted_skill:
                item["attempted_skill"] = attempted_skill
            unmapped.append(item)

        def nearest_for_action(action_tokens: list[str], roles: set[str], *, before: bool, exclude: set[str] | None = None) -> str:
            excluded = exclude or set()
            action_positions = [instruction.find(token) for token in action_tokens if instruction.find(token) >= 0]
            action_pos = min(action_positions) if action_positions else len(instruction)
            candidates = []
            for item in world:
                name = str(item.get("name", ""))
                pos = instruction.find(name)
                if pos < 0 or name in excluded or not set(item.get("roles", [])).intersection(roles):
                    continue
                if before and pos < action_pos:
                    candidates.append((action_pos - pos, name))
                elif not before and pos > action_pos:
                    candidates.append((pos - action_pos, name))
            if candidates:
                return sorted(candidates)[0][1]
            return mentioned(*roles, exclude=excluded)

        if "拍照" in instruction:
            add("camera", None, "observe", {})
        if "clean" in instruction or "清洗" in instruction:
            target = mentioned("reaction_vessel", "liquid_container")
            try:
                waste = mentioned("waste_container", "dump_target", exclude={target})
                cleaning_source = mentioned("cleaning_solution", "rinse_source", exclude={target, waste})
            except AssertionError:
                add_unmapped(
                    f"clean {target}",
                    "clean_container recipe requires waste and cleaning_source objects",
                    "container cleaning with waste target and cleaning solution source",
                    [target],
                    "clean_container recipe",
                )
            else:
                add("arm", target, "clean_container", {"waste": waste, "cleaning_source": cleaning_source})
        if any(token in instruction for token in ["put", "放", "move"]):
            source = mentioned("movable")
            destination = mentioned("place_target", "surface", "tube_holder", exclude={source})
            add("arm", source, "move_object", {"destination": destination})
        if "pour" in instruction or "倒" in instruction:
            liquid_roles = {"liquid_dispenser", "dropper", "liquid_source", "liquid_container"}
            source = nearest_for_action(["pour", "倒"], liquid_roles, before=True)
            destination = nearest_for_action(["into", "倒入", "倒到", "倒进", "倒"], {"liquid_container", "reaction_vessel"}, before=False, exclude={source})
            add("arm", source, "transfer_liquid", {"destination": destination})

        return json.dumps({
            "intent": instruction,
            "calls": calls,
            "unmapped_requests": unmapped,
            "safety_notes": [],
        })


def _use_test_llm(agent: RobotAgent) -> RobotAgent:
    agent.planner.llm = ScenarioLLM()
    return agent


class AgentTest(unittest.TestCase):
    def test_agent_without_llm_does_not_plan_locally(self):
        config = _usage_config()
        source = _find_usage_object(config, skill="move_object", role="movable")
        target = _find_usage_object(config, role="place_target", exclude={_object_name(source)})
        agent = RobotAgent(config)
        result = agent.run(f"put {_object_name(source)} on {_object_name(target)}")

        self.assertFalse(result.ok)
        self.assertIsNotNone(result.plan)
        self.assertEqual(result.executed, [])
        self.assertIn("LLM planner unavailable", result.plan["unmapped_requests"][0]["reason"])

    def test_agent_maps_usage_transfer_to_destination(self):
        config = _usage_config()
        source = _find_usage_object(config, skill="move_object", role="movable")
        target = _find_usage_object(config, role="place_target", exclude={_object_name(source)})
        agent = _use_test_llm(RobotAgent(config))
        result = agent.run(f"put {_object_name(source)} on {_object_name(target)}")

        self.assertTrue(result.ok)
        self.assertEqual(result.plan["calls"][0]["target"], _object_name(source))
        self.assertEqual(result.plan["calls"][0]["skill"], "move_object")
        self.assertEqual(result.plan["calls"][0]["args"]["destination"], _object_name(target))
        self.assertIn("pick_place", {item["motion_goal"]["metadata"].get("atomic_action") for item in result.executed})

    def test_agent_confirms_preview_before_runtime_execution(self):
        config = _usage_config()
        source = _find_usage_object(config, skill="move_object", role="movable")
        target = _find_usage_object(config, role="place_target", exclude={_object_name(source)})
        agent = _use_test_llm(RobotAgent(config))
        prompts = []

        def confirm(prompt):
            prompts.append(prompt)
            return "确认"

        result = agent.run(
            f"put {_object_name(source)} on {_object_name(target)}",
            confirmation_callback=confirm,
        )

        self.assertTrue(result.ok)
        self.assertEqual(len(prompts), 1)
        self.assertIn("我准备按以下步骤执行", prompts[0])
        self.assertIn("请确认是否执行", result.plan_preview)
        self.assertGreater(len(result.executed), 0)

    def test_agent_replans_with_user_feedback_when_preview_is_rejected(self):
        class FeedbackAwareLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append(user)
                feedback = user.get("memory_context", {}).get("user_plan_feedback", [])
                destination = "correct_destination" if feedback else "wrong_destination"
                return json.dumps({
                    "intent": "move source_object",
                    "calls": [
                        {
                            "step_id": "step_001",
                            "owner": "arm",
                            "target": "source_object",
                            "skill": "move_object",
                            "args": {"destination": destination},
                        }
                    ],
                    "unmapped_requests": [],
                    "safety_notes": [],
                })

        class Grounder:
            def ground(self):
                pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                return [
                    WorldObject(name="source_object", pose=pose, roles=["movable"]),
                    WorldObject(name="wrong_destination", pose=pose, roles=["surface"]),
                    WorldObject(name="correct_destination", pose=pose, roles=["surface"]),
                ]

        llm = FeedbackAwareLLM()
        agent = RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=Grounder())
        agent.planner.llm = llm
        responses = iter(["目的地应该是 correct_destination", "确认"])

        result = agent.run("move source_object", confirmation_callback=lambda prompt: next(responses))

        self.assertTrue(result.ok)
        self.assertEqual(result.plan["calls"][0]["args"]["destination"], "correct_destination")
        self.assertEqual(result.user_feedback[0]["feedback"], "目的地应该是 correct_destination")
        self.assertIn("user_plan_feedback", llm.calls[-1]["memory_context"])

    def test_agent_replans_with_user_feedback_after_validation_failure(self):
        class RepairAfterUserFeedbackLLM:
            enabled = True

            def __init__(self):
                self.calls = []

            def chat_json(self, system, user):
                self.calls.append(user)
                feedback = user.get("memory_context", {}).get("user_plan_feedback", [])
                if not feedback:
                    return json.dumps({
                        "intent": "invalid",
                        "calls": [
                            {
                                "step_id": "step_001",
                                "object": "source_object",
                                "skill": "move_object",
                                "args": {},
                            }
                        ],
                        "unmapped_requests": [],
                        "safety_notes": [],
                    })
                return json.dumps({
                    "intent": "move source_object",
                    "calls": [
                        {
                            "step_id": "step_001",
                            "owner": "arm",
                            "target": "source_object",
                            "skill": "move_object",
                            "args": {"destination": "destination_object"},
                        }
                    ],
                    "unmapped_requests": [],
                    "safety_notes": [],
                })

        class Grounder:
            def ground(self):
                pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                return [
                    WorldObject(name="source_object", pose=pose, roles=["movable"]),
                    WorldObject(name="destination_object", pose=pose, roles=["surface"]),
                ]

        llm = RepairAfterUserFeedbackLLM()
        agent = RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=Grounder())
        agent.planner.llm = llm
        prompts = []
        responses = iter(["请重新输出合法计划", "确认"])

        def confirm(prompt):
            prompts.append(prompt)
            return next(responses)

        result = agent.run("move source_object", confirmation_callback=confirm)

        self.assertTrue(result.ok)
        self.assertIn("Planner output validation failed", prompts[0])
        self.assertEqual(result.plan["calls"][0]["args"]["destination"], "destination_object")
        self.assertEqual(result.user_feedback[0]["kind"], "planner_issue")

    def test_agent_runtime_precheck_runs_before_user_confirmation(self):
        class PlaceHeldLLM:
            enabled = True

            def chat_json(self, system, user):
                return json.dumps({
                    "intent": "place held source_object",
                    "calls": [
                        {
                            "step_id": "step_001",
                            "owner": "arm",
                            "target": "destination_object",
                            "skill": "place_held_object",
                            "args": {"held": "source_object"},
                        }
                    ],
                    "unmapped_requests": [],
                    "safety_notes": [],
                })

        class Grounder:
            def ground(self):
                pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                return [
                    WorldObject(name="source_object", pose=pose, roles=["movable"]),
                    WorldObject(name="destination_object", pose=pose, roles=["surface", "place_target"]),
                ]

        prompts = []
        agent = RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=Grounder())
        agent.planner.llm = PlaceHeldLLM()

        result = agent.run("place source_object", confirmation_callback=lambda prompt: prompts.append(prompt) or None)

        self.assertFalse(result.ok)
        self.assertIn("System capability is insufficient before execution", result.message)
        self.assertIn("not currently holding", prompts[0])
        self.assertEqual(result.executed, [])

    def test_agent_maps_vision_action(self):
        agent = _use_test_llm(RobotAgent(_usage_config()))

        capture = agent.run("拍照")

        self.assertTrue(capture.ok)
        self.assertEqual(capture.plan["calls"][0]["skill"], "observe")
        self.assertEqual(capture.runtime_state["current_object"], "camera")
        self.assertEqual(capture.executed[0]["motion_goal"]["metadata"]["primitive"], "Vision_CaptureImage")

    def test_agent_reports_clean_skill_missing_resources(self):
        class MissingCleanResourcesGrounder:
            def ground(self):
                pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                return [WorldObject(name="beaker", pose=pose, roles=["movable", "liquid_container", "reaction_vessel"])]

        agent = _use_test_llm(
            RobotAgent(
                AgentConfig(deepseek_api_key=None, dry_run=True),
                world_grounder=MissingCleanResourcesGrounder(),
            )
        )
        result = agent.run("clean beaker")

        self.assertFalse(result.ok)
        self.assertEqual(result.executed, [])
        self.assertIn("System capability is insufficient", result.message)
        self.assertEqual(result.plan["unmapped_requests"][0]["attempted_skill"], "clean_container recipe")

    def test_agent_expands_clean_recipe_when_resources_are_grounded(self):
        class CleanGrounder:
            def ground(self):
                pose = {"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                return [
                    WorldObject(name="beaker", pose=pose, roles=["movable", "liquid_container", "reaction_vessel"]),
                    WorldObject(name="waste_tub", pose=pose, roles=["waste_container", "dump_target"]),
                    WorldObject(name="rinse_bottle", pose=pose, roles=["cleaning_solution", "rinse_source", "liquid_container"]),
                ]

        agent = _use_test_llm(RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=CleanGrounder()))
        result = agent.run("clean beaker")

        self.assertTrue(result.ok)
        self.assertEqual(result.plan["calls"][0]["target"], "beaker")
        self.assertEqual([call["skill"] for call in result.plan["calls"]], ["transfer_liquid", "transfer_liquid", "transfer_liquid"])
        self.assertEqual(result.plan["calls"][0]["args"]["destination"], "waste_tub")
        self.assertEqual(result.plan["calls"][1]["target"], "rinse_bottle")
        self.assertEqual(result.plan["calls"][1]["args"]["destination"], "beaker")
        self.assertIn("pour", {item["motion_goal"]["metadata"].get("atomic_action") for item in result.executed})

    def test_agent_stops_when_skill_bank_cannot_cover_semantic_step(self):
        class UnsupportedCleanGrounder:
            def ground(self):
                return [
                    WorldObject(
                        name="source_object",
                        pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        skills=["pick_up_object"],
                        roles=["movable", "liquid_container"],
                    )
                ]

        agent = RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=UnsupportedCleanGrounder())
        result = agent.run("clean source_object")

        self.assertFalse(result.ok)
        self.assertIn("LLM planner unavailable", result.message)
        self.assertEqual(result.executed, [])
        self.assertEqual(result.plan["unmapped_requests"][0]["step_id"], "step_001")

    def test_agent_reports_llm_declared_unmapped_as_system_capability_insufficient(self):
        class UnmappedLLM:
            enabled = True

            def chat_json(self, system, user):
                return json.dumps({
                    "intent": "unsupported",
                    "calls": [],
                    "unmapped_requests": [
                        {
                            "step_id": "step_001",
                            "request": "unsupported request",
                            "reason": "current skill bank cannot express the requested execution guarantee",
                            "required_capability": "unsupported execution guarantee",
                            "candidate_objects": ["source_object"],
                        }
                    ],
                    "safety_notes": [],
                })

        class Grounder:
            def ground(self):
                return [
                    WorldObject(
                        name="source_object",
                        pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        roles=["movable"],
                    )
                ]

        agent = RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=Grounder())
        agent.planner.llm = UnmappedLLM()

        result = agent.run("unsupported request")

        self.assertFalse(result.ok)
        self.assertIn("System capability is insufficient", result.message)
        self.assertEqual(result.executed, [])

    def test_agent_reports_planner_validation_failure_reason(self):
        class InvalidLLM:
            enabled = True

            def chat_json(self, system, user):
                return json.dumps({
                    "intent": "invalid",
                    "calls": [
                        {
                            "step_id": "step_001",
                            "object": "source_object",
                            "skill": "move_object",
                            "args": {},
                        }
                    ],
                    "unmapped_requests": [],
                    "safety_notes": [],
                })

        class Grounder:
            def ground(self):
                return [
                    WorldObject(
                        name="source_object",
                        pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        roles=["movable"],
                    )
                ]

        agent = RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=Grounder())
        agent.planner.llm = InvalidLLM()

        result = agent.run("move source_object")

        self.assertFalse(result.ok)
        self.assertIn("Planner output validation failed", result.message)
        self.assertIn("missing required field", result.message)
        self.assertEqual(result.executed, [])

    def test_agent_maps_usage_pour_source_and_target(self):
        config = _usage_config()
        source = _find_usage_object(config, skill="transfer_liquid", role="movable")
        target = _find_usage_object(config, role="liquid_container", exclude={_object_name(source)})
        agent = _use_test_llm(RobotAgent(config))
        result = agent.run(f"pour {_object_name(source)} into {_object_name(target)}")

        self.assertTrue(result.ok)
        self.assertEqual(result.plan["calls"][0]["target"], _object_name(source))
        self.assertEqual(result.plan["calls"][0]["skill"], "transfer_liquid")
        self.assertEqual(result.plan["calls"][0]["args"]["destination"], _object_name(target))

    def test_agent_preserves_explicit_dropper_pour_direction(self):
        config = _usage_config()
        agent = _use_test_llm(RobotAgent(config))

        result = agent.run("pour from dropper_bottle_125ml into low_form_beaker_250ml")

        self.assertTrue(result.ok)
        self.assertEqual(result.plan["calls"][0]["target"], "dropper_bottle_125ml")
        self.assertEqual(result.plan["calls"][0]["args"]["destination"], "low_form_beaker_250ml")

    def test_agent_handles_compound_photo_transfer_pour(self):
        config = _usage_config()
        agent = _use_test_llm(RobotAgent(config))

        result = agent.run(
            "先拍照记录场景；然后把 test_tube_15x150_silicone_stopper 放进 centrifuge_tube_rack_orange；"
            "接着将 amber_sample_vial_50ml 中的液体倒入 handled_beaker_250ml；不要触碰 low_form_beaker_250ml。"
        )

        self.assertTrue(result.ok)
        calls = result.plan["calls"]
        self.assertEqual([(call["target"], call["skill"]) for call in calls], [
            (None, "observe"),
            ("test_tube_15x150_silicone_stopper", "move_object"),
            ("amber_sample_vial_50ml", "transfer_liquid"),
        ])
        self.assertEqual(calls[1]["args"]["destination"], "centrifuge_tube_rack_orange")
        self.assertEqual(calls[2]["args"]["destination"], "handled_beaker_250ml")

    def test_agent_feeds_previous_failure_into_planners(self):
        class FlakyGrounder:
            def __init__(self):
                self.count = 0

            def ground(self):
                self.count += 1
                if self.count == 1:
                    raise RuntimeError("camera unavailable")
                return [
                    WorldObject(
                        name="source_object",
                        pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        skills=["pick_up_object", "move_object", "transfer_liquid"],
                        roles=["movable", "liquid_container"],
                    ),
                    WorldObject(
                        name="destination_object",
                        pose={"x": 0.5, "y": 0.2, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        skills=[],
                        roles=["surface", "place_target"],
                    ),
                ]

        agent = _use_test_llm(RobotAgent(AgentConfig(deepseek_api_key=None, dry_run=True), world_grounder=FlakyGrounder()))

        failed = agent.run("put source_object on destination_object")
        recovered = agent.run("put source_object on destination_object")

        self.assertFalse(failed.ok)
        self.assertTrue(recovered.ok)
        self.assertIn("Previous failure context", recovered.plan["safety_notes"][0])
        self.assertNotIn("previous_failure", recovered.plan["calls"][0]["args"])

    def test_agent_moves_to_scene_origin_before_world_grounding(self):
        events = []

        class RecordingSceneOriginPreparer:
            def prepare(self):
                events.append("pre_grounding")
                return [
                    {
                        "stage": "pre_world_grounding",
                        "motion_goal": {"action": "nav_to_pose"},
                        "result": {"ok": True, "message": "arrived"},
                    }
                ]

        class RecordingGrounder:
            def ground(self):
                events.append("world_grounding")
                return [
                    WorldObject(
                        name="source_object",
                        pose={"x": 0.4, "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        skills=["pick_up_object", "move_object", "transfer_liquid"],
                        roles=["movable", "liquid_container"],
                    ),
                    WorldObject(
                        name="destination_object",
                        pose={"x": 0.5, "y": 0.2, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                        skills=[],
                        roles=["surface", "place_target"],
                    ),
                ]

        class RecordingStateMonitor:
            def current_state(self):
                events.append("robot_state")
                return RobotState()

        agent = _use_test_llm(RobotAgent(
            AgentConfig(deepseek_api_key=None, dry_run=True),
            world_grounder=RecordingGrounder(),
            state_monitor=RecordingStateMonitor(),
            scene_origin_preparer=RecordingSceneOriginPreparer(),
        ))

        result = agent.run("put source_object on destination_object")

        self.assertTrue(result.ok)
        self.assertEqual(events[:3], ["pre_grounding", "robot_state", "world_grounding"])
        self.assertEqual(result.pre_grounding[0]["stage"], "pre_world_grounding")

    def test_agent_stops_if_scene_origin_preparation_fails(self):
        events = []

        class FailingSceneOriginPreparer:
            def prepare(self):
                events.append("pre_grounding")
                raise RuntimeError("navigation unavailable")

        class GrounderThatShouldNotRun:
            def ground(self):
                events.append("world_grounding")
                return []

        agent = RobotAgent(
            AgentConfig(deepseek_api_key=None, dry_run=True),
            world_grounder=GrounderThatShouldNotRun(),
            scene_origin_preparer=FailingSceneOriginPreparer(),
        )

        result = agent.run("put source_object on destination_object")

        self.assertFalse(result.ok)
        self.assertEqual(events, ["pre_grounding"])
        self.assertIn("Scene origin preparation failed", result.message)


if __name__ == "__main__":
    unittest.main()
