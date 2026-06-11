import json
import unittest
from pathlib import Path

from robot_agent.planning.validator import skill_bank_contracts, validate_plan, validate_skill_bank
from robot_agent.planning.task_planner.validator import validate_task_plan
from robot_agent.types import WorldObject


ROOT = Path(__file__).resolve().parents[1]


def _valid_task_plan() -> dict:
    return {
        "intent": "move source_object",
        "steps": [
            {
                "step_id": "step_001",
                "effect_type": "spatial_relation_change",
                "goal": "transfer source_object to destination_object",
                "target_object": "source_object",
                "primary_object": "source_object",
                "source_object": None,
                "destination_object": "destination_object",
                "tool_object": None,
                "protected_objects": [],
                "constraints": ["destination: destination_object"],
                "motion_constraints": {},
                "success_condition": "source_object is on destination_object",
            }
        ],
        "safety_notes": [],
    }


def _planner_world() -> list[WorldObject]:
    pose = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
    return [
        WorldObject(
            name="source_object",
            pose=pose,
            skills=["move_object", "transfer_liquid"],
            roles=["movable", "liquid_container"],
        ),
        WorldObject(
            name="destination_object",
            pose=pose,
            skills=[],
            roles=["surface", "place_target", "liquid_container"],
        ),
    ]


def _planner_bank() -> dict:
    return {
        "cross_scene_skills": {
            "move_object": {
                "owner": "arm",
                "target": {"roles_any": ["movable"]},
                "args": {
                    "destination": {
                        "type": "object",
                        "required": True,
                        "roles_any": ["surface", "place_target", "liquid_container"],
                    }
                },
            }
        },
        "domain_skill_banks": {
            "chemistry_lab": {
                "skills": {
                    "transfer_liquid": {
                        "owner": "arm",
                        "target": {"roles_any": ["liquid_container"]},
                        "args": {
                            "destination": {
                                "type": "object",
                                "required": True,
                                "roles_any": ["liquid_container"],
                            },
                            "angle_deg": {"type": "number", "required": False},
                            "transfer_method": {
                                "type": "enum",
                                "required": False,
                                "values": ["pour", "dropwise", "pump", "valve"],
                            },
                        },
                    }
                }
            }
        },
    }


def _minimal_skill_bank() -> dict:
    return {
        "cross_scene_skills": {
            "move_object": {
                "description": "Move a world object to a destination.",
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
    }


def _valid_plan() -> dict:
    return {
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
    }


class ValidatorTest(unittest.TestCase):
    def test_task_plan_validator_rejects_unknown_object(self):
        data = _valid_task_plan()
        data["steps"][0]["target_object"] = "ghost"
        data["steps"][0]["primary_object"] = "ghost"

        with self.assertRaisesRegex(ValueError, "unknown object"):
            validate_task_plan(data, {"source_object"})

    def test_task_plan_validator_accepts_semantic_steps_without_arm_assignment(self):
        data = _valid_task_plan()

        plan = validate_task_plan(data, {"source_object", "destination_object"})

        self.assertEqual(plan.steps[0].goal, "transfer source_object to destination_object")
        self.assertEqual(plan.steps[0].step_id, "step_001")
        self.assertEqual(plan.steps[0].assigned_arm, "right")

    def test_task_plan_validator_rejects_missing_schema_fields(self):
        data = _valid_task_plan()
        del data["steps"][0]["effect_type"]

        with self.assertRaisesRegex(ValueError, "missing required field"):
            validate_task_plan(data, {"source_object", "destination_object"})

    def test_task_plan_validator_rejects_extra_llm_fields(self):
        data = _valid_task_plan()
        data["steps"][0]["assigned_arm"] = "right"

        with self.assertRaisesRegex(ValueError, "unsupported field"):
            validate_task_plan(data, {"source_object", "destination_object"})

    def test_task_plan_validator_rejects_non_numeric_motion_constraints(self):
        data = _valid_task_plan()
        data["steps"][0]["motion_constraints"] = {"base_delta_x_m": "0.05"}

        with self.assertRaisesRegex(ValueError, "must be numeric"):
            validate_task_plan(data, {"source_object", "destination_object"})

    def test_task_plan_validator_rejects_nonsequential_step_id(self):
        data = _valid_task_plan()
        data["steps"][0]["step_id"] = "step_002"

        with self.assertRaisesRegex(ValueError, "step_id must be step_001"):
            validate_task_plan(data, {"source_object", "destination_object"})

    def test_task_plan_validator_preserves_structured_semantic_roles(self):
        data = {
            "intent": "move contents",
            "steps": [
                {
                    "step_id": "step_001",
                    "effect_type": "content_or_material_transfer",
                    "goal": "make contents from source_object end up in destination_object",
                    "target_object": "source_object",
                    "primary_object": "source_object",
                    "source_object": "source_object",
                    "destination_object": "destination_object",
                    "tool_object": None,
                    "protected_objects": ["protected_object"],
                    "constraints": ["source: source_object", "destination: destination_object", "avoid: protected_object"],
                    "motion_constraints": {},
                    "success_condition": "contents from source_object are in destination_object",
                }
            ],
            "safety_notes": [],
        }

        plan = validate_task_plan(data, {"source_object", "destination_object", "protected_object"})

        step = plan.steps[0]
        self.assertEqual(step.effect_type, "content_or_material_transfer")
        self.assertEqual(step.primary_object, "source_object")
        self.assertEqual(step.source_object, "source_object")
        self.assertEqual(step.destination_object, "destination_object")
        self.assertEqual(step.tool_object, None)
        self.assertEqual(step.protected_objects, ["protected_object"])
        self.assertEqual(step.to_dict()["destination_object"], "destination_object")

    def test_task_plan_validator_rejects_resource_application_missing_destination(self):
        data = {
            "intent": "apply material",
            "steps": [
                {
                    "step_id": "step_001",
                    "effect_type": "resource_or_tool_application",
                    "goal": "apply material from source_object to target_object",
                    "target_object": "target_object",
                    "primary_object": "target_object",
                    "source_object": "source_object",
                    "destination_object": None,
                    "tool_object": "source_object",
                    "protected_objects": [],
                    "constraints": ["source: source_object", "tool: source_object"],
                    "motion_constraints": {},
                    "success_condition": "target_object has received material from source_object",
                }
            ],
            "safety_notes": [],
        }

        with self.assertRaisesRegex(ValueError, "must set destination_object"):
            validate_task_plan(data, {"source_object", "target_object"})

    def test_task_plan_validator_rejects_unknown_structured_role_object(self):
        data = {
            "intent": "move contents",
            "steps": [
                {
                    "step_id": "step_001",
                    "effect_type": "content_or_material_transfer",
                    "goal": "make contents from source_object end up in missing_object",
                    "target_object": "source_object",
                    "primary_object": "source_object",
                    "source_object": "source_object",
                    "destination_object": "missing_object",
                    "tool_object": None,
                    "protected_objects": [],
                    "constraints": ["destination: missing_object"],
                    "motion_constraints": {},
                    "success_condition": "contents are moved",
                }
            ],
            "safety_notes": [],
        }

        with self.assertRaisesRegex(ValueError, "destination_object references unknown object"):
            validate_task_plan(data, {"source_object"})

    def test_plan_validator_accepts_registered_skill(self):
        plan = validate_plan(_valid_plan(), _planner_world(), _planner_bank())

        self.assertEqual(plan.calls[0].owner, "arm")
        self.assertEqual(plan.calls[0].target, "source_object")
        self.assertEqual(plan.calls[0].skill, "move_object")
        self.assertEqual(plan.unmapped_requests, [])

    def test_plan_validator_rejects_old_output_fields(self):
        data = _valid_plan()
        data["calls"][0]["object"] = data["calls"][0].pop("target")

        with self.assertRaisesRegex(ValueError, "missing required field"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_recovery_policy_output(self):
        data = _valid_plan()
        data["recovery_policy"] = "stop_on_failure"

        with self.assertRaisesRegex(ValueError, "unsupported field"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_free_text_constraints(self):
        data = _valid_plan()
        data["calls"][0]["constraints"] = ["keep upright"]

        with self.assertRaisesRegex(ValueError, "unsupported field"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_unregistered_skill(self):
        data = _valid_plan()
        data["calls"][0]["skill"] = "invented_skill"

        with self.assertRaisesRegex(ValueError, "unregistered skill"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_wrong_owner_for_skill(self):
        data = _valid_plan()
        data["calls"][0]["owner"] = "camera"

        with self.assertRaisesRegex(ValueError, "must use owner"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_target_role_mismatch(self):
        data = _valid_plan()
        data["calls"][0]["target"] = "destination_object"

        with self.assertRaisesRegex(ValueError, "target .* does not satisfy"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_missing_required_arg(self):
        data = _valid_plan()
        data["calls"][0]["args"] = {}

        with self.assertRaisesRegex(ValueError, "missing required args.destination"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_unknown_object_arg(self):
        data = _valid_plan()
        data["calls"][0]["args"]["destination"] = "missing_object"

        with self.assertRaisesRegex(ValueError, "unknown object"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_non_numeric_arg(self):
        data = _valid_plan()
        data["calls"][0]["skill"] = "transfer_liquid"
        data["calls"][0]["args"]["angle_deg"] = "90"

        with self.assertRaisesRegex(ValueError, "must be numeric"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_undeclared_runtime_arg(self):
        data = _valid_plan()
        data["calls"][0]["skill"] = "transfer_liquid"
        data["calls"][0]["args"]["amount_ml"] = 2

        with self.assertRaisesRegex(ValueError, "undeclared args"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_unknown_enum_arg_value(self):
        data = _valid_plan()
        data["calls"][0]["skill"] = "transfer_liquid"
        data["calls"][0]["args"]["transfer_method"] = "careful"

        with self.assertRaisesRegex(ValueError, "must be one of"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_rejects_nonsequential_step_ids(self):
        data = _valid_plan()
        data["calls"][0]["step_id"] = "step_002"

        with self.assertRaisesRegex(ValueError, "sequential"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_plan_validator_augments_unmapped_skill_bank_list_internally(self):
        data = {
            "intent": "unsupported",
            "calls": [],
            "unmapped_requests": [
                {
                    "step_id": "step_001",
                    "request": "unsupported request",
                    "reason": "no skill",
                    "required_capability": "unsupported",
                    "candidate_objects": ["source_object"],
                }
            ],
            "safety_notes": [],
        }

        plan = validate_plan(data, _planner_world(), _planner_bank())

        self.assertEqual(plan.unmapped_requests[0]["skill_bank_skills"], ["move_object", "transfer_liquid"])

    def test_plan_validator_rejects_llm_supplied_unmapped_skill_bank_list(self):
        data = {
            "intent": "unsupported",
            "calls": [],
            "unmapped_requests": [
                {
                    "step_id": "step_001",
                    "request": "unsupported request",
                    "reason": "no skill",
                    "required_capability": "unsupported",
                    "candidate_objects": ["source_object"],
                    "skill_bank_skills": ["move_object"],
                }
            ],
            "safety_notes": [],
        }

        with self.assertRaisesRegex(ValueError, "unsupported field"):
            validate_plan(data, _planner_world(), _planner_bank())

    def test_actual_skill_bank_contracts_are_structurally_valid(self):
        data = json.loads((ROOT / "robot_agent" / "configs" / "development_profile.yaml").read_text(encoding="utf-8"))["skill_bank"]

        validate_skill_bank(data)

        contracts = skill_bank_contracts(data)
        self.assertIn("move_object", contracts)
        self.assertIn("transfer_liquid", contracts)
        self.assertEqual(contracts["place_held_object"]["preconditions"][0], {"type": "robot_holding", "arg": "held"})

    def test_skill_bank_validator_rejects_legacy_contract_fields(self):
        data = _minimal_skill_bank()
        data["cross_scene_skills"]["move_object"]["legacy_aliases"] = ["place"]

        with self.assertRaisesRegex(ValueError, "unsupported field"):
            validate_skill_bank(data)

    def test_skill_bank_validator_rejects_invalid_precondition_arg(self):
        data = _minimal_skill_bank()
        data["cross_scene_skills"]["move_object"]["preconditions"] = [
            {"type": "robot_holding", "arg": "missing_object_arg"}
        ]

        with self.assertRaisesRegex(ValueError, "declared object arg"):
            validate_skill_bank(data)


if __name__ == "__main__":
    unittest.main()
