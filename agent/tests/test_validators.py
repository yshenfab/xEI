import json
import unittest
from pathlib import Path

from open.config import config_path, normalize_development_profile
from core.planning.validator import skill_bank_contracts, validate_plan, validate_recipe_bank, validate_skill_bank
from core.planning.task_planner.validator import validate_task_plan
from open.types import WorldObject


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


def _planner_recipe_bank() -> dict:
    return {
        "recipes": {
            "clean_container": {
                "description": "Clean a container with rinse solution and waste disposal.",
                "parameters": {
                    "target": {
                        "type": "object",
                        "required": True,
                        "roles_any": ["liquid_container"],
                    },
                    "waste": {
                        "type": "object",
                        "required": True,
                        "roles_any": ["waste_container", "dump_target"],
                    },
                    "cleaning_source": {
                        "type": "object",
                        "required": True,
                        "roles_any": ["cleaning_solution", "rinse_source"],
                    },
                },
                "steps": [
                    {
                        "owner": "arm",
                        "target": "{target}",
                        "skill": "transfer_liquid",
                        "args": {"destination": "{waste}", "transfer_method": "pour"},
                    },
                    {
                        "owner": "arm",
                        "target": "{cleaning_source}",
                        "skill": "transfer_liquid",
                        "args": {"destination": "{target}", "transfer_method": "pour"},
                    },
                    {
                        "owner": "arm",
                        "target": "{target}",
                        "skill": "transfer_liquid",
                        "args": {"destination": "{waste}", "transfer_method": "pour"},
                    },
                ],
            }
        }
    }


def _recipe_world() -> list[WorldObject]:
    pose = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
    return [
        WorldObject(name="beaker", pose=pose, roles=["liquid_container"]),
        WorldObject(name="waste_tub", pose=pose, roles=["waste_container", "dump_target", "liquid_container"]),
        WorldObject(name="rinse_bottle", pose=pose, roles=["cleaning_solution", "rinse_source", "liquid_container"]),
        WorldObject(name="source_object", pose=pose, roles=["movable", "liquid_container"]),
        WorldObject(name="destination_object", pose=pose, roles=["surface", "place_target", "liquid_container"]),
    ]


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

    def test_plan_validator_expands_registered_recipe(self):
        data = {
            "intent": "clean beaker",
            "calls": [
                {
                    "step_id": "step_001",
                    "owner": "arm",
                    "target": "beaker",
                    "skill": "clean_container",
                    "args": {"waste": "waste_tub", "cleaning_source": "rinse_bottle"},
                }
            ],
            "unmapped_requests": [],
            "safety_notes": [],
        }

        plan = validate_plan(data, _recipe_world(), _planner_bank(), _planner_recipe_bank())

        self.assertEqual([call.step_id for call in plan.calls], ["step_001", "step_002", "step_003"])
        self.assertEqual([call.skill for call in plan.calls], ["transfer_liquid", "transfer_liquid", "transfer_liquid"])
        self.assertEqual(plan.calls[0].target, "beaker")
        self.assertEqual(plan.calls[0].args["destination"], "waste_tub")
        self.assertEqual(plan.calls[1].target, "rinse_bottle")
        self.assertEqual(plan.calls[1].args["destination"], "beaker")

    def test_plan_validator_preserves_recipe_and_skill_order_after_expansion(self):
        data = {
            "intent": "clean beaker and move source_object",
            "calls": [
                {
                    "step_id": "step_001",
                    "owner": "arm",
                    "target": "beaker",
                    "skill": "clean_container",
                    "args": {"waste": "waste_tub", "cleaning_source": "rinse_bottle"},
                },
                {
                    "step_id": "step_002",
                    "owner": "arm",
                    "target": "source_object",
                    "skill": "move_object",
                    "args": {"destination": "destination_object"},
                },
            ],
            "unmapped_requests": [],
            "safety_notes": [],
        }

        plan = validate_plan(data, _recipe_world(), _planner_bank(), _planner_recipe_bank())

        self.assertEqual([call.step_id for call in plan.calls], ["step_001", "step_002", "step_003", "step_004"])
        self.assertEqual([call.skill for call in plan.calls], ["transfer_liquid", "transfer_liquid", "transfer_liquid", "move_object"])
        self.assertEqual(plan.calls[3].target, "source_object")

    def test_recipe_bank_validator_rejects_unknown_step_skill(self):
        recipe_bank = _planner_recipe_bank()
        recipe_bank["recipes"]["clean_container"]["steps"][0]["skill"] = "invented_skill"

        with self.assertRaisesRegex(ValueError, "unregistered skill"):
            validate_recipe_bank(recipe_bank, _planner_bank())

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
        profile = normalize_development_profile(json.loads(config_path(ROOT, "development_profile.yaml").read_text(encoding="utf-8")))
        data = profile["skill_bank"]

        validate_skill_bank(data)

        contracts = skill_bank_contracts(data)
        self.assertIn("move_object", contracts)
        self.assertIn("transfer_liquid", contracts)
        self.assertIn("twist_control", contracts)
        self.assertIn("toggle_control", contracts)
        self.assertIn("slide_control", contracts)
        self.assertIn("push_pull_control", contracts)
        self.assertNotIn("clean_container", contracts)
        self.assertNotIn("set_configuration", contracts)
        self.assertEqual(contracts["place_held_object"]["preconditions"][0], {"type": "robot_holding", "arg": "held"})

    def test_actual_development_profile_keeps_optional_skill_fields_last(self):
        profile = json.loads(config_path(ROOT, "development_profile.yaml").read_text(encoding="utf-8"))
        optional_order = [
            "default_args",
            "preconditions",
            "unsupported_requests",
            "internal_process",
            "domain",
            "domain_description",
        ]
        required_order = ["description", "owner", "target", "execution", "teaching", "args"]

        for name, skill in profile["skills"].items():
            keys = list(skill)
            expected_prefix = [key for key in required_order if key in skill]
            expected_suffix = [key for key in optional_order if key in skill]
            self.assertEqual(keys[: len(expected_prefix)], expected_prefix, name)
            self.assertEqual(keys[len(expected_prefix) :], expected_suffix, name)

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
