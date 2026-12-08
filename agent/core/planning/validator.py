from __future__ import annotations

import math
import re
from typing import Any

from open.json_utils import require_fields
from open.types import SkillCall, SkillPlan, WorldObject


TOP_LEVEL_FIELDS = {"intent", "calls", "unmapped_requests", "safety_notes"}
CALL_FIELDS = {"step_id", "owner", "target", "skill", "args", "user_text"}
UNMAPPED_FIELDS = {
    "step_id",
    "request",
    "reason",
    "required_capability",
    "candidate_objects",
    "attempted_skill",
}
SKILL_BANK_FIELDS = {
    "bank_schema_version",
    "description",
    "update_policy",
    "contract_model",
    "cross_scene_skills",
    "domain_skill_banks",
}
SKILL_CONTRACT_FIELDS = {
    "description",
    "owner",
    "target",
    "args",
    "preconditions",
    "unsupported_requests",
    "internal_process",
}
ROLE_REQUIREMENT_FIELDS = {"optional", "any_world_object", "roles_any", "roles_all", "roles_none"}
ARG_ROLE_REQUIREMENT_FIELDS = {"any_world_object", "roles_any", "roles_all", "roles_none"}
ARG_SPEC_FIELDS = {"type", "required", "values", *ARG_ROLE_REQUIREMENT_FIELDS}
ARG_TYPES = {"object", "number", "string", "boolean", "enum"}
SKILL_OWNERS = {"arm", "camera", "linear_slide", "mobile_base", "external_device", "external_service"}
PRECONDITION_FIELDS = {"type", "arg"}
PRECONDITION_TYPES = {"robot_holding"}
STEP_ID_RE = re.compile(r"^step_[0-9]{3}$")
PLACEHOLDER_RE = re.compile(r"^\{([A-Za-z_][A-Za-z0-9_]*)\}$")
PLACEHOLDER_ANYWHERE_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
RECIPE_BANK_FIELDS = {"bank_schema_version", "description", "recipes"}
RECIPE_FIELDS = {"description", "parameters", "steps", "unsupported_requests"}
RECIPE_STEP_FIELDS = {"owner", "target", "skill", "args"}
RECIPE_PARAMETER_FIELDS = ARG_SPEC_FIELDS


def validate_skill_bank(skill_bank: dict[str, Any]) -> None:
    if not isinstance(skill_bank, dict):
        raise ValueError("skill bank must be an object")
    _reject_extra_fields(skill_bank, SKILL_BANK_FIELDS, "skill bank")
    if not isinstance(skill_bank.get("cross_scene_skills"), dict):
        raise ValueError("skill bank cross_scene_skills must be an object")
    if not isinstance(skill_bank.get("domain_skill_banks"), dict):
        raise ValueError("skill bank domain_skill_banks must be an object")
    _validate_domain_banks(skill_bank["domain_skill_banks"])

    seen: dict[str, str] = {}
    entries = list(_iter_skill_bank_contracts(skill_bank))
    if not entries:
        raise ValueError("skill bank must define at least one skill")
    for name, contract, path in entries:
        if name in seen:
            raise ValueError(f"skill bank defines duplicate skill {name!r} at {seen[name]} and {path}")
        seen[name] = path
        _validate_skill_contract(name, contract, path)


def validate_recipe_bank(recipe_bank: dict[str, Any] | None, skill_bank: dict[str, Any]) -> None:
    if not recipe_bank:
        return
    if not isinstance(recipe_bank, dict):
        raise ValueError("recipe bank must be an object")
    _reject_extra_fields(recipe_bank, RECIPE_BANK_FIELDS, "recipe bank")
    recipes = recipe_bank.get("recipes", {})
    if not isinstance(recipes, dict):
        raise ValueError("recipe bank recipes must be an object")

    contracts = skill_bank_contracts(skill_bank)
    for name, recipe in recipes.items():
        path = f"recipes.{name}"
        if not isinstance(name, str) or not name.strip():
            raise ValueError("recipe bank contains an empty recipe name")
        if not isinstance(recipe, dict):
            raise ValueError(f"recipe bank {path} must be an object")
        _reject_extra_fields(recipe, RECIPE_FIELDS, f"recipe bank {path}")
        description = recipe.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"recipe bank {path} description must be a non-empty string")
        parameters = recipe.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError(f"recipe bank {path} parameters must be an object")
        _validate_recipe_parameters_schema(parameters, path)
        steps = recipe.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"recipe bank {path} steps must be a non-empty list")
        for step_index, step in enumerate(steps):
            _validate_recipe_step_schema(step, step_index, recipe_name=name, parameters=parameters, contracts=contracts)
        _validate_string_list_field(recipe.get("unsupported_requests"), f"recipe bank {path} unsupported_requests")


def validate_plan(
    data: dict[str, Any],
    world: list[WorldObject],
    skill_bank: dict[str, Any],
    recipe_bank: dict[str, Any] | None = None,
) -> SkillPlan:
    require_fields(data, ["intent", "calls", "unmapped_requests", "safety_notes"], context="plan")
    _reject_extra_fields(data, TOP_LEVEL_FIELDS, "plan")
    intent = _require_string(data["intent"], "plan intent")
    if not isinstance(data["calls"], list):
        raise ValueError("plan calls must be a list")
    if not isinstance(data["unmapped_requests"], list):
        raise ValueError("plan unmapped_requests must be a list")
    if not isinstance(data["safety_notes"], list) or not all(isinstance(item, str) for item in data["safety_notes"]):
        raise ValueError("plan safety_notes must be a list of strings")

    objects_by_name = {item.name: item for item in world}
    contracts = skill_bank_contracts(skill_bank)
    skill_names = set(contracts)
    recipes = recipe_bank_recipes(recipe_bank or {})
    calls: list[SkillCall] = []
    raw_step_ids: list[str] = []
    expanded_recipe = False
    for index, raw in enumerate(data["calls"]):
        skill = _raw_call_skill(raw, index)
        if skill in skill_names:
            call = _validate_call(raw, index, objects_by_name, contracts, skill_names)
            calls.append(call)
            raw_step_ids.append(call.step_id)
            continue
        if skill in recipes:
            recipe_calls, raw_step_id = _validate_and_expand_recipe_call(
                raw,
                index,
                objects_by_name=objects_by_name,
                contracts=contracts,
                skill_names=skill_names,
                recipe=recipes[skill],
                recipe_name=skill,
            )
            calls.extend(recipe_calls)
            raw_step_ids.append(raw_step_id)
            expanded_recipe = True
            continue
        raise ValueError(f"plan call {index} uses unregistered skill or recipe: {skill}")

    unmapped = [
        _validate_unmapped_request(raw, index, objects_by_name, skill_names)
        for index, raw in enumerate(data["unmapped_requests"])
    ]
    raw_step_ids.extend(item["step_id"] for item in unmapped)
    _validate_step_ids(raw_step_ids)
    if expanded_recipe:
        _renumber_plan_items(calls, unmapped)
    _validate_step_ids([call.step_id for call in calls] + [item["step_id"] for item in unmapped])
    return SkillPlan(
        calls=calls,
        intent=intent,
        unmapped_requests=unmapped,
        safety_notes=list(data["safety_notes"]),
    )


def recipe_bank_recipes(recipe_bank: dict[str, Any]) -> dict[str, dict[str, Any]]:
    recipes = recipe_bank.get("recipes", {}) if isinstance(recipe_bank, dict) else {}
    if not isinstance(recipes, dict):
        return {}
    return {
        str(name): recipe
        for name, recipe in recipes.items()
        if str(name).strip() and isinstance(recipe, dict)
    }


def _validate_call(
    raw: Any,
    index: int,
    objects_by_name: dict[str, WorldObject],
    contracts: dict[str, dict[str, Any]],
    skill_names: set[str],
) -> SkillCall:
    if not isinstance(raw, dict):
        raise ValueError(f"plan call {index} must be an object")
    require_fields(raw, ["step_id", "owner", "target", "skill", "args"], context=f"plan call {index}")
    _reject_extra_fields(raw, CALL_FIELDS, f"plan call {index}")
    step_id = _require_step_id(raw["step_id"], f"plan call {index} step_id")
    owner = _require_string(raw["owner"], f"plan call {index} owner")
    skill = _require_string(raw["skill"], f"plan call {index} skill")
    if skill not in skill_names:
        raise ValueError(f"plan call {index} uses unregistered skill: {skill}")
    contract = contracts.get(skill, {})
    expected_owner = contract.get("owner")
    if not isinstance(expected_owner, str) or not expected_owner.strip():
        raise ValueError(f"skill bank contract for {skill!r} is missing owner")
    if owner != expected_owner:
        raise ValueError(f"plan call {index} skill {skill!r} must use owner {expected_owner!r}")
    target = _validate_target(raw["target"], contract, objects_by_name, index)
    if not isinstance(raw["args"], dict):
        raise ValueError(f"plan call {index} args must be an object")
    args = dict(raw["args"])
    user_text = raw.get("user_text", "")
    if user_text is not None and not isinstance(user_text, str):
        raise ValueError(f"plan call {index} user_text must be a string")
    _validate_required_args(skill, args, contract, index)
    _validate_known_args(skill, args, contract, index)
    _validate_object_args(args, objects_by_name, contract, index)
    _validate_numeric_args(args, contract, index)
    _validate_string_args(args, contract, index)
    _validate_boolean_args(args, contract, index)
    _validate_enum_args(args, contract, index)
    return SkillCall(
        owner=owner,
        skill=skill,
        target=target,
        args=args,
        user_text=user_text or "",
        step_id=step_id,
    )


def _validate_and_expand_recipe_call(
    raw: Any,
    index: int,
    *,
    objects_by_name: dict[str, WorldObject],
    contracts: dict[str, dict[str, Any]],
    skill_names: set[str],
    recipe: dict[str, Any],
    recipe_name: str,
) -> tuple[list[SkillCall], str]:
    if not isinstance(raw, dict):
        raise ValueError(f"plan call {index} must be an object")
    require_fields(raw, ["step_id", "owner", "target", "skill", "args"], context=f"plan call {index}")
    _reject_extra_fields(raw, CALL_FIELDS, f"plan call {index}")
    step_id = _require_step_id(raw["step_id"], f"plan call {index} step_id")
    owner = _require_string(raw["owner"], f"plan call {index} owner")
    if owner not in SKILL_OWNERS:
        raise ValueError(f"plan call {index} recipe {recipe_name!r} owner must be one of: {', '.join(sorted(SKILL_OWNERS))}")
    if not isinstance(raw["args"], dict):
        raise ValueError(f"plan call {index} args must be an object")

    parameters = recipe.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError(f"recipe {recipe_name!r} parameters must be an object")
    args = dict(raw["args"])
    unknown_args = sorted(set(args) - set(parameters))
    if unknown_args:
        raise ValueError(f"plan call {index} recipe {recipe_name!r} uses undeclared args: {', '.join(unknown_args)}")

    provided: dict[str, Any] = dict(args)
    target = raw["target"]
    if target is not None:
        if "target" not in parameters:
            raise ValueError(f"plan call {index} recipe {recipe_name!r} does not declare a target parameter")
        provided["target"] = _require_string(target, f"plan call {index} target")
    elif _parameter_required(parameters.get("target")):
        raise ValueError(f"plan call {index} target is required for selected recipe")

    _validate_recipe_parameter_values(recipe_name, provided, parameters, objects_by_name, index)
    _validate_recipe_owner(owner, recipe, recipe_name, index)

    expanded: list[SkillCall] = []
    steps = recipe.get("steps", [])
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"recipe {recipe_name!r} has no executable steps")
    for step_index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"recipe {recipe_name!r} step {step_index} must be an object")
        expanded_raw = {
            "step_id": f"step_{step_index + 1:03d}",
            "owner": _substitute_recipe_value(step.get("owner"), provided, f"recipe {recipe_name} step {step_index} owner"),
            "target": _substitute_recipe_value(step.get("target"), provided, f"recipe {recipe_name} step {step_index} target"),
            "skill": _substitute_recipe_value(step.get("skill"), provided, f"recipe {recipe_name} step {step_index} skill"),
            "args": _substitute_recipe_value(step.get("args", {}), provided, f"recipe {recipe_name} step {step_index} args"),
        }
        expanded.append(_validate_call(expanded_raw, index, objects_by_name, contracts, skill_names))
    return expanded, step_id


def _validate_recipe_parameter_values(
    recipe_name: str,
    provided: dict[str, Any],
    parameters: dict[str, Any],
    objects_by_name: dict[str, WorldObject],
    index: int,
) -> None:
    for name, spec in parameters.items():
        if _parameter_required(spec) and name not in provided:
            raise ValueError(f"plan call {index} recipe {recipe_name!r} missing required args.{name}")
    for name, value in provided.items():
        spec = parameters.get(name)
        if not isinstance(spec, dict):
            raise ValueError(f"plan call {index} recipe {recipe_name!r} uses undeclared parameter {name!r}")
        param_type = str(spec.get("type", "object"))
        if param_type == "object":
            if not isinstance(value, str):
                raise ValueError(f"plan call {index} recipe {recipe_name!r} parameter {name} must be an object name")
            obj = objects_by_name.get(value)
            if obj is None:
                raise ValueError(f"plan call {index} recipe {recipe_name!r} parameter {name} references unknown object: {value}")
            if not object_satisfies_requirements(obj, spec):
                raise ValueError(f"plan call {index} recipe {recipe_name!r} parameter {name} object {value!r} does not satisfy declared roles")
            continue
        if param_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"plan call {index} recipe {recipe_name!r} parameter {name} must be numeric")
            continue
        if param_type == "string":
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"plan call {index} recipe {recipe_name!r} parameter {name} must be a non-empty string")
            continue
        if param_type == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"plan call {index} recipe {recipe_name!r} parameter {name} must be boolean")
            continue
        if param_type == "enum":
            allowed = {str(item) for item in spec.get("values", [])}
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(f"plan call {index} recipe {recipe_name!r} parameter {name} must be one of: {', '.join(sorted(allowed))}")
            continue
        raise ValueError(f"recipe {recipe_name!r} parameter {name} uses unsupported type {param_type!r}")


def _validate_recipe_owner(owner: str, recipe: dict[str, Any], recipe_name: str, index: int) -> None:
    step_owners = {
        str(step.get("owner"))
        for step in recipe.get("steps", [])
        if isinstance(step, dict) and isinstance(step.get("owner"), str)
    }
    if len(step_owners) == 1 and owner not in step_owners:
        expected = next(iter(step_owners))
        raise ValueError(f"plan call {index} recipe {recipe_name!r} must use owner {expected!r}")


def _substitute_recipe_value(value: Any, parameters: dict[str, Any], context: str) -> Any:
    if isinstance(value, str):
        exact = PLACEHOLDER_RE.match(value.strip())
        if exact:
            name = exact.group(1)
            if name not in parameters:
                raise ValueError(f"{context} references missing recipe parameter {name!r}")
            return parameters[name]
        for name in PLACEHOLDER_ANYWHERE_RE.findall(value):
            if name not in parameters:
                raise ValueError(f"{context} references missing recipe parameter {name!r}")
        return PLACEHOLDER_ANYWHERE_RE.sub(lambda match: str(parameters[match.group(1)]), value)
    if isinstance(value, dict):
        return {
            str(key): _substitute_recipe_value(item, parameters, f"{context}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _substitute_recipe_value(item, parameters, f"{context}[{item_index}]")
            for item_index, item in enumerate(value)
        ]
    return value


def _validate_target(
    value: Any,
    contract: dict[str, Any],
    objects_by_name: dict[str, WorldObject],
    index: int,
) -> str | None:
    target_contract = contract.get("target", {})
    if value is None:
        if isinstance(target_contract, dict) and bool(target_contract.get("optional", False)):
            return None
        raise ValueError(f"plan call {index} target is required for selected skill")
    target_name = _require_string(value, f"plan call {index} target")
    target = objects_by_name.get(target_name)
    if target is None:
        raise ValueError(f"plan call {index} references unknown target: {target_name}")
    if not object_satisfies_requirements(target, target_contract):
        raise ValueError(f"plan call {index} target {target_name!r} does not satisfy selected skill target roles")
    return target_name


def _validate_unmapped_request(
    raw: Any,
    index: int,
    objects_by_name: dict[str, WorldObject],
    skill_names: set[str],
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"unmapped request {index} must be an object")
    require_fields(
        raw,
        ["step_id", "request", "reason", "required_capability", "candidate_objects"],
        context=f"unmapped request {index}",
    )
    _reject_extra_fields(raw, UNMAPPED_FIELDS, f"unmapped request {index}")
    candidate_objects = raw["candidate_objects"]
    if not isinstance(candidate_objects, list) or not all(isinstance(item, str) and item.strip() for item in candidate_objects):
        raise ValueError(f"unmapped request {index} candidate_objects must be a list of strings")
    unknown_candidates = sorted(set(candidate_objects) - set(objects_by_name))
    if unknown_candidates:
        raise ValueError(f"unmapped request {index} candidate_objects contains unknown object(s): {', '.join(unknown_candidates)}")
    result = {
        "step_id": _require_step_id(raw["step_id"], f"unmapped request {index} step_id"),
        "request": _require_string(raw["request"], f"unmapped request {index} request"),
        "reason": _require_string(raw["reason"], f"unmapped request {index} reason"),
        "required_capability": _require_string(raw["required_capability"], f"unmapped request {index} required_capability"),
        "candidate_objects": list(candidate_objects),
        "skill_bank_skills": sorted(skill_names),
    }
    if "attempted_skill" in raw:
        result["attempted_skill"] = _require_string(raw["attempted_skill"], f"unmapped request {index} attempted_skill")
    return result


def _validate_required_args(skill: str, args: dict[str, Any], contract: dict[str, Any], index: int) -> None:
    arg_contracts = _arg_contracts(contract)
    if not arg_contracts:
        return
    for key, spec in arg_contracts.items():
        if isinstance(spec, dict) and bool(spec.get("required", False)) and key not in args:
            raise ValueError(f"plan call {index} skill {skill!r} missing required args.{key}")


def _validate_known_args(skill: str, args: dict[str, Any], contract: dict[str, Any], index: int) -> None:
    allowed = set(_arg_contracts(contract))
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise ValueError(f"plan call {index} skill {skill!r} uses undeclared args: {', '.join(unknown)}")


def _validate_object_args(
    args: dict[str, Any],
    objects_by_name: dict[str, WorldObject],
    contract: dict[str, Any],
    index: int,
) -> None:
    arg_contracts = _arg_contracts(contract)
    for key, spec in arg_contracts.items():
        if key not in args or not isinstance(spec, dict) or spec.get("type") != "object":
            continue
        value = args[key]
        if not isinstance(value, str):
            raise ValueError(f"plan call {index} args.{key} must be a string object name")
        target = objects_by_name.get(value)
        if target is None:
            raise ValueError(f"plan call {index} args.{key} references unknown object: {value}")
        if not object_satisfies_requirements(target, spec):
            raise ValueError(f"plan call {index} args.{key} object {value!r} does not satisfy declared roles")


def _validate_numeric_args(args: dict[str, Any], contract: dict[str, Any], index: int) -> None:
    for key, spec in _arg_contracts(contract).items():
        if key not in args or not isinstance(spec, dict) or spec.get("type") != "number":
            continue
        value = args[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"plan call {index} args.{key} must be numeric")


def _validate_string_args(args: dict[str, Any], contract: dict[str, Any], index: int) -> None:
    for key, spec in _arg_contracts(contract).items():
        if key not in args or not isinstance(spec, dict) or spec.get("type") != "string":
            continue
        value = args[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"plan call {index} args.{key} must be a non-empty string")


def _validate_boolean_args(args: dict[str, Any], contract: dict[str, Any], index: int) -> None:
    for key, spec in _arg_contracts(contract).items():
        if key not in args or not isinstance(spec, dict) or spec.get("type") != "boolean":
            continue
        if not isinstance(args[key], bool):
            raise ValueError(f"plan call {index} args.{key} must be boolean")


def _validate_enum_args(args: dict[str, Any], contract: dict[str, Any], index: int) -> None:
    for key, spec in _arg_contracts(contract).items():
        if key not in args or not isinstance(spec, dict) or spec.get("type") != "enum":
            continue
        allowed_values = spec.get("values", [])
        if not isinstance(allowed_values, list):
            continue
        allowed = {str(item) for item in allowed_values}
        value = args[key]
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"plan call {index} args.{key} must be one of: {', '.join(sorted(allowed))}")


def _validate_step_ids(step_ids: list[str]) -> None:
    duplicates = sorted({step_id for step_id in step_ids if step_ids.count(step_id) > 1})
    if duplicates:
        raise ValueError(f"plan repeats step_id(s): {', '.join(duplicates)}")
    expected = {f"step_{index + 1:03d}" for index in range(len(step_ids))}
    actual = set(step_ids)
    if actual != expected:
        raise ValueError(f"plan step_id values must be sequential from step_001 through step_{len(step_ids):03d}")


def skill_bank_contracts(skill_bank: dict[str, Any]) -> dict[str, dict[str, Any]]:
    contracts: dict[str, dict[str, Any]] = {}
    for name, contract, _path in _iter_skill_bank_contracts(skill_bank):
        if isinstance(contract, dict):
            contracts[name] = contract
    return contracts


def skill_bank_skill_names(skill_bank: dict[str, Any]) -> list[str]:
    return sorted(skill_bank_contracts(skill_bank))


def object_satisfies_requirements(obj: WorldObject, spec: Any) -> bool:
    if not isinstance(spec, dict):
        return True
    if bool(spec.get("any_world_object", False)):
        return True
    roles = set(obj.roles)
    roles_all = _string_set(spec.get("roles_all"))
    if roles_all and not roles_all.issubset(roles):
        return False
    roles_any = _string_set(spec.get("roles_any"))
    if roles_any and not roles_any.intersection(roles):
        return False
    roles_none = _string_set(spec.get("roles_none"))
    if roles_none and roles_none.intersection(roles):
        return False
    return True


def _iter_skill_bank_contracts(skill_bank: dict[str, Any]):
    cross_scene = skill_bank.get("cross_scene_skills", {})
    if isinstance(cross_scene, dict):
        for name, contract in cross_scene.items():
            yield str(name), contract, f"cross_scene_skills.{name}"
    domain_banks = skill_bank.get("domain_skill_banks", {})
    if isinstance(domain_banks, dict):
        for domain_name, domain in domain_banks.items():
            if not isinstance(domain, dict) or not isinstance(domain.get("skills"), dict):
                continue
            for name, contract in domain["skills"].items():
                yield str(name), contract, f"domain_skill_banks.{domain_name}.skills.{name}"


def _validate_recipe_parameters_schema(parameters: dict[str, Any], path: str) -> None:
    for key, spec in parameters.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"recipe bank {path} parameters contains an empty parameter name")
        if not isinstance(spec, dict):
            raise ValueError(f"recipe bank {path} parameters.{key} must be an object")
        _reject_extra_fields(spec, RECIPE_PARAMETER_FIELDS, f"recipe bank {path} parameters.{key}")
        param_type = _require_string(spec.get("type"), f"recipe bank {path} parameters.{key}.type")
        if param_type not in ARG_TYPES:
            raise ValueError(f"recipe bank {path} parameters.{key}.type must be one of: {', '.join(sorted(ARG_TYPES))}")
        if not isinstance(spec.get("required"), bool):
            raise ValueError(f"recipe bank {path} parameters.{key}.required must be boolean")
        _validate_role_requirements(spec, f"recipe bank {path} parameters.{key}")
        if param_type != "object" and set(spec).intersection(ARG_ROLE_REQUIREMENT_FIELDS):
            raise ValueError(f"recipe bank {path} parameters.{key} role requirements are only valid for object parameters")
        if param_type == "object" and not _has_positive_role_requirement(spec):
            raise ValueError(f"recipe bank {path} parameters.{key} must declare object role requirements")
        if param_type == "enum":
            values = spec.get("values")
            if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
                raise ValueError(f"recipe bank {path} parameters.{key}.values must be a non-empty list of strings")
        elif "values" in spec:
            raise ValueError(f"recipe bank {path} parameters.{key}.values is only valid for enum parameters")


def _validate_recipe_step_schema(
    step: Any,
    step_index: int,
    *,
    recipe_name: str,
    parameters: dict[str, Any],
    contracts: dict[str, dict[str, Any]],
) -> None:
    context = f"recipe bank recipes.{recipe_name}.steps[{step_index}]"
    if not isinstance(step, dict):
        raise ValueError(f"{context} must be an object")
    require_fields(step, ["owner", "target", "skill", "args"], context=context)
    _reject_extra_fields(step, RECIPE_STEP_FIELDS, context)
    owner = _require_string(step["owner"], f"{context}.owner")
    skill = _require_string(step["skill"], f"{context}.skill")
    contract = contracts.get(skill)
    if contract is None:
        raise ValueError(f"{context}.skill references unregistered skill: {skill}")
    expected_owner = contract.get("owner")
    if isinstance(expected_owner, str) and expected_owner.strip() and owner != expected_owner:
        raise ValueError(f"{context}.skill {skill!r} must use owner {expected_owner!r}")
    _validate_recipe_placeholders(step.get("target"), parameters, f"{context}.target")
    if step["target"] is None and not bool(contract.get("target", {}).get("optional", False)):
        raise ValueError(f"{context}.target is required by skill {skill!r}")
    args = step.get("args")
    if not isinstance(args, dict):
        raise ValueError(f"{context}.args must be an object")
    arg_contracts = _arg_contracts(contract)
    unknown_args = sorted(set(args) - set(arg_contracts))
    if unknown_args:
        raise ValueError(f"{context}.args uses undeclared skill arg(s): {', '.join(unknown_args)}")
    missing_required = [
        key
        for key, spec in arg_contracts.items()
        if isinstance(spec, dict) and bool(spec.get("required", False)) and key not in args
    ]
    if missing_required:
        raise ValueError(f"{context}.args missing required skill arg(s): {', '.join(sorted(missing_required))}")
    _validate_recipe_placeholders(args, parameters, f"{context}.args")


def _validate_recipe_placeholders(value: Any, parameters: dict[str, Any], context: str) -> None:
    names: list[str] = []
    if isinstance(value, str):
        names = PLACEHOLDER_ANYWHERE_RE.findall(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_recipe_placeholders(item, parameters, f"{context}.{key}")
        return
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_recipe_placeholders(item, parameters, f"{context}[{index}]")
        return
    unknown = sorted(set(names) - set(parameters))
    if unknown:
        raise ValueError(f"{context} references unknown recipe parameter(s): {', '.join(unknown)}")


def _validate_skill_contract(name: str, contract: Any, path: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"skill bank {path} has an empty skill name")
    if not isinstance(contract, dict):
        raise ValueError(f"skill bank {path} must be an object")
    _reject_extra_fields(contract, SKILL_CONTRACT_FIELDS, f"skill bank {path}")

    description = contract.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"skill bank {path} description must be a non-empty string")

    owner = _require_string(contract.get("owner"), f"skill bank {path} owner")
    if owner not in SKILL_OWNERS:
        raise ValueError(f"skill bank {path} owner must be one of: {', '.join(sorted(SKILL_OWNERS))}")

    target = contract.get("target")
    if not isinstance(target, dict):
        raise ValueError(f"skill bank {path} target must be an object")
    _validate_role_requirements(target, f"skill bank {path} target", reject_extra=True)
    if not bool(target.get("optional", False)) and not _has_positive_role_requirement(target):
        raise ValueError(f"skill bank {path} target must declare role requirements or optional true")

    args = contract.get("args")
    if not isinstance(args, dict):
        raise ValueError(f"skill bank {path} args must be an object")
    _validate_arg_specs(args, path)
    _validate_preconditions(contract.get("preconditions"), args, path)
    _validate_string_list_field(contract.get("unsupported_requests"), f"skill bank {path} unsupported_requests")
    _validate_string_list_field(contract.get("internal_process"), f"skill bank {path} internal_process")


def _validate_arg_specs(args: dict[str, Any], path: str) -> None:
    for key, spec in args.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"skill bank {path} args contains an empty arg name")
        if not isinstance(spec, dict):
            raise ValueError(f"skill bank {path} args.{key} must be an object")
        _reject_extra_fields(spec, ARG_SPEC_FIELDS, f"skill bank {path} args.{key}")
        arg_type = _require_string(spec.get("type"), f"skill bank {path} args.{key}.type")
        if arg_type not in ARG_TYPES:
            raise ValueError(f"skill bank {path} args.{key}.type must be one of: {', '.join(sorted(ARG_TYPES))}")
        if not isinstance(spec.get("required"), bool):
            raise ValueError(f"skill bank {path} args.{key}.required must be boolean")
        _validate_role_requirements(spec, f"skill bank {path} args.{key}")
        if arg_type != "object" and set(spec).intersection(ARG_ROLE_REQUIREMENT_FIELDS):
            raise ValueError(f"skill bank {path} args.{key} role requirements are only valid for object args")
        if arg_type == "object" and not _has_positive_role_requirement(spec):
            raise ValueError(f"skill bank {path} args.{key} must declare object role requirements")
        if arg_type == "enum":
            values = spec.get("values")
            if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
                raise ValueError(f"skill bank {path} args.{key}.values must be a non-empty list of strings")
        elif "values" in spec:
            raise ValueError(f"skill bank {path} args.{key}.values is only valid for enum args")


def _validate_preconditions(preconditions: Any, args: dict[str, Any], path: str) -> None:
    if preconditions is None:
        return
    if not isinstance(preconditions, list):
        raise ValueError(f"skill bank {path} preconditions must be a list")
    for index, raw in enumerate(preconditions):
        context = f"skill bank {path} preconditions[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context} must be an object")
        require_fields(raw, ["type", "arg"], context=context)
        _reject_extra_fields(raw, PRECONDITION_FIELDS, context)
        precondition_type = _require_string(raw["type"], f"{context}.type")
        if precondition_type not in PRECONDITION_TYPES:
            raise ValueError(f"{context}.type must be one of: {', '.join(sorted(PRECONDITION_TYPES))}")
        arg = _require_string(raw["arg"], f"{context}.arg")
        arg_spec = args.get(arg)
        if not isinstance(arg_spec, dict) or arg_spec.get("type") != "object":
            raise ValueError(f"{context}.arg must reference a declared object arg")


def _validate_domain_banks(domain_banks: dict[str, Any]) -> None:
    for domain_name, domain in domain_banks.items():
        context = f"skill bank domain_skill_banks.{domain_name}"
        if not isinstance(domain_name, str) or not domain_name.strip():
            raise ValueError("skill bank domain_skill_banks contains an empty domain name")
        if not isinstance(domain, dict):
            raise ValueError(f"{context} must be an object")
        _reject_extra_fields(domain, {"description", "skills"}, context)
        description = domain.get("description")
        if description is not None and (not isinstance(description, str) or not description.strip()):
            raise ValueError(f"{context} description must be a non-empty string")
        if not isinstance(domain.get("skills"), dict):
            raise ValueError(f"{context} skills must be an object")


def _validate_role_requirements(spec: dict[str, Any], context: str, *, reject_extra: bool = False) -> None:
    if reject_extra:
        _reject_extra_fields(spec, ROLE_REQUIREMENT_FIELDS, context)
    for key in ["optional", "any_world_object"]:
        if key in spec and not isinstance(spec[key], bool):
            raise ValueError(f"{context}.{key} must be boolean")
    for key in ["roles_any", "roles_all", "roles_none"]:
        if key in spec and not _is_nonempty_string_list(spec[key]):
            raise ValueError(f"{context}.{key} must be a non-empty list of strings")


def _validate_string_list_field(value: Any, context: str) -> None:
    if value is None:
        return
    if not _is_nonempty_string_list(value):
        raise ValueError(f"{context} must be a non-empty list of strings")


def _has_positive_role_requirement(spec: dict[str, Any]) -> bool:
    return bool(spec.get("any_world_object", False)) or bool(_string_set(spec.get("roles_any"))) or bool(_string_set(spec.get("roles_all")))


def _is_nonempty_string_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item.strip() for item in value)


def _arg_contracts(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    args = contract.get("args", {})
    if not isinstance(args, dict):
        return {}
    return {
        str(key): value
        for key, value in args.items()
        if str(key).strip() and isinstance(value, dict)
    }


def _string_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {str(item) for item in value if str(item).strip()}


def _reject_extra_fields(data: dict[str, Any], allowed: set[str], context: str) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise ValueError(f"{context} contains unsupported field(s): {', '.join(extra)}")


def _raw_call_skill(raw: Any, index: int) -> str:
    if not isinstance(raw, dict):
        raise ValueError(f"plan call {index} must be an object")
    return _require_string(raw.get("skill"), f"plan call {index} skill")


def _parameter_required(spec: Any) -> bool:
    return isinstance(spec, dict) and bool(spec.get("required", False))


def _renumber_plan_items(calls: list[SkillCall], unmapped: list[dict[str, Any]]) -> None:
    next_index = 1
    for call in calls:
        call.step_id = f"step_{next_index:03d}"
        next_index += 1
    for item in unmapped:
        item["step_id"] = f"step_{next_index:03d}"
        next_index += 1


def _require_string(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string")
    if not value.strip():
        raise ValueError(f"{context} must not be empty")
    return value


def _require_step_id(value: Any, context: str) -> str:
    step_id = _require_string(value, context)
    if not STEP_ID_RE.match(step_id):
        raise ValueError(f"{context} must match step_###")
    return step_id
