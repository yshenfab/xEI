from __future__ import annotations

import math
import re
from typing import Any

from robot_agent.json_utils import require_fields
from robot_agent.types import SkillCall, SkillPlan, WorldObject


TOP_LEVEL_FIELDS = {"intent", "calls", "unmapped_requests", "safety_notes"}
CALL_FIELDS = {"step_id", "owner", "target", "skill", "args"}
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


def validate_plan(data: dict[str, Any], world: list[WorldObject], skill_bank: dict[str, Any]) -> SkillPlan:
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
    calls: list[SkillCall] = []
    step_ids: list[str] = []
    for index, raw in enumerate(data["calls"]):
        calls.append(_validate_call(raw, index, objects_by_name, contracts, skill_names))
        step_ids.append(calls[-1].step_id)

    unmapped = [
        _validate_unmapped_request(raw, index, objects_by_name, skill_names)
        for index, raw in enumerate(data["unmapped_requests"])
    ]
    step_ids.extend(item["step_id"] for item in unmapped)
    _validate_step_ids(step_ids)
    return SkillPlan(
        calls=calls,
        intent=intent,
        unmapped_requests=unmapped,
        safety_notes=list(data["safety_notes"]),
    )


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
        step_id=step_id,
    )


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
