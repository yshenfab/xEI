from __future__ import annotations

import math
import re
from typing import Any

from robot_agent.json_utils import require_fields
from robot_agent.types import TaskPlan, TaskPlanStep


EFFECT_TYPES = {
    "observation",
    "spatial_relation_change",
    "content_or_material_transfer",
    "resource_or_tool_application",
    "object_state_change",
    "configuration_change",
    "system_motion",
}

TOP_LEVEL_FIELDS = {"intent", "steps", "safety_notes"}
STEP_FIELDS = {
    "step_id",
    "effect_type",
    "goal",
    "target_object",
    "primary_object",
    "source_object",
    "destination_object",
    "tool_object",
    "protected_objects",
    "constraints",
    "motion_constraints",
    "success_condition",
}
STEP_ID_RE = re.compile(r"^step_[0-9]{3}$")


def validate_task_plan(data: dict[str, Any], world_object_names: set[str]) -> TaskPlan:
    require_fields(data, ["intent", "steps", "safety_notes"], context="task plan")
    _reject_extra_fields(data, TOP_LEVEL_FIELDS, "task plan")
    if not isinstance(data["intent"], str):
        raise ValueError("task plan intent must be a string")
    if not isinstance(data["steps"], list):
        raise ValueError("task plan steps must be a list")
    if not isinstance(data["safety_notes"], list):
        raise ValueError("task plan safety_notes must be a list")
    if not all(isinstance(item, str) for item in data["safety_notes"]):
        raise ValueError("task plan safety_notes must contain only strings")

    steps: list[TaskPlanStep] = []
    for index, raw in enumerate(data["steps"]):
        if not isinstance(raw, dict):
            raise ValueError(f"task plan step {index} must be an object")
        require_fields(
            raw,
            [
                "goal",
                "effect_type",
                "step_id",
                "target_object",
                "primary_object",
                "source_object",
                "destination_object",
                "tool_object",
                "protected_objects",
                "constraints",
                "motion_constraints",
                "success_condition",
            ],
            context=f"task plan step {index}",
        )
        _reject_extra_fields(raw, STEP_FIELDS, f"task plan step {index}")
        step_id = _require_string(raw["step_id"], index, "step_id")
        expected_step_id = _default_step_id(index)
        if not STEP_ID_RE.match(step_id) or step_id != expected_step_id:
            raise ValueError(f"task plan step {index} step_id must be {expected_step_id}")
        goal = _require_string(raw["goal"], index, "goal")
        target = _require_string(raw["target_object"], index, "target_object")
        if world_object_names and target not in world_object_names:
            raise ValueError(f"task plan step {index} references unknown object: {target}")
        effect_type = _require_string(raw["effect_type"], index, "effect_type")
        if effect_type not in EFFECT_TYPES:
            raise ValueError(f"task plan step {index} uses unknown effect_type: {effect_type}")
        primary_object = _require_string(raw["primary_object"], index, "primary_object")
        _validate_optional_world_object(primary_object, world_object_names, index, "primary_object")
        if primary_object != target:
            raise ValueError(f"task plan step {index} primary_object must match target_object")
        source_object = _optional_world_object(raw["source_object"], world_object_names, index, "source_object")
        destination_object = _optional_world_object(raw["destination_object"], world_object_names, index, "destination_object")
        tool_object = _optional_world_object(raw["tool_object"], world_object_names, index, "tool_object")
        if effect_type == "resource_or_tool_application" and destination_object is None and (source_object or tool_object):
            raise ValueError(
                f"task plan step {index} resource_or_tool_application with source_object or "
                "tool_object must set destination_object to the receiving target"
            )
        protected_objects = raw["protected_objects"]
        if not isinstance(protected_objects, list):
            raise ValueError(f"task plan step {index} protected_objects must be a list")
        protected = [
            _validate_optional_world_object(
                _require_string(item, index, "protected_objects"),
                world_object_names,
                index,
                "protected_objects",
            )
            for item in protected_objects
        ]
        constraints = raw["constraints"]
        if not isinstance(constraints, list):
            raise ValueError(f"task plan step {index} constraints must be a list")
        if not all(isinstance(item, str) for item in constraints):
            raise ValueError(f"task plan step {index} constraints must contain only strings")
        motion_constraints = raw["motion_constraints"]
        if not isinstance(motion_constraints, dict):
            raise ValueError(f"task plan step {index} motion_constraints must be an object")
        _validate_motion_constraints(motion_constraints, index)
        success_condition = _require_string(raw["success_condition"], index, "success_condition")
        steps.append(
            TaskPlanStep(
                goal=goal,
                target_object=target,
                effect_type=effect_type,
                primary_object=primary_object,
                source_object=source_object,
                destination_object=destination_object,
                tool_object=tool_object,
                protected_objects=protected,
                constraints=list(constraints),
                motion_constraints=dict(motion_constraints),
                success_condition=success_condition,
                step_id=step_id,
            )
        )

    return TaskPlan(
        intent=data["intent"],
        steps=steps,
        safety_notes=list(data["safety_notes"]),
    )


def _default_step_id(index: int) -> str:
    return f"step_{index + 1:03d}"


def _optional_world_object(value: Any, world_object_names: set[str], index: int, field: str) -> str | None:
    if value is None:
        return None
    return _validate_optional_world_object(_require_string(value, index, field), world_object_names, index, field)


def _validate_optional_world_object(value: str, world_object_names: set[str], index: int, field: str) -> str:
    if world_object_names and value not in world_object_names:
        raise ValueError(f"task plan step {index} {field} references unknown object: {value}")
    return value


def _reject_extra_fields(data: dict[str, Any], allowed: set[str], context: str) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise ValueError(f"{context} contains unsupported field(s): {', '.join(extra)}")


def _require_string(value: Any, index: int, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"task plan step {index} {field} must be a string")
    if not value.strip():
        raise ValueError(f"task plan step {index} {field} must not be empty")
    return value


def _validate_motion_constraints(motion_constraints: dict[Any, Any], index: int) -> None:
    for key, value in motion_constraints.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"task plan step {index} motion_constraints keys must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"task plan step {index} motion_constraints.{key} must be numeric")
