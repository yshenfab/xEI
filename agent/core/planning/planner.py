from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from open.config import load_config_file, normalize_development_profile
from open.json_utils import extract_json_object
from core.llm import DeepSeekClient, LLMError
from core.planning.validator import skill_bank_skill_names, validate_plan, validate_recipe_bank, validate_skill_bank
from open.types import ArmAssignment, RobotState, SkillPlan, WorldObject


MAX_VALIDATION_REPAIR_ATTEMPTS = 1


class Planner:
    def __init__(
        self,
        llm: DeepSeekClient,
        root: Path,
        *,
        skill_bank: dict[str, Any] | None = None,
        recipe_bank: dict[str, Any] | None = None,
    ):
        self.llm = llm
        self.root = root
        self.tool_dir = root / "core" / "planning"
        self.skill_bank = skill_bank if skill_bank is not None else _load_development_skill_bank(root)
        self.recipe_bank = recipe_bank if recipe_bank is not None else _load_development_recipe_bank(root)
        validate_skill_bank(self.skill_bank)
        validate_recipe_bank(self.recipe_bank, self.skill_bank)

    def plan(
        self,
        instruction: str,
        world: list[WorldObject],
        robot_state: RobotState | None = None,
        *,
        memory_context: dict[str, Any] | None = None,
    ) -> SkillPlan:
        if not self.llm.enabled:
            return _planner_failure_plan(
                instruction,
                world,
                self.skill_bank,
                "LLM planner unavailable: DEEPSEEK_API_KEY is not set",
            )

        payload = {
            "instruction": instruction,
            "world": [item.to_dict() for item in world],
            "robot_state": robot_state.to_dict() if robot_state is not None else {},
            "skill_bank": self.skill_bank,
            "recipe_bank": self.recipe_bank,
            "memory_context": memory_context or {},
        }
        try:
            plan = self._llm_plan_with_validation_repair(payload, world)
        except ValueError as exc:
            return _planner_failure_plan(
                instruction,
                world,
                self.skill_bank,
                f"LLM planner failed validation: {exc}",
            )
        except LLMError as exc:
            return _planner_failure_plan(
                instruction,
                world,
                self.skill_bank,
                f"LLM planner call failed: {exc}",
            )
        return _finalize_plan(plan, instruction, world, robot_state, memory_context=memory_context)

    def _system_prompt(self) -> str:
        prompt_dir = self.tool_dir / "prompts"
        identity = (prompt_dir / "identity.md").read_text(encoding="utf-8")
        input_contract = (prompt_dir / "input.md").read_text(encoding="utf-8")
        roles = (prompt_dir / "roles.md").read_text(encoding="utf-8")
        schema = (prompt_dir / "output_schema.json").read_text(encoding="utf-8")
        examples = (prompt_dir / "examples.md").read_text(encoding="utf-8")
        bank = json.dumps(self.skill_bank, ensure_ascii=False, indent=2)
        recipes = json.dumps(self.recipe_bank, ensure_ascii=False, indent=2)
        return "\n\n".join(
            [
                "You are planner. Return only valid JSON.",
                identity,
                f"Input:\n{input_contract}",
                roles,
                f"Output schema:\n{schema}",
                examples,
                f"Skill bank:\n{bank}",
                f"Recipe bank:\n{recipes}",
            ]
        )

    def _llm_plan_with_validation_repair(self, payload: dict[str, Any], world: list[WorldObject]) -> SkillPlan:
        system = self._system_prompt()
        raw = self.llm.chat_json(system=system, user=payload)
        errors: list[str] = []
        for attempt in range(MAX_VALIDATION_REPAIR_ATTEMPTS + 1):
            try:
                plan = validate_plan(extract_json_object(raw), world, self.skill_bank, self.recipe_bank)
                return plan
            except ValueError as exc:
                errors.append(str(exc))
                if attempt >= MAX_VALIDATION_REPAIR_ATTEMPTS:
                    break
                repair_system = _repair_system_prompt(
                    system,
                    previous_output=raw,
                    validation_error=str(exc),
                    attempt=attempt + 1,
                )
                try:
                    raw = self.llm.chat_json(system=repair_system, user=payload)
                except LLMError as repair_exc:
                    errors.append(f"repair attempt {attempt + 1} failed: {repair_exc}")
                    break
        raise ValueError("; ".join(errors))


def _load_development_skill_bank(root: Path) -> dict[str, Any]:
    profile = normalize_development_profile(load_config_file(root / "open" / "profiles" / "development_profile.yaml"))
    skill_bank = profile.get("skill_bank")
    if isinstance(skill_bank, dict) and skill_bank:
        return skill_bank
    raise ValueError("development_profile.yaml must define a non-empty skill_bank")


def _load_development_recipe_bank(root: Path) -> dict[str, Any]:
    profile = normalize_development_profile(load_config_file(root / "open" / "profiles" / "development_profile.yaml"))
    recipe_bank = profile.get("recipe_bank")
    return recipe_bank if isinstance(recipe_bank, dict) else {}


def _repair_system_prompt(system: str, *, previous_output: str, validation_error: str, attempt: int) -> str:
    return "\n\n".join(
        [
            system,
            "Validation repair request:",
            f"Repair attempt: {attempt}",
            "The previous JSON output failed strict validation. Return a complete corrected JSON plan for the same input payload.",
            "Do not add unrelated outcomes. You may select registered skills or configured recipes only. Use only fields in the output schema.",
            f"Validation error:\n{validation_error}",
            f"Previous output:\n{previous_output}",
        ]
    )


def _planner_failure_plan(
    instruction: str,
    world: list[WorldObject],
    skill_bank: dict[str, Any],
    reason: str,
) -> SkillPlan:
    return SkillPlan(
        calls=[],
        intent=instruction,
        unmapped_requests=[
            _unmapped_request(
                "step_001",
                instruction,
                world,
                skill_bank,
                reason=reason,
            )
        ],
        safety_notes=[],
    )


def _unmapped_request(
    step_id: str,
    request: str,
    world: list[WorldObject],
    skill_bank: dict[str, Any],
    *,
    reason: str,
    required_capability: str | None = None,
) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "request": request,
        "reason": reason,
        "required_capability": required_capability or request,
        "candidate_objects": [item.name for item in _mentioned_objects(request, world)],
        "skill_bank_skills": skill_bank_skill_names(skill_bank),
    }


def _finalize_plan(
    plan: SkillPlan,
    instruction: str,
    world: list[WorldObject],
    robot_state: RobotState | None,
    *,
    memory_context: dict[str, Any] | None = None,
) -> SkillPlan:
    objects_by_name = {item.name: item for item in world}
    arm_calls = [call for call in plan.calls if call.owner == "arm"]
    synchronized_bimanual = _requires_synchronized_bimanual(instruction) or (
        _requests_multiple_arms(instruction)
        and not _requests_independent_arms(instruction)
        and len(arm_calls) == 1
    )
    independent_dual_arm = (
        not synchronized_bimanual
        and _requests_multiple_arms(instruction)
        and len(arm_calls) >= 2
    )
    unresolved_dual_index = 0
    for call in plan.calls:
        obj = objects_by_name.get(call.target or "")
        if call.owner != "arm":
            call.arm_side = "none"
            continue
        explicit_side = _explicit_arm_for_call(call, instruction)
        if synchronized_bimanual:
            call.arm_side = "both"
        elif explicit_side is not None:
            call.arm_side = explicit_side
        elif independent_dual_arm:
            object_side = _object_arm_assignment(obj)
            if object_side in {"left", "right"}:
                call.arm_side = object_side
            else:
                call.arm_side = "right" if unresolved_dual_index % 2 == 0 else "left"
                unresolved_dual_index += 1
        else:
            call.arm_side = _resolve_arm_assignment(
                call.owner, obj, instruction, robot_state
            )
    if independent_dual_arm:
        note = "双臂步骤已分配给左右臂顺序执行；当前不执行未验证的同步双臂轨迹。"
        if note not in plan.safety_notes:
            plan.safety_notes.append(note)
    last_failure = (memory_context or {}).get("last_failure")
    if last_failure:
        note = f"Previous failure context: {last_failure.get('message')}"
        if note not in plan.safety_notes:
            plan.safety_notes.append(note)
    return plan


def _resolve_arm_assignment(
    owner: str,
    obj: WorldObject | None,
    instruction: str,
    robot_state: RobotState | None = None,
) -> ArmAssignment:
    if owner != "arm":
        return "none"
    lower = instruction.lower()
    if _requires_synchronized_bimanual(lower) or (
        _requests_multiple_arms(lower) and not _requests_independent_arms(lower)
    ):
        return "both"
    left_requested = _mentions(lower, "左臂", "左机械臂", "left arm", "left_arm")
    right_requested = _mentions(lower, "右臂", "右机械臂", "right arm", "right_arm")
    if left_requested and not right_requested:
        return "left"
    if right_requested and not left_requested:
        return "right"
    object_side = _object_arm_assignment(obj)
    if object_side is not None:
        return object_side
    return _default_arm_assignment(robot_state)


def _explicit_arm_for_call(
    call: Any,
    instruction: str,
) -> ArmAssignment | None:
    texts = []
    if isinstance(call.user_text, str) and call.user_text.strip():
        texts.append(call.user_text)
    target = str(call.target or "").strip()
    if target:
        for segment in re.split(r"[，。；;,.]|然后|随后|再", instruction):
            if target.lower() in segment.lower():
                texts.append(segment)
    for text in texts:
        lower = text.lower()
        left = _mentions(lower, "左臂", "左机械臂", "left arm", "left_arm")
        right = _mentions(lower, "右臂", "右机械臂", "right arm", "right_arm")
        if left != right:
            return "left" if left else "right"
    return None


def _object_arm_assignment(obj: WorldObject | None) -> ArmAssignment | None:
    if obj is None:
        return None
    preferred = _metadata_arm_assignment(obj)
    if preferred in {"left", "right"}:
        return preferred
    return _arm_from_pose_y(obj.pose)


def _requests_multiple_arms(instruction: str) -> bool:
    lower = instruction.lower()
    mentions_dual = _mentions(
        lower,
        "双臂",
        "两臂",
        "左右臂",
        "both arms",
        "two arms",
        "two-arm",
        "bimanual",
    )
    mentions_each_side = _mentions(
        lower, "左臂", "左机械臂", "left arm", "left_arm"
    ) and _mentions(lower, "右臂", "右机械臂", "right arm", "right_arm")
    return mentions_dual or mentions_each_side


def _requires_synchronized_bimanual(instruction: str) -> bool:
    lower = instruction.lower()
    if not _requests_multiple_arms(lower):
        return False
    if _requests_independent_arms(lower):
        return False
    return _mentions(
        lower,
        "协同",
        "同步",
        "同时",
        "一起",
        "交接",
        "共同",
        "coordinated",
        "synchronized",
        "simultaneously",
        "together",
        "handoff",
        "bimanual",
    )


def _requests_independent_arms(instruction: str) -> bool:
    return _mentions(
        instruction.lower(),
        "分别",
        "各自",
        "依次",
        "先左后右",
        "先右后左",
        "respectively",
        "separately",
        "one after another",
    )


def _metadata_arm_assignment(obj: WorldObject) -> ArmAssignment | None:
    for key in ["assigned_arm", "preferred_arm", "arm_side"]:
        value = obj.metadata.get(key)
        if value in {"left", "right", "both"}:
            return value
    return None


def _arm_from_pose_y(pose: dict[str, Any], *, deadband_m: float = 0.06) -> ArmAssignment | None:
    try:
        y = float(pose.get("y", 0.0))
    except (TypeError, ValueError):
        return None
    if y > deadband_m:
        return "left"
    if y < -deadband_m:
        return "right"
    return None


def _default_arm_assignment(robot_state: RobotState | None) -> ArmAssignment:
    if robot_state is not None:
        left_status = _arm_status(robot_state, "left")
        right_status = _arm_status(robot_state, "right")
        if right_status == "idle" and left_status != "idle":
            return "right"
        if left_status == "idle" and right_status != "idle":
            return "left"
        if right_status == "idle":
            return "right"
        if left_status == "idle":
            return "left"
    return "right"


def _arm_status(robot_state: RobotState, side: str) -> str | None:
    arm = robot_state.arms.get(side)
    if arm is None:
        return None
    if isinstance(arm, dict):
        status = arm.get("status")
    else:
        status = getattr(arm, "status", None)
    return str(status) if status is not None else None


def _mentioned_objects(text: str, world: list[WorldObject]) -> list[WorldObject]:
    scored: list[tuple[int, int, WorldObject]] = []
    lower = text.lower()
    for item in world:
        score, pos = _object_mention_score(item, lower)
        if score > 0:
            scored.append((pos, -score, item))
    return [item for _, _, item in sorted(scored, key=lambda row: (row[0], -row[1], row[2].name))]


def _object_mention_score(item: WorldObject, lower_text: str) -> tuple[int, int]:
    best_score = 0
    best_pos = 10**9
    for hint in _object_hints(item):
        pos = lower_text.find(hint)
        if pos < 0:
            continue
        score = len(hint)
        if score > best_score or (score == best_score and pos < best_pos):
            best_score = score
            best_pos = pos
    return best_score, best_pos


def _object_hints(item: WorldObject) -> set[str]:
    hints = {item.name.lower()}
    description = item.metadata.get("description")
    if isinstance(description, str) and description.strip():
        hints.add(description.lower())
    return hints


def _mentions(text: str, *needles: str) -> bool:
    return any(needle.lower() in text for needle in needles)
