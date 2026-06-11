from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from robot_agent.config import load_config_file
from robot_agent.json_utils import extract_json_object
from robot_agent.llm import DeepSeekClient, LLMError
from robot_agent.planning.validator import skill_bank_skill_names, validate_plan, validate_skill_bank
from robot_agent.types import ArmAssignment, RobotState, SkillPlan, WorldObject


MAX_VALIDATION_REPAIR_ATTEMPTS = 1


class Planner:
    def __init__(self, llm: DeepSeekClient, root: Path, *, skill_bank: dict[str, Any] | None = None):
        self.llm = llm
        self.root = root
        self.tool_dir = root / "robot_agent" / "planning"
        self.skill_bank = skill_bank if skill_bank is not None else _load_development_skill_bank(root)
        validate_skill_bank(self.skill_bank)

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
        return "\n\n".join(
            [
                "You are planner. Return only valid JSON.",
                identity,
                f"Input:\n{input_contract}",
                roles,
                f"Output schema:\n{schema}",
                examples,
                f"Skill bank:\n{bank}",
            ]
        )

    def _llm_plan_with_validation_repair(self, payload: dict[str, Any], world: list[WorldObject]) -> SkillPlan:
        system = self._system_prompt()
        raw = self.llm.chat_json(system=system, user=payload)
        errors: list[str] = []
        for attempt in range(MAX_VALIDATION_REPAIR_ATTEMPTS + 1):
            try:
                plan = validate_plan(extract_json_object(raw), world, self.skill_bank)
                _validate_instruction_semantics(str(payload.get("instruction", "")), plan)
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


def _validate_instruction_semantics(instruction: str, plan: SkillPlan) -> None:
    if not _requires_clean_container(instruction):
        return
    if any(call.skill == "clean_container" for call in plan.calls):
        return
    for item in plan.unmapped_requests:
        text = " ".join(
            str(item.get(key, ""))
            for key in ["request", "reason", "required_capability", "attempted_skill"]
        ).lower()
        if "clean" in text or "清洗" in text or "洗净" in text or "clean_container" in text:
            return
    raise ValueError(
        "Cleaning outcomes must be represented by clean_container or by an "
        "unmapped_request explaining why clean_container cannot be used; do not "
        "replace a requested clean/rinse-ready outcome with transfer_liquid calls."
    )


_CLEANING_OUTCOME_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"清洗[^，。；]*干净",
        r"清洗到",
        r"洗干净",
        r"冲洗[^，。；]*干净",
        r"重新装样",
        r"make .* clean",
        r"clean .* container",
        r"clean .* vial",
        r"clean .* tube",
        r"rinse .* clean",
        r"ready .* reuse",
    ]
]


def _requires_clean_container(instruction: str) -> bool:
    return any(pattern.search(instruction) for pattern in _CLEANING_OUTCOME_PATTERNS)


def _load_development_skill_bank(root: Path) -> dict[str, Any]:
    profile = load_config_file(root / "robot_agent" / "configs" / "development_profile.yaml")
    skill_bank = profile.get("skill_bank")
    if isinstance(skill_bank, dict) and skill_bank:
        return skill_bank
    raise ValueError("development_profile.yaml must define a non-empty skill_bank")


def _repair_system_prompt(system: str, *, previous_output: str, validation_error: str, attempt: int) -> str:
    return "\n\n".join(
        [
            system,
            "Validation repair request:",
            f"Repair attempt: {attempt}",
            "The previous JSON output failed strict validation. Return a complete corrected JSON plan for the same input payload.",
            "Do not add intermediate task steps. Use only fields in the output schema.",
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
    for call in plan.calls:
        obj = objects_by_name.get(call.target or "")
        call.arm_side = _resolve_arm_assignment(call.owner, obj, instruction, robot_state)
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
    if _mentions(lower, "双臂", "两臂", "左右臂", "both arms", "two arms", "bimanual"):
        return "both"
    if _mentions(lower, "左臂", "左机械臂", "left arm", "left_arm"):
        return "left"
    if _mentions(lower, "右臂", "右机械臂", "right arm", "right_arm"):
        return "right"
    if obj is not None:
        preferred = _metadata_arm_assignment(obj)
        if preferred is not None:
            return preferred
        arm_from_pose = _arm_from_pose_y(obj.pose)
        if arm_from_pose is not None:
            return arm_from_pose
    return _default_arm_assignment(robot_state)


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
    aliases = item.metadata.get("aliases")
    if isinstance(aliases, list):
        hints.update(str(alias).lower() for alias in aliases if str(alias).strip())
    for key in ["label", "description"]:
        value = item.metadata.get(key)
        if isinstance(value, str) and value.strip():
            hints.add(value.lower())
    return hints


def _mentions(text: str, *needles: str) -> bool:
    return any(needle.lower() in text for needle in needles)
