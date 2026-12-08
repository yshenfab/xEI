from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


Pose = dict[str, float]
ArmAssignment = Literal["left", "right", "both", "none"]
ArmStatus = Literal["idle", "busy", "error"]


def _default_arm_pose(side: str) -> Pose:
    y = 0.18 if side == "left" else -0.18
    return {"x": 0.35, "y": y, "z": 0.45, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}


@dataclass
class ArmRuntimeState:
    pose: Pose = field(default_factory=lambda: _default_arm_pose("right"))
    gripper_open: bool = True
    holding_object: str | None = None
    status: ArmStatus = "idle"
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pose": self.pose,
            "gripper_open": self.gripper_open,
            "holding_object": self.holding_object,
            "status": self.status,
            "last_error": self.last_error,
        }


def _default_arms() -> dict[str, ArmRuntimeState]:
    return {
        "left": ArmRuntimeState(pose=_default_arm_pose("left")),
        "right": ArmRuntimeState(pose=_default_arm_pose("right")),
    }


@dataclass
class RobotState:
    mode: Literal["idle", "executing", "error"] = "idle"
    arm_pose: Pose = field(default_factory=lambda: {"x": 0.35, "y": 0.0, "z": 0.45, "roll": 0.0, "pitch": 0.0, "yaw": 0.0})
    gripper_open: bool = True
    arms: dict[str, ArmRuntimeState] = field(default_factory=_default_arms)
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "arm_pose": self.arm_pose,
            "gripper_open": self.gripper_open,
            "arms": {
                side: state.to_dict() if hasattr(state, "to_dict") else dict(state)
                for side, state in self.arms.items()
            },
            "last_error": self.last_error,
        }


@dataclass
class WorldObject:
    name: str
    pose: Pose
    skills: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    confidence: float = 1.0
    frame_id: str = "robot_base"
    metadata: dict[str, Any] = field(default_factory=dict)

    def has_skill(self, *skills: str) -> bool:
        available = set(self.skills)
        return any(skill in available for skill in skills)

    def has_role(self, *roles: str) -> bool:
        available = set(self.roles)
        return any(role in available for role in roles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pose": self.pose,
            "skills": self.skills,
            "roles": self.roles,
            "confidence": self.confidence,
            "frame_id": self.frame_id,
            "metadata": self.metadata,
        }


@dataclass
class TaskPlanStep:
    goal: str
    target_object: str
    effect_type: str = "unspecified"
    primary_object: str = ""
    source_object: str | None = None
    destination_object: str | None = None
    tool_object: str | None = None
    protected_objects: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    motion_constraints: dict[str, Any] = field(default_factory=dict)
    assigned_arm: ArmAssignment = "right"
    coordination: Literal["sequential", "parallel", "synchronized"] = "sequential"
    arm_assignment_reason: str = ""
    success_condition: str = ""
    step_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "effect_type": self.effect_type,
            "goal": self.goal,
            "target_object": self.target_object,
            "primary_object": self.primary_object or self.target_object,
            "source_object": self.source_object,
            "destination_object": self.destination_object,
            "tool_object": self.tool_object,
            "protected_objects": self.protected_objects,
            "constraints": self.constraints,
            "motion_constraints": self.motion_constraints,
            "assigned_arm": self.assigned_arm,
            "coordination": self.coordination,
            "arm_assignment_reason": self.arm_assignment_reason,
            "success_condition": self.success_condition,
        }


@dataclass
class TaskPlan:
    intent: str
    steps: list[TaskPlanStep]
    safety_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "steps": [step.to_dict() for step in self.steps],
            "safety_notes": self.safety_notes,
        }


@dataclass
class SkillCall:
    owner: str
    skill: str
    target: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    user_text: str = ""
    expected_result: str = ""
    arm_side: ArmAssignment = "right"
    step_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "owner": self.owner,
            "target": self.target,
            "skill": self.skill,
            "args": self.args,
            "user_text": self.user_text,
            "arm_side": self.arm_side,
        }


@dataclass
class SkillPlan:
    calls: list[SkillCall]
    intent: str = ""
    unmapped_requests: list[dict[str, Any]] = field(default_factory=list)
    safety_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "calls": [call.to_dict() for call in self.calls],
            "unmapped_requests": self.unmapped_requests,
            "safety_notes": self.safety_notes,
        }


@dataclass
class ExecutionResult:
    ok: bool
    message: str
    pre_grounding: list[dict[str, Any]] = field(default_factory=list)
    executed: list[dict[str, Any]] = field(default_factory=list)
    world: list[dict[str, Any]] = field(default_factory=list)
    final_world: list[dict[str, Any]] = field(default_factory=list)
    plan: dict[str, Any] | None = None
    plan_preview: str | None = None
    needs_confirmation: bool = False
    user_feedback: list[dict[str, Any]] = field(default_factory=list)
    runtime_state: dict[str, Any] | None = None
    data_log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "message": self.message,
            "pre_grounding": self.pre_grounding,
            "executed": self.executed,
            "world": self.world,
            "final_world": self.final_world,
            "plan": self.plan,
            "plan_preview": self.plan_preview,
            "needs_confirmation": self.needs_confirmation,
            "user_feedback": self.user_feedback,
            "runtime_state": self.runtime_state,
            "data_log_path": self.data_log_path,
        }
