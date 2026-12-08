from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from core.runtime.skills import MotionGoal
from open.types import SkillCall


SkillStatus = Literal["pending", "running", "succeeded", "failed"]


@dataclass
class CompiledSkillStep:
    index: int
    skill_call: SkillCall
    object_name: str
    object_skills: list[str]
    object_roles: list[str]
    motion_goals: list[MotionGoal]
    resolved_args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "skill_call": self.skill_call.to_dict(),
            "object_name": self.object_name,
            "object_skills": self.object_skills,
            "object_roles": self.object_roles,
            "resolved_args": self.resolved_args,
            "motion_goals": [goal.to_dict() for goal in self.motion_goals],
        }


@dataclass
class RuntimeFeedback:
    ok: bool
    stage: str
    status: SkillStatus
    message: str
    skill_call: dict[str, Any] | None = None
    motion_goal: dict[str, Any] | None = None
    suggested_recovery: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stage": self.stage,
            "status": self.status,
            "message": self.message,
            "skill_call": self.skill_call,
            "motion_goal": self.motion_goal,
            "suggested_recovery": self.suggested_recovery,
            "details": self.details,
        }


@dataclass
class RuntimeState:
    status: SkillStatus = "pending"
    current_skill: str | None = None
    current_object: str | None = None
    feedback: list[RuntimeFeedback] = field(default_factory=list)
    final_world: list[dict[str, Any]] = field(default_factory=list)
    current_robot_state: dict[str, Any] | None = None

    def add_feedback(self, feedback: RuntimeFeedback) -> None:
        self.feedback.append(feedback)
        self.status = feedback.status
        if feedback.skill_call:
            self.current_skill = str(feedback.skill_call.get("skill"))
            target = feedback.skill_call.get("target")
            self.current_object = str(target if target is not None else feedback.skill_call.get("owner"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "current_skill": self.current_skill,
            "current_object": self.current_object,
            "current_robot_state": self.current_robot_state,
            "final_world": self.final_world,
            "feedback": [item.to_dict() for item in self.feedback],
        }
