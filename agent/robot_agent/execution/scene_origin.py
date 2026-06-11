from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from robot_agent.execution.execution_feedback import failed
from robot_agent.runtime.skills import MotionGoal
from robot_agent.types import Pose


class MotionGoalExecutor(Protocol):
    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class SceneOriginConfig:
    enabled: bool = False
    name: str = "scene_origin"
    frame_id: str = "map"
    pose: Pose = field(
        default_factory=lambda: {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        }
    )
    stop_on_failure: bool = True

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None) -> "SceneOriginConfig":
        data = data or {}
        return cls(
            enabled=_bool_from_config(data.get("enabled", False)),
            name=str(data.get("name", "scene_origin")),
            frame_id=str(data.get("frame_id", "map")),
            pose=_pose_from_config(data.get("pose", {})),
            stop_on_failure=_bool_from_config(data.get("stop_on_failure", True)),
        )


class SceneOriginPreparationError(RuntimeError):
    def __init__(self, message: str, *, records: list[dict[str, Any]]):
        super().__init__(message)
        self.records = records


class SceneOriginPreparer:
    """Move to a configured observation origin before scene perception."""

    def __init__(self, executor: MotionGoalExecutor, *, config: SceneOriginConfig | None = None):
        self.executor = executor
        self.config = config or SceneOriginConfig()

    @classmethod
    def from_config(cls, executor: MotionGoalExecutor, data: dict[str, Any] | None = None) -> "SceneOriginPreparer":
        return cls(executor, config=SceneOriginConfig.from_config(data))

    def prepare(self) -> list[dict[str, Any]]:
        if not self.config.enabled:
            return []

        goal = MotionGoal(
            "nav_to_pose",
            pose=dict(self.config.pose),
            metadata={
                "primitive": "NavigateToSceneOrigin",
                "phase": "pre_world_grounding",
                "frame_id": self.config.frame_id,
                "scene_origin": self.config.name,
            },
        )
        try:
            result = self.executor.execute(goal)
        except Exception as exc:
            result = failed(str(exc), action=goal.action, backend="scene_origin")

        records = [
            {
                "stage": "pre_world_grounding",
                "reason": "move_to_scene_origin_before_world_grounding",
                "motion_goal": goal.to_dict(),
                "result": result,
            }
        ]
        if self.config.stop_on_failure and not result.get("ok", False):
            raise SceneOriginPreparationError(
                f"Scene origin preparation failed: {result.get('message', 'navigation failed')}",
                records=records,
            )
        return records


def _pose_from_config(value: Any) -> Pose:
    pose = value if isinstance(value, dict) else {}
    return {
        "x": float(pose.get("x", 0.0)),
        "y": float(pose.get("y", 0.0)),
        "z": float(pose.get("z", 0.0)),
        "roll": float(pose.get("roll", 0.0)),
        "pitch": float(pose.get("pitch", 0.0)),
        "yaw": float(pose.get("yaw", 0.0)),
    }


def _bool_from_config(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)
