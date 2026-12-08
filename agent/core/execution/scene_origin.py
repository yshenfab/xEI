from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Protocol

from core.execution.config_values import config_bool
from core.execution.execution_feedback import failed
from core.runtime.skills import MotionGoal
from open.types import Pose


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

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("scene_origin.enabled must be boolean")
        if not isinstance(self.stop_on_failure, bool):
            raise ValueError("scene_origin.stop_on_failure must be boolean")
        for name in ("name", "frame_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"scene_origin.{name} must not be empty")
            object.__setattr__(self, name, value.strip())
        object.__setattr__(self, "pose", _pose_from_config(self.pose))

    @classmethod
    def from_config(cls, data: dict[str, Any] | None = None) -> "SceneOriginConfig":
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("scene_origin config must be an object")
        return cls(
            enabled=config_bool(
                data.get("enabled", False), "scene_origin.enabled"
            ),
            name=str(data.get("name", "scene_origin")),
            frame_id=str(data.get("frame_id", "map")),
            pose=_pose_from_config(data.get("pose", {})),
            stop_on_failure=config_bool(
                data.get("stop_on_failure", True),
                "scene_origin.stop_on_failure",
            ),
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
        if self.config.stop_on_failure and result.get("ok") is not True:
            raise SceneOriginPreparationError(
                f"Scene origin preparation failed: {result.get('message', 'navigation failed')}",
                records=records,
            )
        return records


def _pose_from_config(value: Any) -> Pose:
    if not isinstance(value, dict):
        raise ValueError("scene_origin.pose must be an object")
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    unknown = set(value) - set(axes)
    if unknown:
        raise ValueError(
            "scene_origin.pose contains unsupported axes: "
            + ", ".join(sorted(unknown))
        )
    try:
        pose = {axis: float(value.get(axis, 0.0)) for axis in axes}
    except (TypeError, ValueError):
        raise ValueError("scene_origin.pose values must be numeric") from None
    invalid = [axis for axis, number in pose.items() if not math.isfinite(number)]
    if invalid:
        raise ValueError(
            "scene_origin.pose contains non-finite values: "
            + ", ".join(sorted(invalid))
        )
    return pose
