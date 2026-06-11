from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from robot_agent.perception.world_grounding.pose_estimators import PoseEstimate
from robot_agent.perception.world_grounding.schemas import (
    Detection,
    ObjectTemplate,
    Pose,
    Quaternion,
    RGBDFrame,
    Vector3,
)


class FoundationPoseModel(Protocol):
    def estimate_pose(self, *, rgb: Any, depth: Any, camera_info: Any, detection: Detection, mesh_path: str) -> Any:
        ...


@dataclass(frozen=True)
class FoundationPoseConfig:
    repo_path: Path | None = None
    checkpoint_path: Path | None = None
    object_model_root: Path | None = None
    device: str = "cuda"


class FoundationPoseBackend:
    """Callable backend for FoundationPoseEstimator.

    This class is intentionally import-light: the actual FoundationPose package
    and checkpoints are loaded only when a model_factory is supplied. That lets
    the rest of the agent be tested before GPU dependencies and weights exist.
    """

    def __init__(
        self,
        config: FoundationPoseConfig,
        *,
        model_factory: Any | None = None,
        model: FoundationPoseModel | None = None,
    ):
        self.config = config
        self._model_factory = model_factory
        self._model = model

    def is_ready(self) -> bool:
        return self._model is not None or self._model_factory is not None

    def __call__(
        self,
        frame: RGBDFrame,
        detection: Detection,
        template: ObjectTemplate | None = None,
    ) -> PoseEstimate:
        if template is None:
            raise RuntimeError("FoundationPose requires an ObjectTemplate with a mesh model.")
        mesh_path = self._resolve_mesh_path(template)
        model = self._get_model()
        raw = model.estimate_pose(
            rgb=frame.rgb,
            depth=frame.depth,
            camera_info=frame.camera_info,
            detection=detection,
            mesh_path=str(mesh_path),
        )
        return _pose_estimate_from_backend(raw, frame.camera_info.frame_id, detection.confidence)

    def _get_model(self) -> FoundationPoseModel:
        if self._model is not None:
            return self._model
        if self._model_factory is None:
            raise RuntimeError(
                "FoundationPose backend is configured but no model is loaded. "
                "Provide model_factory after installing FoundationPose and downloading checkpoints."
            )
        self._model = self._model_factory(self.config)
        return self._model

    def _resolve_mesh_path(self, template: ObjectTemplate) -> Path:
        if not template.mesh_path:
            raise RuntimeError(f"Object template {template.label!r} has no mesh_path for FoundationPose.")
        mesh_path = Path(template.mesh_path)
        if not mesh_path.is_absolute() and self.config.object_model_root is not None:
            mesh_path = self.config.object_model_root / mesh_path
        if not mesh_path.exists():
            raise FileNotFoundError(f"FoundationPose mesh file does not exist: {mesh_path}")
        return mesh_path


def _pose_estimate_from_backend(raw: Any, default_frame: str, default_confidence: float) -> PoseEstimate:
    if isinstance(raw, PoseEstimate):
        return raw
    if not isinstance(raw, dict):
        raise TypeError("FoundationPose model must return PoseEstimate or dict")

    pose = raw.get("pose")
    if isinstance(pose, Pose):
        converted_pose = pose
    elif isinstance(pose, dict):
        position = pose.get("position", pose)
        orientation = pose.get("orientation", {})
        converted_pose = Pose(
            frame_id=str(pose.get("frame_id", default_frame)),
            position=Vector3(float(position.get("x", 0.0)), float(position.get("y", 0.0)), float(position.get("z", 0.0))),
            orientation=Quaternion(
                float(orientation.get("x", 0.0)),
                float(orientation.get("y", 0.0)),
                float(orientation.get("z", 0.0)),
                float(orientation.get("w", 1.0)),
            ),
        )
    else:
        raise ValueError("FoundationPose result must include pose")

    return PoseEstimate(
        pose=converted_pose,
        confidence=float(raw.get("confidence", default_confidence)),
        bbox_3d=raw.get("bbox_3d"),
        point_count=int(raw.get("point_count", 0)),
    )
