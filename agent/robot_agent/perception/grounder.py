from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from robot_agent.config import AgentConfig
from robot_agent.perception.world_grounding.foundationpose_client import (
    FoundationPoseServiceClient,
    FoundationPoseServiceConfig,
    FoundationPoseServiceGroundingAdapter,
)
from robot_agent.perception.world_grounding.object_registry import ObjectRegistry
from robot_agent.perception.operation_parameter_planner import OperationParameterPlanner
from robot_agent.perception.world_grounding.object_registry import RegisteredObject
from robot_agent.types import WorldObject


SYSTEM_OBJECT_POSES = {
    "camera": {"x": 0.45, "y": -0.36, "z": 0.45, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
    "linear_slide": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
    "mobile_base": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
}
SYSTEM_OBJECT_FRAMES = {"mobile_base": "map"}


class GroundingAdapter(Protocol):
    def ground(self) -> list[WorldObject]:
        ...


@dataclass
class FoundationPoseAdapter:
    """Adapter boundary for a real RGB-D + FoundationPose integration."""

    enabled: bool = False

    def estimate(self) -> list[WorldObject]:
        if not self.enabled:
            return []
        raise NotImplementedError("Connect RGB-D capture and FoundationPose here.")


class WorldGrounder:
    def __init__(
        self,
        foundation_pose: FoundationPoseAdapter | None = None,
        *,
        grounding_adapter: GroundingAdapter | None = None,
        strict_perception: bool = False,
        registry: ObjectRegistry | None = None,
        skill_runtime_bindings: dict | None = None,
    ):
        self.foundation_pose = foundation_pose or FoundationPoseAdapter(enabled=False)
        self.grounding_adapter = grounding_adapter
        self.strict_perception = strict_perception
        self.registry = registry or ObjectRegistry.from_project_root(Path(__file__).resolve().parents[2])
        self.operation_parameter_planner = OperationParameterPlanner(skill_runtime_bindings=skill_runtime_bindings)

    @classmethod
    def from_config(cls, config: AgentConfig, *, frame_provider=None) -> "WorldGrounder":
        foundationpose = config.foundationpose.get("foundationpose", {})
        strict_perception = bool(foundationpose.get("strict_perception", foundationpose.get("enabled", False)))
        registry = ObjectRegistry.from_project_root(config.project_root, overlay=config.object_registry)
        if foundationpose.get("enabled") and foundationpose.get("mode") == "service":
            service = foundationpose.get("service", {})
            client = FoundationPoseServiceClient(
                FoundationPoseServiceConfig(
                    base_url=str(service.get("base_url", "http://127.0.0.1:8088")),
                    estimate_endpoint=str(service.get("estimate_endpoint", "/estimate")),
                    timeout_s=float(service.get("timeout_s", 3.0)),
                    target_queries=tuple(service.get("target_queries", [])),
                    output_frame=str(service.get("output_frame", "robot_base")),
                )
            )
            return cls(
                grounding_adapter=FoundationPoseServiceGroundingAdapter(client, frame_provider=frame_provider),
                strict_perception=strict_perception,
                registry=registry,
                skill_runtime_bindings=config.skill_runtime_bindings,
            )
        return cls(
            strict_perception=strict_perception,
            registry=registry,
            skill_runtime_bindings=config.skill_runtime_bindings,
        )

    def ground(self) -> list[WorldObject]:
        if self.grounding_adapter is not None:
            try:
                grounded = self.grounding_adapter.ground()
            except Exception:
                if self.strict_perception:
                    raise
                grounded = []
            if grounded:
                return self._with_operation_parameters(self._with_static_system_objects(grounded))
            if self.strict_perception:
                raise RuntimeError("strict perception is enabled but no grounded objects were returned")
        estimated = self.foundation_pose.estimate()
        if estimated:
            return self._with_operation_parameters(self._with_static_system_objects(estimated))
        if self.strict_perception:
            raise RuntimeError("strict perception is enabled but no perception backend produced objects")
        return self._with_operation_parameters(self._mock_table_scene())

    def _mock_table_scene(self) -> list[WorldObject]:
        return [
            self._registry_object_to_world(item.name, _mock_pose_for(item, index), frame_id=_mock_frame_for(item))
            for index, item in enumerate(self.registry.objects)
        ]

    def _with_static_system_objects(self, objects: list[WorldObject]) -> list[WorldObject]:
        existing = {item.name for item in objects}
        merged = list(objects)
        for item in self._mock_table_scene():
            if item.name in existing or not item.has_role("vision_sensor", "linear_axis", "mobile_platform", "navigation_target"):
                continue
            merged.append(item)
        return merged

    def _with_operation_parameters(self, objects: list[WorldObject]) -> list[WorldObject]:
        return self.operation_parameter_planner.enrich(objects)

    def _registry_object_to_world(self, name: str, pose: dict[str, float], *, frame_id: str) -> WorldObject:
        item = self.registry.find(name)
        if item is None:
            raise KeyError(f"object registry does not contain {name!r}")
        metadata = dict(item.metadata)
        if item.mesh_path:
            metadata["mesh_path"] = item.mesh_path
        if item.point_cloud_path:
            metadata["point_cloud_path"] = item.point_cloud_path
        return WorldObject(
            name=item.name,
            pose=pose,
            skills=list(item.skills),
            roles=list(item.roles),
            confidence=1.0,
            frame_id=frame_id,
            metadata=metadata,
        )


def _mock_pose_for(item: RegisteredObject, index: int) -> dict[str, float]:
    system_pose = SYSTEM_OBJECT_POSES.get(item.name)
    if system_pose is not None:
        return dict(system_pose)
    return _fallback_table_pose(index)


def _mock_frame_for(item: RegisteredObject) -> str:
    value = item.metadata.get("frame_id")
    if isinstance(value, str) and value.strip():
        return value
    return SYSTEM_OBJECT_FRAMES.get(item.name, "robot_base")


def _fallback_table_pose(index: int) -> dict[str, float]:
    col = index % 4
    row = index // 4
    return {
        "x": 0.42 + 0.12 * col,
        "y": -0.24 + 0.16 * row,
        "z": 0.06,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
    }
