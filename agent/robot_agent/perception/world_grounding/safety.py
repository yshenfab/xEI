"""Workspace and manipulation safety checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from .schemas import ObjectInstance, RiskLevel, SafetyState, Vector3


@dataclass(frozen=True)
class WorkspaceBounds:
    """Axis-aligned robot workspace in the WorldState frame."""

    min_xyz: Vector3
    max_xyz: Vector3

    def contains(self, point: Vector3) -> bool:
        return (
            self.min_xyz.x <= point.x <= self.max_xyz.x
            and self.min_xyz.y <= point.y <= self.max_xyz.y
            and self.min_xyz.z <= point.z <= self.max_xyz.z
        )


class SafetyChecker:
    """Evaluate coarse reachability and safety for grounded objects."""

    def __init__(
        self,
        workspace: WorkspaceBounds,
        min_table_clearance_z: float = 0.0,
    ):
        self.workspace = workspace
        self.min_table_clearance_z = min_table_clearance_z

    def is_reachable(self, obj: ObjectInstance) -> bool:
        return self.workspace.contains(obj.pose.position)

    def is_graspable(self, obj: ObjectInstance) -> bool:
        if not self.is_reachable(obj):
            return False
        if obj.pose.position.z < self.min_table_clearance_z:
            return False
        return obj.graspable or _has_grasp_skill(obj)

    def update_object_flags(self, obj: ObjectInstance) -> ObjectInstance:
        reachable = self.is_reachable(obj)
        graspable = reachable and (
            obj.graspable or _has_grasp_skill(obj)
        ) and obj.pose.position.z >= self.min_table_clearance_z
        return ObjectInstance(
            id=obj.id,
            label=obj.label,
            confidence=obj.confidence,
            pose=obj.pose,
            skills=obj.skills,
            roles=obj.roles,
            bbox_2d=obj.bbox_2d,
            bbox_3d=obj.bbox_3d,
            point_cloud_ref=obj.point_cloud_ref,
            graspable=graspable,
            reachable=reachable,
            status=obj.status,
            metadata=obj.metadata,
        )

    def evaluate_scene(self, objects: Iterable[ObjectInstance]) -> SafetyState:
        notes: List[str] = []
        risk = RiskLevel.LOW
        inside_any = False

        for obj in objects:
            inside = self.workspace.contains(obj.pose.position)
            inside_any = inside_any or inside
            if not inside:
                notes.append(f"{obj.id} outside workspace")
                risk = RiskLevel.MEDIUM

        if not notes:
            notes.append("All grounded objects are inside the configured workspace")

        return SafetyState(
            inside_workspace=inside_any,
            collision_risk=risk,
            notes=notes,
        )


def default_education_workspace() -> WorkspaceBounds:
    """Conservative tabletop workspace in base_link coordinates."""

    return WorkspaceBounds(
        min_xyz=Vector3(0.10, -0.45, 0.00),
        max_xyz=Vector3(0.85, 0.45, 0.90),
    )


def _has_grasp_skill(obj: ObjectInstance) -> bool:
    return bool({"pick_up_object", "move_object"} & set(obj.skills))
