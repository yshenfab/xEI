from __future__ import annotations

from collections.abc import Callable, Sequence
from math import atan2, asin
from typing import Optional

from robot_agent.perception.world_grounding.grounding import WorldGrounding
from robot_agent.perception.world_grounding.schemas import ObjectInstance, RGBDFrame, WorldState
from robot_agent.types import Pose as AgentPose
from robot_agent.types import WorldObject


RGBDFrameProvider = Callable[[], Optional[RGBDFrame]]


class AgentWorldGroundingAdapter:
    """Adapt the perception WorldGrounding pipeline to agent WorldObject lists."""

    def __init__(
        self,
        pipeline: WorldGrounding,
        *,
        frame_provider: RGBDFrameProvider,
        target_queries: Sequence[str] | None = None,
    ):
        self.pipeline = pipeline
        self.frame_provider = frame_provider
        self.target_queries = list(target_queries or [])
        self.last_world_state: WorldState | None = None

    def ground(self) -> list[WorldObject]:
        frame = self.frame_provider()
        if frame is None:
            return []
        self.last_world_state = self.pipeline.ground(frame, target_queries=self.target_queries)
        return world_state_to_objects(self.last_world_state)


def world_state_to_objects(world_state: WorldState) -> list[WorldObject]:
    return [object_instance_to_world_object(obj, default_frame=world_state.frame_id) for obj in world_state.objects]


def object_instance_to_world_object(obj: ObjectInstance, *, default_frame: str) -> WorldObject:
    metadata = dict(obj.metadata)
    metadata.update(
        {
            "id": obj.id,
            "graspable": obj.graspable,
            "reachable": obj.reachable,
            "status": str(obj.status.value if hasattr(obj.status, "value") else obj.status),
        }
    )
    if obj.bbox_2d is not None:
        metadata["bbox_2d"] = {
            "x_min": obj.bbox_2d.x_min,
            "y_min": obj.bbox_2d.y_min,
            "x_max": obj.bbox_2d.x_max,
            "y_max": obj.bbox_2d.y_max,
        }
    if obj.bbox_3d is not None:
        metadata["bbox_3d_size"] = {
            "x": obj.bbox_3d.size.x,
            "y": obj.bbox_3d.size.y,
            "z": obj.bbox_3d.size.z,
        }
    return WorldObject(
        name=obj.label,
        pose=pose_to_agent_pose(obj.pose),
        skills=list(obj.skills),
        roles=list(obj.roles),
        confidence=obj.confidence,
        frame_id=obj.pose.frame_id or default_frame,
        metadata=metadata,
    )


def pose_to_agent_pose(pose) -> AgentPose:
    roll, pitch, yaw = quaternion_to_euler(
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    )
    return {
        "x": float(pose.position.x),
        "y": float(pose.position.y),
        "z": float(pose.position.z),
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
    }


def quaternion_to_euler(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = 1.5707963267948966 if sinp > 0 else -1.5707963267948966
    else:
        pitch = asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw
