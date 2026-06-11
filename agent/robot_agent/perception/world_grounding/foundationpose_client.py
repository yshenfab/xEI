from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence
from urllib import request

from robot_agent.perception.world_grounding.rgbd_payload import rgbd_frame_to_payload
from robot_agent.perception.world_grounding.schemas import RGBDFrame
from robot_agent.types import WorldObject


Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]
RGBDFrameProvider = Callable[[], Optional[RGBDFrame]]


@dataclass(frozen=True)
class FoundationPoseServiceConfig:
    base_url: str
    estimate_endpoint: str = "/estimate"
    timeout_s: float = 3.0
    target_queries: tuple[str, ...] = ()
    output_frame: str = "robot_base"

    @property
    def estimate_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.estimate_endpoint.lstrip('/')}"


class FoundationPoseServiceClient:
    """HTTP client for an external FoundationPose perception service.

    The service is expected to run on the GPU machine. The agent only asks for
    the current grounded scene and consumes object poses in the robot frame.
    """

    def __init__(
        self,
        config: FoundationPoseServiceConfig,
        *,
        transport: Transport | None = None,
    ):
        self.config = config
        self._transport = transport or _post_json

    def estimate_scene(
        self,
        *,
        frame: RGBDFrame | None = None,
        target_queries: Sequence[str] | None = None,
        scene_id: str | None = None,
    ) -> list[WorldObject]:
        payload = {
            "target_queries": list(target_queries if target_queries is not None else self.config.target_queries),
            "scene_id": scene_id,
            "output_frame": self.config.output_frame,
        }
        if frame is not None:
            payload["rgbd"] = rgbd_frame_to_payload(frame)
        data = self._transport(self.config.estimate_url, payload, self.config.timeout_s)
        if data.get("ok") is False:
            raise RuntimeError(str(data.get("error", "FoundationPose service request failed")))
        return _objects_from_response(data)


class FoundationPoseServiceGroundingAdapter:
    """WorldGrounder adapter backed by the external FoundationPose service."""

    def __init__(
        self,
        client: FoundationPoseServiceClient,
        *,
        target_queries: Sequence[str] | None = None,
        frame_provider: RGBDFrameProvider | None = None,
    ):
        self.client = client
        self.target_queries = list(target_queries) if target_queries is not None else None
        self.frame_provider = frame_provider

    def ground(self) -> list[WorldObject]:
        frame = self.frame_provider() if self.frame_provider is not None else None
        return self.client.estimate_scene(frame=frame, target_queries=self.target_queries)


def _post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=timeout_s) as response:  # nosec B310 - configured local perception service URL
            return json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"FoundationPose service request failed: {exc}") from exc


def _objects_from_response(data: dict[str, Any]) -> list[WorldObject]:
    raw_objects = data.get("objects")
    if raw_objects is None and isinstance(data.get("world_state"), dict):
        raw_objects = data["world_state"].get("objects", [])
    if raw_objects is None:
        raw_objects = []
    if not isinstance(raw_objects, list):
        raise ValueError("FoundationPose service response must contain an objects list")
    return [_world_object_from_dict(item) for item in raw_objects]


def _world_object_from_dict(item: dict[str, Any]) -> WorldObject:
    if not isinstance(item, dict):
        raise ValueError("FoundationPose service object must be a JSON object")
    pose = _agent_pose(item.get("pose", {}))
    return WorldObject(
        name=str(item.get("name") or item.get("label") or item.get("id") or "object"),
        pose=pose,
        skills=_string_list(item.get("skills") or item.get("metadata", {}).get("skills")),
        roles=_string_list(item.get("roles") or item.get("metadata", {}).get("roles")),
        confidence=float(item.get("confidence", 1.0)),
        frame_id=str(item.get("frame_id") or item.get("pose", {}).get("frame_id") or "robot_base"),
        metadata=dict(item.get("metadata") or {}),
    )


def _agent_pose(raw_pose: dict[str, Any]) -> dict[str, float]:
    if {"x", "y", "z"}.issubset(raw_pose):
        return {
            "x": float(raw_pose.get("x", 0.0)),
            "y": float(raw_pose.get("y", 0.0)),
            "z": float(raw_pose.get("z", 0.0)),
            "roll": float(raw_pose.get("roll", 0.0)),
            "pitch": float(raw_pose.get("pitch", 0.0)),
            "yaw": float(raw_pose.get("yaw", 0.0)),
        }
    position = raw_pose.get("position", {})
    return {
        "x": float(position.get("x", 0.0)),
        "y": float(position.get("y", 0.0)),
        "z": float(position.get("z", 0.0)),
        "roll": float(raw_pose.get("roll", 0.0)),
        "pitch": float(raw_pose.get("pitch", 0.0)),
        "yaw": float(raw_pose.get("yaw", 0.0)),
    }


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]
