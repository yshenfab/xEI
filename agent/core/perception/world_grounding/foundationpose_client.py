from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urlparse
from urllib import request

from core.perception.world_grounding.rgbd_payload import rgbd_frame_to_payload
from core.perception.world_grounding.schemas import RGBDFrame
from open.types import WorldObject


Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]
RGBDFrameProvider = Callable[[], Optional[RGBDFrame]]


@dataclass(frozen=True)
class FoundationPoseServiceConfig:
    base_url: str
    estimate_endpoint: str = "/estimate"
    timeout_s: float = 3.0
    target_queries: tuple[str, ...] = ()
    output_frame: str = "robot_base"
    min_confidence: float = 0.7

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("FoundationPose base_url must not be empty")
        parsed_url = urlparse(self.base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("FoundationPose base_url must be an HTTP(S) URL")
        if not isinstance(self.estimate_endpoint, str) or not self.estimate_endpoint.strip():
            raise ValueError("FoundationPose estimate_endpoint must not be empty")
        timeout_s = _finite_number(self.timeout_s, "FoundationPose timeout_s")
        min_confidence = _finite_number(
            self.min_confidence, "FoundationPose min_confidence"
        )
        if timeout_s <= 0.0:
            raise ValueError("FoundationPose timeout_s must be positive")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("FoundationPose min_confidence must be between 0 and 1")
        if not isinstance(self.output_frame, str) or not self.output_frame.strip():
            raise ValueError("FoundationPose output_frame must not be empty")
        if isinstance(self.target_queries, (str, bytes)) or not isinstance(
            self.target_queries, Sequence
        ):
            raise ValueError("FoundationPose target_queries must be a list of strings")
        queries = tuple(_nonempty_string(item, "FoundationPose target query") for item in self.target_queries)
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        object.__setattr__(self, "estimate_endpoint", self.estimate_endpoint.strip())
        object.__setattr__(self, "timeout_s", timeout_s)
        object.__setattr__(self, "target_queries", queries)
        object.__setattr__(self, "output_frame", self.output_frame.strip())
        object.__setattr__(self, "min_confidence", min_confidence)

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
        queries = self.config.target_queries if target_queries is None else target_queries
        if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence):
            raise ValueError("FoundationPose target_queries must be a list of strings")
        normalized_queries = [
            _nonempty_string(item, "FoundationPose target query") for item in queries
        ]
        if scene_id is not None:
            scene_id = _nonempty_string(scene_id, "FoundationPose scene_id")
        payload = {
            "target_queries": normalized_queries,
            "scene_id": scene_id,
            "output_frame": self.config.output_frame,
        }
        if frame is not None:
            payload["rgbd"] = rgbd_frame_to_payload(frame)
        data = self._transport(self.config.estimate_url, payload, self.config.timeout_s)
        if not isinstance(data, dict):
            raise RuntimeError("FoundationPose service response must be a JSON object")
        if data.get("ok") is not True:
            raise RuntimeError(str(data.get("error", "FoundationPose service request failed")))
        objects = _objects_from_response(data)
        return [
            item
            for item in objects
            if item.confidence >= self.config.min_confidence
            and item.metadata.get("quality_accepted") is not False
        ]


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

    def ground(self, target_queries: Sequence[str] | None = None) -> list[WorldObject]:
        frame = self.frame_provider() if self.frame_provider is not None else None
        queries = target_queries if target_queries is not None else self.target_queries
        return self.client.estimate_scene(frame=frame, target_queries=queries)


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
    raw_name = item.get("name") or item.get("label") or item.get("id")
    name = _nonempty_string(raw_name, "FoundationPose object name")
    raw_pose = item.get("pose")
    pose = _agent_pose(raw_pose)
    raw_metadata = item.get("metadata", {})
    if not isinstance(raw_metadata, dict):
        raise ValueError(f"FoundationPose object {name!r} metadata must be an object")
    metadata = dict(raw_metadata)
    quality_accepted = metadata.get("quality_accepted")
    if quality_accepted is not None and not isinstance(quality_accepted, bool):
        raise ValueError(
            f"FoundationPose object {name!r} quality_accepted must be a boolean"
        )
    confidence = _finite_number(
        item.get("confidence", 1.0), f"FoundationPose object {name!r} confidence"
    )
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(
            f"FoundationPose object {name!r} confidence must be between 0 and 1"
        )
    pose_frame = raw_pose.get("frame_id") if isinstance(raw_pose, dict) else None
    frame_id = _nonempty_string(
        item.get("frame_id") or pose_frame or "robot_base",
        f"FoundationPose object {name!r} frame_id",
    )
    return WorldObject(
        name=name,
        pose=pose,
        skills=_string_list(item.get("skills", metadata.get("skills")), "skills"),
        roles=_string_list(item.get("roles", metadata.get("roles")), "roles"),
        confidence=confidence,
        frame_id=frame_id,
        metadata=metadata,
    )


def _agent_pose(raw_pose: Any) -> dict[str, float]:
    if not isinstance(raw_pose, dict):
        raise ValueError("FoundationPose object pose must be an object")
    if {"x", "y", "z"}.issubset(raw_pose):
        position = raw_pose
    else:
        position = raw_pose.get("position")
        if not isinstance(position, dict) or not {"x", "y", "z"}.issubset(position):
            raise ValueError("FoundationPose object pose must contain x, y, and z")
    return {
        axis: _finite_number(
            position[axis] if axis in {"x", "y", "z"} else raw_pose.get(axis, 0.0),
            f"FoundationPose object pose {axis}",
        )
        for axis in ("x", "y", "z", "roll", "pitch", "yaw")
    }


def _string_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"FoundationPose object {name} must be a list of strings")
    return [_nonempty_string(item, f"FoundationPose object {name} item") for item in value]


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value.strip()
