from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any, Iterable, TypedDict


class InterfaceValidationError(ValueError):
    """Raised when user-provided extension data does not match the public contract."""


class PoseDict(TypedDict, total=False):
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float


class MotionGoalDict(TypedDict, total=False):
    action: str
    pose: PoseDict | None
    relative: PoseDict | None
    joint_positions: list[float] | None
    gripper_open: bool | None
    gripper_position: float | None
    io: dict[str, Any] | None
    duration_ms: int | None
    metadata: dict[str, Any]


class ExecutionResultDict(TypedDict, total=False):
    ok: bool
    message: str
    status: str
    details: dict[str, Any]


class HealthStatusDict(TypedDict, total=False):
    ok: bool
    status: str
    message: str
    details: dict[str, Any]


class WorldObjectDict(TypedDict, total=False):
    name: str
    pose: PoseDict
    skills: list[str]
    roles: list[str]
    confidence: float
    frame_id: str
    metadata: dict[str, Any]


class WorldStateDict(TypedDict, total=False):
    objects: list[WorldObjectDict]
    frame_id: str
    timestamp: float | None
    metadata: dict[str, Any]


POSE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
MOTION_GOAL_FIELDS = {
    "action",
    "pose",
    "relative",
    "joint_positions",
    "gripper_open",
    "gripper_position",
    "io",
    "duration_ms",
    "metadata",
}


def require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InterfaceValidationError(f"{field_name} must be an object")
    return value


def optional_mapping(value: Any, field_name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    return dict(require_mapping(value, field_name))


def normalize_pose(value: Any, *, field_name: str = "pose", required: bool = False) -> PoseDict | None:
    if value is None:
        if required:
            raise InterfaceValidationError(f"{field_name} is required")
        return None
    raw = require_mapping(value, field_name)
    unknown_fields = set(raw) - set(POSE_FIELDS)
    if unknown_fields:
        raise InterfaceValidationError(
            f"{field_name} contains unsupported fields: {sorted(unknown_fields)}"
        )
    pose: PoseDict = {}
    for key in POSE_FIELDS:
        if key not in raw or raw[key] is None:
            continue
        if isinstance(raw[key], bool):
            raise InterfaceValidationError(f"{field_name}.{key} must be a finite number")
        try:
            value = float(raw[key])
        except (TypeError, ValueError):
            raise InterfaceValidationError(
                f"{field_name}.{key} must be a finite number"
            ) from None
        if not isfinite(value):
            raise InterfaceValidationError(f"{field_name}.{key} must be a finite number")
        pose[key] = value
    if required and not pose:
        raise InterfaceValidationError(f"{field_name} must contain at least one numeric pose field")
    return pose


def normalize_motion_goal(goal: Any) -> MotionGoalDict:
    raw = require_mapping(goal, "goal")
    unknown_fields = set(raw) - MOTION_GOAL_FIELDS
    if unknown_fields:
        raise InterfaceValidationError(
            f"goal contains unsupported fields: {sorted(unknown_fields)}"
        )
    action_value = raw.get("action", "")
    if not isinstance(action_value, str) or not action_value.strip():
        raise InterfaceValidationError("goal.action is required")
    action = action_value.strip()
    normalized: MotionGoalDict = {
        "action": action,
        "metadata": optional_mapping(raw.get("metadata", {}), "goal.metadata") or {},
    }
    if "pose" in raw:
        normalized["pose"] = normalize_pose(raw.get("pose"), field_name="goal.pose")
    if "relative" in raw:
        normalized["relative"] = normalize_pose(raw.get("relative"), field_name="goal.relative")
    if "joint_positions" in raw:
        value = raw.get("joint_positions")
        if value is None:
            normalized["joint_positions"] = None
        elif isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise InterfaceValidationError(
                "goal.joint_positions must be a list of finite numbers"
            )
        else:
            positions: list[float] = []
            for item in value:
                if isinstance(item, bool):
                    raise InterfaceValidationError(
                        "goal.joint_positions must be a list of finite numbers"
                    )
                try:
                    position = float(item)
                except (TypeError, ValueError):
                    raise InterfaceValidationError(
                        "goal.joint_positions must be a list of finite numbers"
                    ) from None
                if not isfinite(position):
                    raise InterfaceValidationError(
                        "goal.joint_positions must be a list of finite numbers"
                    )
                positions.append(position)
            normalized["joint_positions"] = positions
    if "gripper_open" in raw:
        value = raw.get("gripper_open")
        if value is not None and not isinstance(value, bool):
            raise InterfaceValidationError("goal.gripper_open must be a boolean")
        normalized["gripper_open"] = value
    if "gripper_position" in raw:
        value = raw.get("gripper_position")
        if value is None:
            normalized["gripper_position"] = None
        elif isinstance(value, bool):
            raise InterfaceValidationError(
                "goal.gripper_position must be a finite number"
            )
        else:
            try:
                position = float(value)
            except (TypeError, ValueError):
                raise InterfaceValidationError(
                    "goal.gripper_position must be a finite number"
                ) from None
            if not isfinite(position):
                raise InterfaceValidationError(
                    "goal.gripper_position must be a finite number"
                )
            normalized["gripper_position"] = position
    if "io" in raw:
        normalized["io"] = optional_mapping(raw.get("io"), "goal.io")
    if "duration_ms" in raw:
        value = raw.get("duration_ms")
        if value is None:
            normalized["duration_ms"] = None
        elif isinstance(value, bool):
            raise InterfaceValidationError("goal.duration_ms must be a non-negative integer")
        else:
            try:
                duration = float(value)
            except (TypeError, ValueError):
                raise InterfaceValidationError(
                    "goal.duration_ms must be a non-negative integer"
                ) from None
            if not isfinite(duration) or not duration.is_integer() or duration < 0.0:
                raise InterfaceValidationError(
                    "goal.duration_ms must be a non-negative integer"
                )
            normalized["duration_ms"] = int(duration)
    return normalized


def motion_goal(
    action: str,
    *,
    pose: Mapping[str, Any] | None = None,
    relative: Mapping[str, Any] | None = None,
    joint_positions: Iterable[float] | None = None,
    gripper_open: bool | None = None,
    gripper_position: float | None = None,
    io: Mapping[str, Any] | None = None,
    duration_ms: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> MotionGoalDict:
    return normalize_motion_goal(
        {
            "action": action,
            "pose": pose,
            "relative": relative,
            "joint_positions": joint_positions,
            "gripper_open": gripper_open,
            "gripper_position": gripper_position,
            "io": io,
            "duration_ms": duration_ms,
            "metadata": metadata or {},
        }
    )


def success_result(message: str = "ok", **details: Any) -> ExecutionResultDict:
    return {"ok": True, "status": "succeeded", "message": message, "details": details}


def failure_result(message: str, *, status: str = "failed", **details: Any) -> ExecutionResultDict:
    return {"ok": False, "status": status, "message": message, "details": details}


def normalize_execution_result(result: Any) -> ExecutionResultDict:
    raw = require_mapping(result, "result")
    if "ok" not in raw:
        raise InterfaceValidationError("result.ok is required")
    ok = raw["ok"]
    if not isinstance(ok, bool):
        raise InterfaceValidationError("result.ok must be a boolean")
    message = str(raw.get("message", "ok" if ok else "failed"))
    status = str(raw.get("status", "succeeded" if ok else "failed"))
    details = optional_mapping(raw.get("details", {}), "result.details") or {}
    return {"ok": ok, "status": status, "message": message, "details": details}


def normalize_string_list(values: Any, *, field_name: str) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    if not isinstance(values, Iterable):
        raise InterfaceValidationError(f"{field_name} must be a string or list of strings")
    return [str(item) for item in values if str(item).strip()]


def normalize_world_object(obj: Any) -> WorldObjectDict:
    raw = require_mapping(obj, "object")
    raw_name = raw.get("name", "")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise InterfaceValidationError("object.name is required")
    name = raw_name.strip()
    frame_id = raw.get("frame_id", "robot_base")
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise InterfaceValidationError(f"object[{name}].frame_id must not be empty")
    confidence = _finite_float(raw.get("confidence", 1.0), f"object[{name}].confidence")
    if not 0.0 <= confidence <= 1.0:
        raise InterfaceValidationError(f"object[{name}].confidence must be between 0 and 1")
    normalized: WorldObjectDict = {
        "name": name,
        "pose": normalize_pose(raw.get("pose"), field_name=f"object[{name}].pose", required=True) or {},
        "skills": normalize_string_list(raw.get("skills", []), field_name=f"object[{name}].skills"),
        "roles": normalize_string_list(raw.get("roles", []), field_name=f"object[{name}].roles"),
        "confidence": confidence,
        "frame_id": frame_id.strip(),
        "metadata": optional_mapping(raw.get("metadata", {}), f"object[{name}].metadata") or {},
    }
    return normalized


def world_object(
    name: str,
    pose: Mapping[str, Any],
    *,
    skills: Iterable[str] | None = None,
    roles: Iterable[str] | None = None,
    confidence: float = 1.0,
    frame_id: str = "robot_base",
    metadata: Mapping[str, Any] | None = None,
) -> WorldObjectDict:
    return normalize_world_object(
        {
            "name": name,
            "pose": pose,
            "skills": list(skills or []),
            "roles": list(roles or []),
            "confidence": confidence,
            "frame_id": frame_id,
            "metadata": metadata or {},
        }
    )


def normalize_world_state(value: Any) -> WorldStateDict:
    raw = require_mapping(value, "world_state")
    objects = raw.get("objects", [])
    if not isinstance(objects, Iterable) or isinstance(objects, (str, bytes)):
        raise InterfaceValidationError("world_state.objects must be a list")
    frame_id = raw.get("frame_id", "robot_base")
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise InterfaceValidationError("world_state.frame_id must not be empty")
    timestamp = raw.get("timestamp")
    if timestamp is not None:
        timestamp = _finite_float(timestamp, "world_state.timestamp")
    return {
        "objects": [normalize_world_object(item) for item in objects],
        "frame_id": frame_id.strip(),
        "timestamp": timestamp,
        "metadata": optional_mapping(raw.get("metadata", {}), "world_state.metadata") or {},
    }


def world_state(
    objects: Iterable[Mapping[str, Any]],
    *,
    frame_id: str = "robot_base",
    timestamp: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> WorldStateDict:
    return normalize_world_state(
        {
            "objects": list(objects),
            "frame_id": frame_id,
            "timestamp": timestamp,
            "metadata": metadata or {},
        }
    )


def _finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise InterfaceValidationError(f"{field_name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InterfaceValidationError(f"{field_name} must be a finite number") from None
    if not isfinite(number):
        raise InterfaceValidationError(f"{field_name} must be a finite number")
    return number
