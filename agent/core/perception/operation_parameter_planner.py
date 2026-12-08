from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, sin
from typing import Any

from open.teaching.pose_transform import compose_pose
from open.types import Pose, WorldObject


AXES = ["x", "y", "z", "roll", "pitch", "yaw"]


@dataclass(frozen=True)
class ObjectSize:
    x: float
    y: float
    z: float

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z}


class OperationParameterPlanner:
    """Generate deterministic local operation parameters from grounded objects."""

    def __init__(
        self,
        *,
        skill_action_bindings: dict[str, Any] | None = None,
        skill_runtime_bindings: dict[str, Any] | None = None,
    ):
        self.skill_aliases = _skill_aliases(skill_action_bindings or skill_runtime_bindings or {})

    def enrich(self, objects: list[WorldObject]) -> list[WorldObject]:
        return [self.enrich_object(obj) for obj in objects]

    def enrich_object(self, obj: WorldObject) -> WorldObject:
        if obj.has_role("system_motion", "mobile_platform", "linear_axis", "vision_sensor"):
            return obj

        size = _size_for(obj)
        metadata = dict(obj.metadata)
        source_args = dict(metadata.get("perception_args") or {})
        skill_args = dict(metadata.get("skill_args") or {})
        target_skill_args = dict(metadata.get("target_skill_args") or {})
        _apply_taught_offsets(skill_args, metadata.get("taught_skill_offsets"), obj.pose)
        _apply_taught_offsets(target_skill_args, metadata.get("taught_target_offsets"), obj.pose)
        _apply_taught_phase_trajectories(
            skill_args,
            metadata.get("taught_skill_phase_trajectories"),
            obj.pose,
        )
        _apply_taught_phase_trajectories(
            target_skill_args,
            metadata.get("taught_target_phase_trajectories"),
            obj.pose,
        )
        _apply_taught_gripper_positions(
            skill_args, metadata.get("taught_skill_gripper_positions")
        )
        _apply_taught_gripper_positions(
            target_skill_args, metadata.get("taught_target_gripper_positions")
        )

        if obj.has_role("movable") or self._has_skill_for(
            obj,
            "pick_up_object",
            "move_object",
            "pick",
            "transfer",
            "grasp_body",
            "grasp_handle",
        ):
            _merge_defaults(source_args, _pick_args(obj.pose, size, _pose_is_centroid(obj)))
        if self._has_skill_for(obj, "grasp_body"):
            _merge_nested_defaults(skill_args, "grasp_body", _grasp_body_args(size))
        if self._has_skill_for(obj, "grasp_handle") or obj.metadata.get("grasp_strategy") == "handle":
            _merge_nested_defaults(skill_args, "grasp_handle", _grasp_handle_args(size))
        if self._has_skill_for(obj, "transfer_liquid", "pour", "pour_bottle"):
            _merge_nested_defaults(skill_args, "transfer_liquid", _pour_source_args(size))
            _merge_nested_defaults(skill_args, "pour", _pour_source_args(size))
            _merge_nested_defaults(skill_args, "pour_bottle", _pour_source_args(size))
        if self._has_skill_for(obj, "twist_control", "twist"):
            _merge_nested_defaults(skill_args, "twist_control", _twist_args(obj.pose, size))
            _merge_nested_defaults(skill_args, "twist", _twist_args(obj.pose, size))
        if self._has_skill_for(obj, "toggle_control"):
            _merge_nested_defaults(skill_args, "toggle_control", _toggle_control_args(obj.pose, size))
        if self._has_skill_for(obj, "slide_control"):
            _merge_nested_defaults(skill_args, "slide_control", _slide_control_args(obj.pose, size))
        if self._has_skill_for(obj, "push_pull_control"):
            _merge_nested_defaults(skill_args, "push_pull_control", _push_pull_control_args(obj.pose, size))
        if obj.has_role("screen_target") or self._has_skill_for(obj, "swipe", "screen_tap", "screen_swipe", "press"):
            _merge_nested_defaults(skill_args, "swipe", _screen_swipe_args(obj.pose, size))
            _merge_nested_defaults(skill_args, "screen_tap", _screen_tap_args(obj.pose, size))
            _merge_nested_defaults(skill_args, "screen_swipe", _screen_swipe_args(obj.pose, size))
            _merge_nested_defaults(skill_args, "press", _screen_tap_args(obj.pose, size))
        if obj.has_role("surface", "place_target", "dump_target", "waste_container"):
            place_args = _place_target_args(obj.pose, size, _pose_is_centroid(obj))
            _merge_nested_defaults(target_skill_args, "place_held_object", place_args)
            _merge_nested_defaults(target_skill_args, "move_object", place_args)
            _merge_nested_defaults(target_skill_args, "place", place_args)
            _merge_nested_defaults(target_skill_args, "transfer", place_args)
        if obj.has_role("insert_target", "reaction_vessel"):
            insert_args = _insert_target_args(obj.pose, size, _pose_is_centroid(obj))
            _merge_nested_defaults(target_skill_args, "insert_object", insert_args)
            _merge_nested_defaults(target_skill_args, "insert", insert_args)
            _merge_nested_defaults(target_skill_args, "insert_electrode", insert_args)
        if obj.has_role("liquid_container", "reaction_vessel", "dump_target", "waste_container"):
            pour_target_args = _pour_target_args(obj.pose, size, _pose_is_centroid(obj))
            dispense_target_args = _dispense_target_args(obj.pose, size, _pose_is_centroid(obj))
            liquid_transfer_args = dict(pour_target_args)
            for key, value in dispense_target_args.items():
                if key != "target_pose":
                    liquid_transfer_args.setdefault(key, value)
            _merge_nested_defaults(target_skill_args, "transfer_liquid", liquid_transfer_args)
            _merge_nested_defaults(target_skill_args, "pour", pour_target_args)
            _merge_nested_defaults(target_skill_args, "pour_bottle", pour_target_args)

        metadata["operation_parameters"] = {
            "source": "deterministic_geometry_v1",
            "size": size.to_dict(),
            "pose_is_centroid": _pose_is_centroid(obj),
        }
        if source_args:
            metadata["perception_args"] = source_args
        if skill_args:
            metadata["skill_args"] = skill_args
        if target_skill_args:
            metadata["target_skill_args"] = target_skill_args

        return WorldObject(
            name=obj.name,
            pose=dict(obj.pose),
            skills=list(obj.skills),
            roles=list(obj.roles),
            confidence=obj.confidence,
            frame_id=obj.frame_id,
            metadata=metadata,
        )

    def _has_skill_for(self, obj: WorldObject, *skills: str) -> bool:
        if obj.has_skill(*skills):
            return True
        canonical = set(skills)
        return any(self.skill_aliases.get(skill) in canonical for skill in obj.skills)


def _pick_args(pose: Pose, size: ObjectSize, pose_is_centroid: bool) -> dict[str, Any]:
    pick = _tool_pose(
        pose,
        z_offset=0.0 if pose_is_centroid else _bounded(size.z * 0.35, 0.025, 0.08),
    )
    approach = dict(pick)
    approach["z"] += _bounded(size.z + 0.06, 0.10, 0.18)
    lift = dict(pick)
    lift["z"] += _bounded(size.z + 0.08, 0.12, 0.22)
    return {
        "pick_approach_pose": approach,
        "pick_pose": pick,
        "pick_lift_pose": lift,
    }


def _apply_taught_gripper_positions(
    skill_args: dict[str, Any], taught_positions: Any
) -> None:
    if not isinstance(taught_positions, dict):
        return
    for skill, phases in taught_positions.items():
        if not isinstance(skill, str) or not isinstance(phases, dict):
            continue
        target = skill_args.setdefault(skill, {})
        if not isinstance(target, dict):
            continue
        gripper_positions = target.setdefault("gripper_positions", {})
        if not isinstance(gripper_positions, dict):
            continue
        for phase, raw in phases.items():
            if not isinstance(phase, str):
                continue
            position = _gripper_position_value(raw)
            if position is None:
                continue
            gripper_positions.setdefault(phase, position)
            target.setdefault(f"{phase}_gripper_position", position)


def _gripper_position_value(raw: Any) -> float | None:
    if isinstance(raw, dict):
        raw = raw.get("position")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) and 0.0 <= value <= 0.044 else None


def _place_target_args(pose: Pose, size: ObjectSize, pose_is_centroid: bool) -> dict[str, Any]:
    top_z_offset = (size.z / 2.0 if pose_is_centroid else 0.0) + 0.015
    place = _tool_pose(pose, z_offset=top_z_offset)
    approach = dict(place)
    approach["z"] += _bounded(size.z + 0.08, 0.10, 0.20)
    retreat = dict(approach)
    return {
        "place_approach_pose": approach,
        "place_pose": place,
        "place_retreat_pose": retreat,
    }


def _grasp_body_args(size: ObjectSize) -> dict[str, Any]:
    approach_z = _bounded(size.z * 0.85, 0.08, 0.16)
    grasp_z = _bounded(size.z * 0.35, 0.03, 0.08)
    approach_x = -_bounded(size.x * 0.75 + 0.04, 0.08, 0.16)
    grasp_x = -_bounded(size.x * 0.25, 0.015, 0.05)
    return {
        "body_approach_offset": _offset(x=approach_x, z=approach_z),
        "body_grasp_offset": _offset(x=grasp_x, z=grasp_z),
    }


def _grasp_handle_args(size: ObjectSize) -> dict[str, Any]:
    approach_y = -_bounded(size.y * 0.85 + 0.04, 0.08, 0.18)
    grasp_y = -_bounded(size.y * 0.45, 0.035, 0.075)
    grasp_z = _bounded(size.z * 0.45, 0.04, 0.09)
    return {
        "handle_approach_offset": _offset(y=approach_y, z=grasp_z + 0.04),
        "handle_grasp_offset": _offset(y=grasp_y, z=grasp_z),
        "handle_lift_z": _bounded(size.z + 0.04, 0.08, 0.16),
    }


def _insert_target_args(pose: Pose, size: ObjectSize, pose_is_centroid: bool) -> dict[str, Any]:
    target = _top_center_pose(pose, size, pose_is_centroid, margin=0.01)
    approach = dict(target)
    approach["z"] += _bounded(size.z + 0.08, 0.10, 0.18)
    retract = dict(approach)
    return {
        "target_pose": target,
        "insert_approach_pose": approach,
        "insert_retract_pose": retract,
        "insert_depth": _bounded(size.z * 0.35, 0.025, 0.08),
    }


def _pour_source_args(size: ObjectSize) -> dict[str, Any]:
    return {
        "angle_deg": 120.0,
        "tilt_clearance": _bounded(size.z + 0.08, 0.12, 0.20),
    }


def _pour_target_args(pose: Pose, size: ObjectSize, pose_is_centroid: bool) -> dict[str, Any]:
    target = _top_center_pose(pose, size, pose_is_centroid, margin=0.03)
    approach = dict(target)
    approach["z"] += _bounded(size.z + 0.10, 0.14, 0.24)
    pour_pose = dict(target)
    pour_pose["z"] += _bounded(size.z + 0.04, 0.08, 0.16)
    recover = dict(approach)
    return {
        "target_pose": target,
        "pour_approach_pose": approach,
        "pour_pose": pour_pose,
        "pour_recover_pose": recover,
    }


def _dispense_target_args(pose: Pose, size: ObjectSize, pose_is_centroid: bool) -> dict[str, Any]:
    target = _top_center_pose(pose, size, pose_is_centroid, margin=0.02)
    approach = dict(target)
    approach["z"] += _bounded(size.z + 0.08, 0.10, 0.20)
    dispense = dict(target)
    dispense["z"] += _bounded(size.z * 0.25 + 0.02, 0.04, 0.10)
    retract = dict(approach)
    return {
        "target_pose": target,
        "dispense_approach_pose": approach,
        "dispense_pose": dispense,
        "dispense_retract_pose": retract,
        "clearance": _bounded(size.z + 0.08, 0.10, 0.20),
    }


def _screen_tap_args(pose: Pose, size: ObjectSize) -> dict[str, Any]:
    contact = _tool_pose(pose, z_offset=0.0)
    contact["pitch"] = 1.57
    depth = 0.008
    pressed = dict(contact)
    pressed["z"] -= depth
    approach = dict(contact)
    approach["z"] += _bounded(size.z * 0.5 + 0.04, 0.04, 0.08)
    retract = dict(approach)
    return {
        "target_pose": contact,
        "press_approach_pose": approach,
        "press_pose": pressed,
        "press_retract_pose": retract,
        "tap_approach_pose": approach,
        "tap_pose": pressed,
        "tap_retract_pose": retract,
        "press_depth": depth,
        "dwell_ms": 150,
    }


def _screen_swipe_args(pose: Pose, size: ObjectSize) -> dict[str, Any]:
    contact_start = _tool_pose(pose, z_offset=0.0)
    contact_end = dict(contact_start)
    contact_end["x"] += _bounded(size.x * 0.35, 0.03, 0.08)
    depth = 0.008
    pressed_start = dict(contact_start)
    pressed_start["z"] -= depth
    pressed_end = dict(contact_end)
    pressed_end["z"] -= depth
    approach = dict(contact_start)
    approach["z"] += _bounded(size.z * 0.5 + 0.04, 0.04, 0.08)
    release = dict(contact_end)
    release["z"] += _bounded(size.z * 0.5 + 0.04, 0.04, 0.08)
    return {
        "start_pose": pressed_start,
        "end_pose": pressed_end,
        "swipe_start_approach_pose": approach,
        "swipe_release_pose": release,
        "press_depth": depth,
        "dwell_ms": 150,
    }


def _twist_args(pose: Pose, size: ObjectSize) -> dict[str, Any]:
    twist = _tool_pose(pose, z_offset=0.0)
    approach = dict(twist)
    approach["z"] += _bounded(size.z * 0.5 + 0.05, 0.06, 0.12)
    retract = dict(approach)
    return {
        "twist_approach_pose": approach,
        "twist_pose": twist,
        "twist_retract_pose": retract,
        "dwell_ms": 300,
    }


def _toggle_control_args(pose: Pose, size: ObjectSize) -> dict[str, Any]:
    toggle = _tool_pose(pose, z_offset=0.0)
    approach = dict(toggle)
    approach["z"] += _bounded(size.z * 0.5 + 0.04, 0.04, 0.08)
    retract = dict(approach)
    return {
        "toggle_approach_pose": approach,
        "toggle_pose": toggle,
        "toggle_retract_pose": retract,
        "toggle_depth": 0.012,
        "dwell_ms": 150,
    }


def _slide_control_args(pose: Pose, size: ObjectSize) -> dict[str, Any]:
    start = _tool_pose(pose, z_offset=0.0)
    end = dict(start)
    end["x"] += _bounded(size.x * 0.35, 0.03, 0.08)
    approach = dict(start)
    approach["z"] += _bounded(size.z * 0.5 + 0.04, 0.04, 0.08)
    release = dict(approach)
    return {
        "slide_start_pose": start,
        "slide_end_pose": end,
        "slide_start_approach_pose": approach,
        "slide_release_pose": release,
        "contact_depth": 0.008,
        "dwell_ms": 150,
    }


def _push_pull_control_args(pose: Pose, size: ObjectSize) -> dict[str, Any]:
    contact = _tool_pose(pose, z_offset=0.0)
    approach = dict(contact)
    approach["z"] += _bounded(size.z * 0.5 + 0.05, 0.05, 0.10)
    retract = dict(approach)
    return {
        "push_pull_approach_pose": approach,
        "push_pull_contact_pose": contact,
        "push_pull_retract_pose": retract,
        "distance_m": _bounded(size.x * 0.35, 0.03, 0.08),
        "dwell_ms": 150,
    }


def _top_center_pose(pose: Pose, size: ObjectSize, pose_is_centroid: bool, *, margin: float) -> Pose:
    z_offset = (size.z / 2.0 if pose_is_centroid else 0.0) + margin
    return _tool_pose(pose, z_offset=z_offset)


def _tool_pose(pose: Pose, *, z_offset: float = 0.0) -> Pose:
    try:
        result = {axis: float(pose.get(axis, 0.0)) for axis in AXES}
        z_offset = float(z_offset)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("operation pose and offset must be numeric") from None
    if not all(isfinite(value) for value in result.values()) or not isfinite(z_offset):
        raise ValueError("operation pose and offset must be finite")
    result["z"] += z_offset
    result["pitch"] = 1.57
    return result


def _offset(
    *,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    roll: float = 0.0,
    pitch: float = 1.57,
    yaw: float = 0.0,
) -> Pose:
    return {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}


def _size_for(obj: WorldObject) -> ObjectSize:
    for key in ["bbox_3d_size", "computed_size", "default_size"]:
        size = _size_from_dict(obj.metadata.get(key))
        if size is not None:
            return size
    if obj.has_role("screen_target"):
        return ObjectSize(0.12, 0.02, 0.08)
    if obj.has_role("insert_tool"):
        return ObjectSize(0.01, 0.01, 0.12)
    if obj.has_role("surface", "place_target", "dump_target", "waste_container"):
        return ObjectSize(0.20, 0.20, 0.03)
    if obj.has_role("liquid_container", "cup_like", "reaction_vessel"):
        return ObjectSize(0.07, 0.07, 0.12)
    return ObjectSize(0.06, 0.06, 0.08)


def _size_from_dict(value: Any) -> ObjectSize | None:
    if not isinstance(value, dict):
        return None
    try:
        dimensions = tuple(float(value.get(axis, 0.0)) for axis in ("x", "y", "z"))
    except (TypeError, ValueError):
        return None
    if not all(isfinite(item) and item > 0.0 for item in dimensions):
        return None
    return ObjectSize(*dimensions)


def _pose_is_centroid(obj: WorldObject) -> bool:
    return "bbox_3d_size" in obj.metadata or "pose_point_count" in obj.metadata


def _skill_aliases(bindings: dict[str, Any]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for name, raw in bindings.items():
        if not isinstance(raw, dict):
            continue
        target = raw.get("action_template", raw.get("template", raw.get("skill")))
        if isinstance(target, str) and target.strip() and target != name:
            aliases[str(name)] = target
    return aliases


def _bounded(value: float, low: float, high: float) -> float:
    if not all(isfinite(item) for item in (value, low, high)) or low > high:
        raise ValueError("bounded operation value requires finite low <= high")
    return max(low, min(high, value))


def _merge_defaults(target: dict[str, Any], defaults: dict[str, Any]) -> None:
    for key, value in defaults.items():
        target.setdefault(key, value)


def _merge_nested_defaults(target: dict[str, Any], key: str, defaults: dict[str, Any]) -> None:
    existing = target.get(key)
    if not isinstance(existing, dict):
        target[key] = dict(defaults)
        return
    _merge_defaults(existing, defaults)


def _apply_taught_offsets(target: dict[str, Any], offsets: Any, object_pose: Pose) -> None:
    if not isinstance(offsets, dict):
        return
    for skill, raw_phases in offsets.items():
        if not isinstance(raw_phases, dict):
            continue
        skill_args = target.setdefault(str(skill), {})
        if not isinstance(skill_args, dict):
            continue
        for phase, raw_offset in raw_phases.items():
            if not isinstance(raw_offset, dict):
                continue
            skill_args.setdefault(str(phase), compose_pose(object_pose, raw_offset))


def _apply_taught_phase_trajectories(
    target: dict[str, Any], trajectories: Any, object_pose: Pose
) -> None:
    if not isinstance(trajectories, dict):
        return
    for skill, raw_phases in trajectories.items():
        if not isinstance(skill, str) or not isinstance(raw_phases, dict):
            continue
        skill_args = target.setdefault(skill, {})
        if not isinstance(skill_args, dict):
            continue
        phase_args = skill_args.setdefault("phase_trajectories", {})
        if not isinstance(phase_args, dict):
            continue
        for phase, raw_points in raw_phases.items():
            if not isinstance(phase, str) or not isinstance(raw_points, list):
                continue
            points: list[dict[str, Any]] = []
            for raw_point in raw_points:
                if not isinstance(raw_point, dict) or not isinstance(
                    raw_point.get("pose"), dict
                ):
                    continue
                point = dict(raw_point)
                point["pose"] = compose_pose(object_pose, raw_point["pose"])
                points.append(point)
            if points:
                phase_args.setdefault(phase, points)


def local_offset_to_pose(object_pose: Pose, offset: Pose) -> Pose:
    yaw = object_pose.get("yaw", 0.0)
    dx = offset.get("x", 0.0)
    dy = offset.get("y", 0.0)
    return {
        "x": object_pose.get("x", 0.0) + cos(yaw) * dx - sin(yaw) * dy,
        "y": object_pose.get("y", 0.0) + sin(yaw) * dx + cos(yaw) * dy,
        "z": object_pose.get("z", 0.0) + offset.get("z", 0.0),
        "roll": object_pose.get("roll", 0.0) + offset.get("roll", 0.0),
        "pitch": object_pose.get("pitch", 0.0) + offset.get("pitch", 0.0),
        "yaw": object_pose.get("yaw", 0.0) + offset.get("yaw", 0.0),
    }
