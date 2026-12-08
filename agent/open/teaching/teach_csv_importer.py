from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from open.config import load_config_file
from open.teaching.pose_transform import csv_row_pose, normalize_pose, relative_pose

MOVABLE_POSE_SOURCE = "teach_mat_apriltag"
IMMOVABLE_POSE_SOURCES = {"foundationpose", "fiducial", "probe", "manual_fixed_pose"}
VALID_MOBILITY = {"movable", "immovable"}
POSE_SOURCE_ALIASES = {
    "teach_mat": MOVABLE_POSE_SOURCE,
    "mat_apriltag": MOVABLE_POSE_SOURCE,
    "apriltag_mat": MOVABLE_POSE_SOURCE,
    "foundation_pose": "foundationpose",
    "tag": "fiducial",
    "apriltag": "fiducial",
    "manual": "manual_fixed_pose",
    "fixed_pose": "manual_fixed_pose",
}


@dataclass(frozen=True)
class TeachImportResult:
    patch: dict[str, Any]
    offsets: dict[str, dict[str, dict[str, dict[str, float]]]]
    gripper_positions: dict[str, dict[str, dict[str, dict[str, Any]]]] = field(
        default_factory=dict
    )
    phase_trajectories: dict[
        str, dict[str, dict[str, dict[str, list[dict[str, Any]]]]]
    ] = field(default_factory=dict)


@dataclass(frozen=True)
class TeachPoseContext:
    mobility: str
    pose_source: str


def import_teach_csv(csv_path: Path, annotation_path: Path) -> TeachImportResult:
    annotation = load_config_file(annotation_path)
    if not annotation:
        raise ValueError(f"annotation file is empty: {annotation_path}")
    csv_rows = _load_csv_rows(csv_path)
    root_object = _required_text(annotation, "object", context="annotation")
    skill = _required_text(annotation, "skill", context="annotation")
    _teach_pose_context(annotation, root_object, root_object=root_object)
    default_arm = _optional_text(annotation.get("arm"))
    waypoints = annotation.get("waypoints")
    if not isinstance(waypoints, list) or not waypoints:
        raise ValueError("annotation.waypoints must be a non-empty list")

    patch_objects: dict[str, dict[str, Any]] = {}
    offsets: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    gripper_positions: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    phase_trajectories: dict[
        str, dict[str, dict[str, dict[str, list[dict[str, Any]]]]]
    ] = {}
    for raw_waypoint in waypoints:
        if not isinstance(raw_waypoint, dict):
            raise ValueError("each waypoint annotation must be an object")
        index = _required_int(raw_waypoint, "index", context="waypoint")
        phase = _required_text(raw_waypoint, "phase", context=f"waypoint {index}")
        arm = _optional_text(raw_waypoint.get("arm")) or default_arm
        reference_object = _optional_text(raw_waypoint.get("reference_object")) or root_object
        scope = _waypoint_scope(raw_waypoint, reference_object=reference_object, root_object=root_object)
        row = _select_csv_row(csv_rows, index=index, arm=arm)
        _validate_csv_phase(row, index=index, expected_phase=phase)
        ee_pose = csv_row_pose(row)
        pose_context = _teach_pose_context(annotation, reference_object, root_object=root_object)
        object_pose = _object_pose_at_teach(annotation, reference_object)
        _check_pose_frame_matches_csv(annotation, reference_object, row)
        offset = relative_pose(object_pose, ee_pose)
        offset["source_index"] = index
        patch_object = patch_objects.setdefault(reference_object, {"name": reference_object, "metadata": {}})
        metadata = patch_object["metadata"]
        key = "taught_target_offsets" if scope == "target" else "taught_skill_offsets"
        metadata.setdefault(key, {}).setdefault(skill, {})[phase] = offset
        gripper_position = _optional_float(row.get("joint8"))
        if gripper_position is not None:
            gripper_key = (
                "taught_target_gripper_positions"
                if scope == "target"
                else "taught_skill_gripper_positions"
            )
            gripper_entry: dict[str, Any] = {
                "position": gripper_position,
                "source_index": index,
            }
            if arm:
                gripper_entry["arm"] = arm
            metadata.setdefault(gripper_key, {}).setdefault(skill, {})[
                phase
            ] = gripper_entry
            gripper_positions.setdefault(reference_object, {}).setdefault(
                gripper_key, {}
            ).setdefault(skill, {})[phase] = gripper_entry
        trajectory_key = (
            "taught_target_phase_trajectories"
            if scope == "target"
            else "taught_skill_phase_trajectories"
        )
        trajectory_entry: dict[str, Any] = {
            "pose": dict(offset),
            "source_index": index,
        }
        if arm:
            trajectory_entry["arm"] = arm
        if gripper_position is not None:
            trajectory_entry["gripper_position"] = gripper_position
        metadata.setdefault(trajectory_key, {}).setdefault(skill, {}).setdefault(
            phase, []
        ).append(trajectory_entry)
        phase_trajectories.setdefault(reference_object, {}).setdefault(
            trajectory_key, {}
        ).setdefault(skill, {}).setdefault(phase, []).append(trajectory_entry)
        pose_source_metadata = {
            "object_mobility": pose_context.mobility,
            "object_pose_source": pose_context.pose_source,
        }
        frame_id = _object_pose_frame_id_at_teach(annotation, reference_object)
        if frame_id:
            pose_source_metadata["frame_id"] = frame_id
        metadata.setdefault("taught_pose_sources", {}).setdefault(skill, {})[phase] = pose_source_metadata
        offsets.setdefault(reference_object, {}).setdefault(key, {}).setdefault(skill, {})[phase] = offset

    patch = {"object_registry": {"objects": list(patch_objects.values())}}
    return TeachImportResult(
        patch=patch,
        offsets=offsets,
        gripper_positions=gripper_positions,
        phase_trajectories=phase_trajectories,
    )


def apply_teach_patch(profile: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(profile, ensure_ascii=False))
    registry = result.setdefault("object_registry", {})
    objects = registry.setdefault("objects", [])
    if not isinstance(objects, list):
        raise ValueError("usage profile object_registry.objects must be a list")
    by_name = {item.get("name"): item for item in objects if isinstance(item, dict)}
    for patch_obj in patch.get("object_registry", {}).get("objects", []):
        if not isinstance(patch_obj, dict):
            continue
        name = patch_obj.get("name")
        if not isinstance(name, str) or not name:
            continue
        target = by_name.get(name)
        if target is None:
            target = {"name": name}
            objects.append(target)
            by_name[name] = target
        _deep_merge_in_place(target, patch_obj)
    return result


def dump_config(data: dict[str, Any], *, fmt: str = "json") -> str:
    if fmt == "json":
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if fmt == "yaml":
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError("YAML output requires PyYAML") from exc
        return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    raise ValueError(f"unsupported output format: {fmt}")


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"teach CSV has no waypoint rows: {path}")
    return rows


def _select_csv_row(rows: Iterable[dict[str, str]], *, index: int, arm: str | None) -> dict[str, str]:
    matches = [row for row in rows if int(row.get("index", "-1")) == index and (arm is None or row.get("arm") == arm)]
    if not matches:
        arm_message = f" and arm {arm!r}" if arm else ""
        raise ValueError(f"teach CSV has no row for waypoint index {index}{arm_message}")
    if len(matches) > 1:
        raise ValueError(f"teach CSV has multiple rows for waypoint index {index}; specify waypoint.arm")
    return matches[0]


def _validate_csv_phase(
    row: dict[str, str],
    *,
    index: int,
    expected_phase: str,
) -> None:
    recorded_phase = str(row.get("phase") or "").strip()
    raw_version = str(row.get("format_version") or "").strip()
    try:
        format_version = int(raw_version) if raw_version else 0
    except ValueError:
        format_version = 0
    if format_version >= 3 and not recorded_phase:
        raise ValueError(
            f"teach CSV waypoint {index} is format v{format_version} but has no phase"
        )
    if recorded_phase and recorded_phase != expected_phase:
        raise ValueError(
            f"teach CSV waypoint {index} phase {recorded_phase!r} does not match "
            f"annotation phase {expected_phase!r}"
        )


def _object_pose_at_teach(annotation: dict[str, Any], object_name: str) -> dict[str, float]:
    poses = annotation.get("object_poses_at_teach")
    if isinstance(poses, dict) and object_name in poses:
        return normalize_pose(poses[object_name], context=f"object_poses_at_teach.{object_name}")
    if object_name == annotation.get("object") and isinstance(annotation.get("object_pose_at_teach"), dict):
        return normalize_pose(annotation["object_pose_at_teach"], context="object_pose_at_teach")
    raise ValueError(f"annotation has no object pose at teach time for {object_name!r}")


def _object_pose_frame_id_at_teach(annotation: dict[str, Any], object_name: str) -> str | None:
    poses = annotation.get("object_poses_at_teach")
    if isinstance(poses, dict) and isinstance(poses.get(object_name), dict):
        return _pose_frame_id(poses[object_name])
    if object_name == annotation.get("object") and isinstance(annotation.get("object_pose_at_teach"), dict):
        return _pose_frame_id(annotation["object_pose_at_teach"])
    return None


def _check_pose_frame_matches_csv(annotation: dict[str, Any], object_name: str, row: dict[str, str]) -> None:
    pose_frame = _object_pose_frame_id_at_teach(annotation, object_name)
    csv_frame = str(row.get("base_frame") or "").strip()
    if pose_frame and csv_frame and pose_frame != csv_frame:
        raise ValueError(
            f"object pose frame {pose_frame!r} for {object_name!r} does not match "
            f"CSV base_frame {csv_frame!r}; convert object_pose_at_teach before import"
        )


def _teach_pose_context(annotation: dict[str, Any], object_name: str, *, root_object: str) -> TeachPoseContext:
    if object_name == root_object:
        raw_context: dict[str, Any] = annotation
        context_name = "annotation"
    else:
        contexts = annotation.get("object_pose_sources_at_teach")
        if not isinstance(contexts, dict) or object_name not in contexts:
            raise ValueError(
                "annotation.object_pose_sources_at_teach must describe pose source "
                f"for reference object {object_name!r}"
            )
        raw = contexts[object_name]
        if not isinstance(raw, dict):
            raise ValueError(f"object_pose_sources_at_teach.{object_name} must be an object")
        raw_context = raw
        context_name = f"object_pose_sources_at_teach.{object_name}"

    mobility = _normalize_mobility(
        _required_context_text(raw_context, ("object_mobility", "mobility"), context=context_name),
        context=context_name,
    )
    pose_source = _normalize_pose_source(
        _required_context_text(raw_context, ("object_pose_source", "pose_source"), context=context_name),
        context=context_name,
    )
    _validate_pose_source_for_mobility(mobility, pose_source, context=context_name)
    return TeachPoseContext(mobility=mobility, pose_source=pose_source)


def _required_context_text(data: dict[str, Any], keys: tuple[str, ...], *, context: str) -> str:
    for key in keys:
        value = _optional_text(data.get(key))
        if value is not None:
            return value
    joined = " or ".join(repr(key) for key in keys)
    raise ValueError(f"{context} missing required field {joined}")


def _normalize_mobility(value: str, *, context: str) -> str:
    normalized = value.strip().lower()
    if normalized not in VALID_MOBILITY:
        raise ValueError(f"{context}.object_mobility must be 'movable' or 'immovable'")
    return normalized


def _normalize_pose_source(value: str, *, context: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    normalized = POSE_SOURCE_ALIASES.get(normalized, normalized)
    valid_sources = {MOVABLE_POSE_SOURCE} | IMMOVABLE_POSE_SOURCES
    if normalized not in valid_sources:
        raise ValueError(
            f"{context}.object_pose_source must be one of "
            f"{sorted(valid_sources)!r}"
        )
    return normalized


def _validate_pose_source_for_mobility(mobility: str, pose_source: str, *, context: str) -> None:
    if mobility == "movable" and pose_source != MOVABLE_POSE_SOURCE:
        raise ValueError(
            f"{context}: movable objects must use object_pose_source "
            f"{MOVABLE_POSE_SOURCE!r} during teach import"
        )
    if mobility == "immovable" and pose_source not in IMMOVABLE_POSE_SOURCES:
        raise ValueError(
            f"{context}: immovable objects must use FoundationPose or an "
            "immovable-object fallback pose source"
        )


def _pose_frame_id(pose: dict[str, Any]) -> str | None:
    frame_id = pose.get("frame_id")
    if frame_id is None:
        return None
    text = str(frame_id).strip()
    return text or None


def _waypoint_scope(raw_waypoint: dict[str, Any], *, reference_object: str, root_object: str) -> str:
    scope = _optional_text(raw_waypoint.get("scope"))
    if scope is None:
        return "skill" if reference_object == root_object else "target"
    if scope not in {"skill", "target"}:
        raise ValueError("waypoint.scope must be 'skill' or 'target'")
    return scope


def _required_text(data: dict[str, Any], key: str, *, context: str) -> str:
    value = _optional_text(data.get(key))
    if value is None:
        raise ValueError(f"{context} missing required field {key!r}")
    return value


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _required_int(data: dict[str, Any], key: str, *, context: str) -> int:
    try:
        return int(data[key])
    except KeyError as exc:
        raise ValueError(f"{context} missing required field {key!r}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}.{key} must be an integer") from exc


def _deep_merge_in_place(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if key == "name":
            target[key] = value
            continue
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _deep_merge_in_place(current, value)
        else:
            target[key] = value
