from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robot_agent.perception.world_grounding.schemas import ObjectTemplate, Vector3


DEFAULT_OBJECT_REGISTRY = "object_registry.json"


@dataclass(frozen=True)
class RegisteredObject:
    name: str
    skills: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    mesh_path: str | None = None
    point_cloud_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegisteredObject":
        return cls(
            name=str(data["name"]),
            skills=[str(item) for item in data.get("skills", [])],
            roles=[str(item) for item in data.get("roles", [])],
            mesh_path=_optional_str(data.get("mesh_path")),
            point_cloud_path=_optional_str(data.get("point_cloud_path")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_template(self) -> ObjectTemplate:
        return ObjectTemplate(
            label=self.name,
            point_cloud_path=self.point_cloud_path,
            mesh_path=self.mesh_path,
            default_size=_vector3_or_none(self.metadata.get("computed_size")),
            skills=self.skills,
            roles=self.roles,
            metadata=dict(self.metadata),
        )


class ObjectRegistry:
    def __init__(self, objects: list[RegisteredObject]):
        self.objects = objects

    @classmethod
    def from_file(cls, path: Path, *, include_usage_profile: bool = True) -> "ObjectRegistry":
        data = _load_mapping_file(path)
        raw_objects = data.get("system_objects", data.get("objects", data))
        if not isinstance(raw_objects, list):
            raise ValueError("object registry must be a list or contain an objects/system_objects list")
        registry = cls([RegisteredObject.from_dict(item) for item in raw_objects])
        if include_usage_profile:
            usage_registry = _load_usage_registry(data, path.parent)
            if usage_registry:
                registry = registry.with_overlay(usage_registry)
        return registry

    @classmethod
    def from_project_root(cls, project_root: Path, *, overlay: dict[str, Any] | None = None) -> "ObjectRegistry":
        registry = cls.from_file(
            project_root / "robot_agent" / "perception" / "world_grounding" / DEFAULT_OBJECT_REGISTRY,
            include_usage_profile=overlay is None,
        )
        return registry.with_overlay(overlay or {})

    def with_overlay(self, overlay: dict[str, Any]) -> "ObjectRegistry":
        objects_by_name = {item.name: item for item in self.objects}
        disabled = {str(name) for name in overlay.get("disabled_objects", []) if str(name)}
        for item in _overlay_objects(overlay.get("objects")):
            name = str(item["name"])
            base = objects_by_name.get(name)
            objects_by_name[name] = _merge_registered_object(base, item)
        return ObjectRegistry([item for name, item in objects_by_name.items() if name not in disabled])

    def as_templates(self) -> list[ObjectTemplate]:
        return [item.to_template() for item in self.objects]

    def find(self, name: str) -> RegisteredObject | None:
        needle = name.strip().lower()
        for item in self.objects:
            if needle == item.name.lower():
                return item
        return None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _load_mapping_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(f"{path} is not JSON-compatible YAML and PyYAML is not installed") from exc
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON/YAML object")
    return data


def _load_usage_registry(registry_data: dict[str, Any], registry_dir: Path) -> dict[str, Any]:
    raw_path = registry_data.get("usage_profile")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return {}
    usage_path = Path(raw_path).expanduser()
    if not usage_path.is_absolute():
        usage_path = registry_dir / usage_path
    usage_profile = _load_mapping_file(usage_path)
    object_registry = usage_profile.get("object_registry", {})
    return object_registry if isinstance(object_registry, dict) else {}


def _vector3_or_none(value: Any) -> Vector3 | None:
    if not isinstance(value, dict):
        return None
    return Vector3(float(value.get("x", 0.0)), float(value.get("y", 0.0)), float(value.get("z", 0.0)))


def _overlay_objects(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict) and item.get("name")]
    if isinstance(value, dict):
        objects = []
        for name, item in value.items():
            if not isinstance(item, dict):
                continue
            merged = dict(item)
            merged.setdefault("name", name)
            objects.append(merged)
        return objects
    return []


def _merge_registered_object(base: RegisteredObject | None, overlay: dict[str, Any]) -> RegisteredObject:
    if base is None:
        return RegisteredObject.from_dict(overlay)
    metadata = dict(base.metadata)
    metadata.update(dict(overlay.get("metadata", {})))
    return RegisteredObject(
        name=str(overlay.get("name", base.name)),
        skills=[str(item) for item in overlay.get("skills", base.skills)],
        roles=[str(item) for item in overlay.get("roles", base.roles)],
        mesh_path=_optional_str(overlay.get("mesh_path", base.mesh_path)),
        point_cloud_path=_optional_str(overlay.get("point_cloud_path", base.point_cloud_path)),
        metadata=metadata,
    )
