from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ServiceObjectTemplate:
    name: str
    mesh_path: str | None = None
    mesh_transform_path: str | None = None
    reference_manifest_path: str | None = None
    skills: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ServiceObjectTemplate":
        return cls(
            name=str(data["name"]),
            mesh_path=_optional_str(data.get("mesh_path")),
            mesh_transform_path=_optional_str(data.get("mesh_transform_path")),
            reference_manifest_path=_optional_str(data.get("reference_manifest_path")),
            skills=[str(item) for item in data.get("skills", [])],
            roles=[str(item) for item in data.get("roles", [])],
            metadata=dict(data.get("metadata", {})),
        )

    def matches(self, query: str) -> bool:
        needle = query.strip().lower()
        return needle == self.name.lower()

    def resolved_mesh_path(self, mesh_root: Path) -> Path | None:
        if not self.mesh_path:
            return None
        path = Path(self.mesh_path)
        return path if path.is_absolute() else mesh_root / path

    def resolved_mesh_transform_path(self, mesh_root: Path) -> Path | None:
        if self.mesh_transform_path:
            path = Path(self.mesh_transform_path)
            return path if path.is_absolute() else mesh_root / path
        mesh_path = self.resolved_mesh_path(mesh_root)
        if mesh_path is None:
            return None
        adjacent = mesh_path.with_name("object_frame.json")
        return adjacent if adjacent.exists() else None

    def resolved_reference_manifest_path(self, mesh_root: Path) -> Path | None:
        if not self.reference_manifest_path:
            return None
        path = Path(self.reference_manifest_path)
        return path if path.is_absolute() else mesh_root / path

    def to_dict(self, mesh_root: Path | None = None) -> dict[str, Any]:
        data = {
            "name": self.name,
            "mesh_path": self.mesh_path,
            "mesh_transform_path": self.mesh_transform_path,
            "reference_manifest_path": self.reference_manifest_path,
            "skills": self.skills,
            "roles": self.roles,
            "metadata": self.metadata,
        }
        if mesh_root is not None:
            resolved = self.resolved_mesh_path(mesh_root)
            data["mesh_ready"] = bool(resolved and resolved.exists())
            data["resolved_mesh_path"] = str(resolved) if resolved else None
            transform = self.resolved_mesh_transform_path(mesh_root)
            data["mesh_transform_ready"] = bool(transform and transform.exists())
            data["resolved_mesh_transform_path"] = str(transform) if transform else None
            references = self.resolved_reference_manifest_path(mesh_root)
            data["reference_manifest_ready"] = bool(references and references.exists())
            data["resolved_reference_manifest_path"] = str(references) if references else None
        return data


class ServiceObjectRegistry:
    def __init__(self, templates: list[ServiceObjectTemplate], *, mesh_root: Path):
        self.templates = templates
        self.mesh_root = mesh_root

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ServiceObjectRegistry":
        foundationpose = config.get("foundationpose", {})
        mesh_root = Path(foundationpose.get("object_mesh_root", "/data/models/foundationpose/object_meshes"))
        raw_objects = config.get("objects", [])
        return cls([ServiceObjectTemplate.from_dict(item) for item in raw_objects], mesh_root=mesh_root)

    def select(self, queries: list[str]) -> list[ServiceObjectTemplate]:
        if not queries:
            return list(self.templates)
        selected: list[ServiceObjectTemplate] = []
        for query in queries:
            for template in self.templates:
                if template.matches(query) and template not in selected:
                    selected.append(template)
        return selected

    def to_dicts(self) -> list[dict[str, Any]]:
        return [template.to_dict(self.mesh_root) for template in self.templates]


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
