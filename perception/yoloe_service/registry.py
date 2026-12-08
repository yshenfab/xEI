from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RegisteredPromptObject:
    name: str
    mesh_path: Path
    mesh_transform_path: Path | None
    reference_manifest_path: Path | None


class PromptObjectRegistry:
    def __init__(self, config: dict[str, Any]):
        foundationpose = config.get("foundationpose", {})
        self.mesh_root = Path(
            foundationpose.get("object_mesh_root", "/data/models/foundationpose/object_meshes")
        )
        self.objects: dict[str, RegisteredPromptObject] = {}
        for item in config.get("objects", []):
            name = str(item["name"])
            mesh = self._resolve(str(item["mesh_path"]))
            transform = self._resolve_optional(item.get("mesh_transform_path"))
            manifest = self._resolve_optional(item.get("reference_manifest_path"))
            self.objects[name.lower()] = RegisteredPromptObject(
                name=name,
                mesh_path=mesh,
                mesh_transform_path=transform,
                reference_manifest_path=manifest,
            )

    @classmethod
    def from_file(cls, path: Path) -> "PromptObjectRegistry":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def select(self, queries: list[str]) -> list[tuple[str, RegisteredPromptObject]]:
        if not queries:
            return [(item.name, item) for item in self.objects.values()]
        selected = []
        for query in queries:
            item = self.objects.get(query.strip().lower())
            if item is not None:
                selected.append((query, item))
        return selected

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.mesh_root / path

    def _resolve_optional(self, value: Any) -> Path | None:
        if not value:
            return None
        return self._resolve(str(value))
