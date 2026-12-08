from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from open.config import AgentConfig, load_config_file
from open.profile_checks import UsageProfileChecker


@dataclass
class UsageEditResult:
    ok: bool
    action: str
    message: str
    path: str
    object_name: str | None = None
    object_count: int | None = None
    object: dict[str, Any] | None = None
    dry_run: bool = False
    validation: dict[str, Any] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "ok": self.ok,
            "action": self.action,
            "message": self.message,
            "path": self.path,
            "dry_run": self.dry_run,
            "details": self.details,
        }
        if self.object_name is not None:
            data["object_name"] = self.object_name
        if self.object_count is not None:
            data["object_count"] = self.object_count
        if self.object is not None:
            data["object"] = self.object
        if self.validation is not None:
            data["validation"] = self.validation
        return data


class UsageProfileEditor:
    """Edit scene objects in usage_profile.yaml only."""

    def __init__(self, config: AgentConfig):
        self.config = config
        checker = UsageProfileChecker(config)
        self.profile_path = checker.profile_path
        self.profile = load_config_file(self.profile_path)
        self.skill_names = checker.skill_names

    def list_objects(self) -> UsageEditResult:
        objects = [copy.deepcopy(item) for item in self._objects(self.profile) if isinstance(item, dict)]
        return UsageEditResult(
            ok=True,
            action="list",
            message="usage objects loaded",
            path=str(self.profile_path),
            object_count=len(objects),
            details={"objects": objects},
        )

    def show_object(self, name: str) -> UsageEditResult:
        item = self._find(self.profile, name)
        if item is None:
            return UsageEditResult(
                ok=False,
                action="show",
                message=f"usage object not found: {name}",
                path=str(self.profile_path),
                object_name=name,
            )
        return UsageEditResult(
            ok=True,
            action="show",
            message="usage object loaded",
            path=str(self.profile_path),
            object_name=name,
            object=copy.deepcopy(item),
            object_count=len(self._objects(self.profile)),
        )

    def upsert_object(
        self,
        *,
        name: str,
        roles: list[str] | None = None,
        skills: list[str] | None = None,
        mesh_path: str | None = None,
        point_cloud_path: str | None = None,
        metadata: dict[str, Any] | None = None,
        description: str | None = None,
        dry_run: bool = False,
    ) -> UsageEditResult:
        name = name.strip()
        if not name:
            raise ValueError("object name is required")
        if skills is not None:
            unknown = sorted(set(skills) - self.skill_names)
            if unknown:
                raise ValueError(f"unknown skill(s): {', '.join(unknown)}")

        profile = copy.deepcopy(self.profile)
        self._ensure_usage_profile(profile)
        objects = self._objects(profile)
        item = self._find(profile, name)
        created = item is None
        if item is None:
            if not roles:
                raise ValueError("new usage object requires at least one --role")
            item = {"name": name}
            objects.append(item)

        if roles is not None:
            item["roles"] = _dedupe(roles)
        if skills is not None:
            item["skills"] = _dedupe(skills)
        if mesh_path is not None:
            item["mesh_path"] = mesh_path
        if point_cloud_path is not None:
            item["point_cloud_path"] = point_cloud_path
        metadata_update: dict[str, Any] = {}
        if metadata:
            _reject_removed_metadata(metadata)
            metadata_update.update(metadata)
        if description is not None:
            metadata_update["description"] = description
        if metadata_update:
            object_metadata = item.setdefault("metadata", {})
            if not isinstance(object_metadata, dict):
                object_metadata = {}
                item["metadata"] = object_metadata
            object_metadata.update(metadata_update)

        if not dry_run:
            self._write(profile)
            self.profile = profile

        action = "add" if created else "update"
        return UsageEditResult(
            ok=True,
            action=action,
            message=("usage object would be saved" if dry_run else "usage object saved"),
            path=str(self.profile_path),
            object_name=name,
            object=copy.deepcopy(item),
            object_count=len(objects),
            dry_run=dry_run,
        )

    def delete_object(self, *, name: str, yes: bool = False, dry_run: bool = False) -> UsageEditResult:
        name = name.strip()
        if not name:
            raise ValueError("object name is required")
        if not yes and not dry_run:
            raise ValueError("delete requires --yes, or use --dry-run to preview")

        profile = copy.deepcopy(self.profile)
        objects = self._objects(profile)
        original_count = len(objects)
        kept = [
            item
            for item in objects
            if not isinstance(item, dict) or str(item.get("name", "")).strip() != name
        ]
        removed_count = original_count - len(kept)
        if removed_count == 0:
            return UsageEditResult(
                ok=False,
                action="delete",
                message=f"usage object not found: {name}",
                path=str(self.profile_path),
                object_name=name,
                object_count=original_count,
                dry_run=dry_run,
            )
        profile.setdefault("object_registry", {})["objects"] = kept
        if not dry_run:
            self._write(profile)
            self.profile = profile
        return UsageEditResult(
            ok=True,
            action="delete",
            message=("usage object would be deleted" if dry_run else "usage object deleted"),
            path=str(self.profile_path),
            object_name=name,
            object_count=len(kept),
            dry_run=dry_run,
            details={"removed_count": removed_count},
        )

    def _ensure_usage_profile(self, profile: dict[str, Any]) -> None:
        profile.setdefault("enabled", True)
        profile.setdefault("profile_type", "scene_usage")
        object_registry = profile.setdefault("object_registry", {})
        if not isinstance(object_registry, dict):
            raise ValueError("usage profile object_registry must be an object")
        objects = object_registry.setdefault("objects", [])
        if not isinstance(objects, list):
            raise ValueError("usage profile object_registry.objects must be a list")

    def _objects(self, profile: dict[str, Any]) -> list[Any]:
        self._ensure_usage_profile(profile)
        return profile["object_registry"]["objects"]

    def _find(self, profile: dict[str, Any], name: str) -> dict[str, Any] | None:
        for item in self._objects(profile):
            if not isinstance(item, dict):
                continue
            if str(item.get("name", "")).strip() == name:
                return item
        return None

    def _write(self, profile: dict[str, Any]) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(profile, ensure_ascii=False, indent=2) + "\n"
        tmp_path = _tmp_path(self.profile_path)
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(self.profile_path)


def parse_metadata_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_metadata_assignment(raw: str) -> tuple[str, Any]:
    if "=" not in raw:
        raise ValueError(f"metadata must be KEY=VALUE: {raw}")
    key, value = raw.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"metadata key is empty: {raw}")
    return key, parse_metadata_value(value.strip())


def _reject_removed_metadata(metadata: dict[str, Any]) -> None:
    removed = sorted({"aliases", "label"} & set(metadata))
    if removed:
        raise ValueError(f"metadata field(s) no longer supported: {', '.join(removed)}")


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp")


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)
    return output
