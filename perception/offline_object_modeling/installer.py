"""Install a verified model produced by either supported modeling pipeline."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .reference_frames import (
    REFERENCE_MANIFEST,
    build_reference_frames,
    copy_reference_frames,
    infer_assisted_session,
)


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_mapping(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                f"{path} is not JSON-compatible YAML and PyYAML is not installed"
            ) from exc
        data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping document: {path}")
    return data


def _copy_asset(src: Path, dst: Path, overwrite: bool) -> str:
    if not src.exists():
        raise FileNotFoundError(f"Expected asset does not exist: {src}")
    if dst.exists() and not overwrite:
        raise RuntimeError(f"Asset already exists. Use --overwrite to replace it: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst)


def _dedupe(items: Sequence[str]) -> list[str]:
    values: list[str] = []
    seen = set()
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            values.append(text)
            seen.add(text)
    return values


def _parse_metadata_items(items: Sequence[str]) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"metadata must use KEY=VALUE syntax: {item}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"metadata key is empty: {item}")
        raw_value = raw_value.strip()
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        metadata[key] = value
    _reject_removed_metadata(metadata)
    return metadata


def _reject_removed_metadata(metadata: Dict[str, Any]) -> None:
    removed = sorted({"aliases", "label"} & set(metadata))
    if removed:
        raise ValueError("metadata field(s) no longer supported: %s" % ", ".join(removed))


def _object_items(profile: Dict[str, Any]) -> list[Dict[str, Any]]:
    profile.setdefault("enabled", True)
    profile.setdefault("profile_type", "scene_usage")
    object_registry = profile.setdefault("object_registry", {})
    if not isinstance(object_registry, dict):
        raise ValueError("usage profile object_registry must be an object")
    objects = object_registry.setdefault("objects", [])
    if not isinstance(objects, list):
        raise ValueError("usage profile object_registry.objects must be a list")
    return objects


def _find_object(objects: list[Dict[str, Any]], name: str) -> Dict[str, Any] | None:
    for item in objects:
        if isinstance(item, dict) and str(item.get("name", "")).strip() == name:
            return item
    return None


def _update_usage_profile(
    *,
    path: Path,
    object_name: str,
    mesh_path: str,
    point_cloud_path: str,
    roles: Sequence[str],
    skills: Sequence[str],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    profile = _read_mapping(path) if path.exists() else {}
    objects = _object_items(profile)
    item = _find_object(objects, object_name)
    created = item is None
    if item is None:
        item = {"name": object_name}
        objects.append(item)
    existing_roles = item.get("roles", [])
    existing_skills = item.get("skills", [])
    item["roles"] = _dedupe(
        roles or (existing_roles if isinstance(existing_roles, list) else []) or ["movable"]
    )
    item["skills"] = _dedupe(
        skills or (existing_skills if isinstance(existing_skills, list) else [])
    )
    item["mesh_path"] = mesh_path
    item["point_cloud_path"] = point_cloud_path

    object_metadata = item.setdefault("metadata", {})
    if not isinstance(object_metadata, dict):
        object_metadata = {}
        item["metadata"] = object_metadata
    _reject_removed_metadata(metadata)
    object_metadata.update(metadata)
    object_metadata["model_status"] = "installed"

    _write_json(path, profile)
    return {
        "path": str(path),
        "created": created,
        "mesh_path": mesh_path,
        "point_cloud_path": point_cloud_path,
    }


def _run_usage_profile_check(usage_profile: Path) -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parents[2]
    agent_path = project_root / "agent"
    if str(agent_path) not in sys.path:
        sys.path.insert(0, str(agent_path))
    try:
        from open.config import AgentConfig
        from open.profile_checks import UsageProfileChecker
    except Exception as exc:  # pragma: no cover - depends on deployment layout
        raise RuntimeError(f"Could not import Agent usage profile checker: {exc}") from exc

    previous_usage_profile = os.environ.get("ROBOT_AGENT_USAGE_PROFILE")
    os.environ["ROBOT_AGENT_USAGE_PROFILE"] = str(usage_profile)
    try:
        report = UsageProfileChecker(AgentConfig.from_env(dry_run=True)).run()
    finally:
        if previous_usage_profile is None:
            os.environ.pop("ROBOT_AGENT_USAGE_PROFILE", None)
        else:
            os.environ["ROBOT_AGENT_USAGE_PROFILE"] = previous_usage_profile
    return report.to_dict()


def _update_foundationpose_config(
    *,
    path: Path,
    object_name: str,
    mesh_path: str,
    mesh_transform_path: Optional[str],
    roles: Sequence[str],
    skills: Sequence[str],
    metadata: Dict[str, Any],
    reference_manifest_path: Optional[str] = None,
) -> Dict[str, Any]:
    config = _read_mapping(path) if path.exists() else {}
    objects = config.setdefault("objects", [])
    if not isinstance(objects, list):
        raise ValueError("FoundationPose config objects must be a list")
    item = _find_object(objects, object_name)
    created = item is None
    if item is None:
        item = {"name": object_name}
        objects.append(item)
    item["mesh_path"] = mesh_path
    if mesh_transform_path:
        item["mesh_transform_path"] = mesh_transform_path
    else:
        item.pop("mesh_transform_path", None)
    item["roles"] = _dedupe(roles) if roles else item.setdefault("roles", [])
    item["skills"] = _dedupe(skills) if skills else item.setdefault("skills", [])
    if metadata:
        item_metadata = item.setdefault("metadata", {})
        if not isinstance(item_metadata, dict):
            item_metadata = {}
            item["metadata"] = item_metadata
        item_metadata.update(metadata)
    if reference_manifest_path:
        item["reference_manifest_path"] = reference_manifest_path
    _write_json(path, config)
    return {
        "path": str(path),
        "created": created,
        "mesh_path": mesh_path,
        "mesh_transform_path": mesh_transform_path,
        "reference_manifest_path": reference_manifest_path,
    }


def _quality_gate(report: Dict[str, Any]) -> Dict[str, Any]:
    if report.get("backend") == "parametric":
        reconstruction = report
    else:
        reconstruction = report.get("object_capture", {})
    if not isinstance(reconstruction, dict):
        return {}
    gate = reconstruction.get("quality_gate") or reconstruction.get("quality", {})
    return gate if isinstance(gate, dict) else {}


def run_install(args) -> int:
    model_dir = Path(args.model_dir).expanduser().resolve()
    report_path = model_dir / "report.json"
    report = _read_mapping(report_path) if report_path.exists() else {}
    if (
        _quality_gate(report).get("automatic_install_allowed") is False
        and not getattr(args, "allow_quality_warning", False)
    ):
        raise RuntimeError(
            "Model quality gate has warnings; inspect report.json and generated assets. "
            "After manual approval, rerun install with --allow-quality-warning."
        )
    object_name = str(args.object_name or report.get("object_name") or model_dir.name).strip()
    if not object_name:
        raise ValueError("object name is required; pass --object-name or set report.json")

    mesh_src = model_dir / args.mesh_file
    cloud_src = model_dir / args.point_cloud_file
    object_frame_src = model_dir / "object_frame.json"
    asset_dir = Path(args.asset_root).expanduser().resolve() / object_name
    installed: Dict[str, Any] = {
        "tool": "offline_object_modeling",
        "action": "install",
        "object_name": object_name,
        "source_model_dir": str(model_dir),
        "asset_dir": str(asset_dir),
        "assets": {},
    }
    installed["assets"]["mesh"] = _copy_asset(
        mesh_src, asset_dir / "object_mesh.ply", args.overwrite
    )
    installed["assets"]["point_cloud"] = _copy_asset(
        cloud_src, asset_dir / "object_clean.ply", args.overwrite
    )
    optional_assets = (
        ("object_frame", "object_frame.json"),
        ("report", "report.json"),
        ("object_metadata", "object.json"),
        ("collision_mesh", "object_collision.ply"),
        ("registration_point_cloud", "object_registration.ply"),
    )
    for asset_key, filename in optional_assets:
        source = model_dir / filename
        if source.is_file():
            installed["assets"][asset_key] = _copy_asset(
                source, asset_dir / filename, args.overwrite
            )

    session_value = getattr(args, "reference_session", None)
    reference_session = (
        Path(session_value).expanduser().resolve()
        if session_value
        else infer_assisted_session(model_dir, report)
    )
    reference_manifest_path = None
    if reference_session is not None:
        reference_dir = asset_dir / "reference_frames"
        installed["assets"]["reference_frames"] = build_reference_frames(
            session_path=reference_session,
            output_dir=reference_dir,
            object_name=object_name,
            overwrite=args.overwrite,
        )
        reference_manifest_path = f"{object_name}/{REFERENCE_MANIFEST}"

    roles = _dedupe(args.role or [])
    skills = _dedupe(args.skill or [])
    metadata = _parse_metadata_items(args.metadata or [])
    metadata.setdefault("model_source", str(model_dir))
    usage_asset_prefix = str(args.usage_asset_prefix).strip().strip("/")
    if reference_manifest_path:
        metadata["reference_manifest_path"] = (
            f"{usage_asset_prefix}/{object_name}/{REFERENCE_MANIFEST}"
        )
    usage_mesh_path = f"{usage_asset_prefix}/{object_name}/object_mesh.ply"
    usage_cloud_path = f"{usage_asset_prefix}/{object_name}/object_clean.ply"
    if args.update_usage_profile:
        usage_profile = Path(args.update_usage_profile).expanduser().resolve()
        installed["usage_profile"] = _update_usage_profile(
            path=usage_profile,
            object_name=object_name,
            mesh_path=usage_mesh_path,
            point_cloud_path=usage_cloud_path,
            roles=roles,
            skills=skills,
            metadata=metadata,
        )
        if not args.skip_usage_check:
            usage_check = _run_usage_profile_check(usage_profile)
            installed["usage_check"] = usage_check
            if not usage_check.get("ok", False):
                _write_json(asset_dir / "install_report.json", installed)
                raise RuntimeError(
                    "usage profile check failed; see %s"
                    % (asset_dir / "install_report.json")
                )

    foundationpose_mesh_path = f"{object_name}/object_mesh.ply"
    foundationpose_transform_path = (
        f"{object_name}/object_frame.json" if object_frame_src.is_file() else None
    )
    if args.foundationpose_root:
        foundationpose_root = Path(args.foundationpose_root).expanduser().resolve()
        foundationpose_dst = foundationpose_root / object_name / "object_mesh.ply"
        installed["foundationpose_root"] = {
            "root": str(foundationpose_root),
            "mesh": _copy_asset(mesh_src, foundationpose_dst, args.overwrite),
            "mesh_path": foundationpose_mesh_path,
        }
        if object_frame_src.is_file():
            installed["foundationpose_root"]["mesh_transform"] = _copy_asset(
                object_frame_src,
                foundationpose_dst.with_name("object_frame.json"),
                args.overwrite,
            )
            installed["foundationpose_root"]["mesh_transform_path"] = (
                foundationpose_transform_path
            )
        if reference_manifest_path:
            copy_reference_frames(
                asset_dir / "reference_frames",
                foundationpose_dst.parent / "reference_frames",
                args.overwrite,
            )
            installed["foundationpose_root"]["reference_manifest_path"] = (
                reference_manifest_path
            )
    if args.foundationpose_config:
        installed["foundationpose_config"] = _update_foundationpose_config(
            path=Path(args.foundationpose_config).expanduser().resolve(),
            object_name=object_name,
            mesh_path=foundationpose_mesh_path,
            mesh_transform_path=foundationpose_transform_path,
            roles=roles,
            skills=skills,
            metadata={"asset_mesh_path": usage_mesh_path},
            reference_manifest_path=reference_manifest_path,
        )

    _write_json(asset_dir / "install_report.json", installed)
    if args.json:
        print(json.dumps(installed, ensure_ascii=False, indent=2))
    else:
        print("Installed object assets: %s" % asset_dir)
        print("Mesh path for usage profile: %s" % usage_mesh_path)
        print("Point cloud path for usage profile: %s" % usage_cloud_path)
        if installed.get("usage_check"):
            print("Usage profile check: ok")
        if args.foundationpose_root or args.foundationpose_config:
            print("FoundationPose mesh path: %s" % foundationpose_mesh_path)
        print("Install report: %s" % (asset_dir / "install_report.json"))
    return 0
