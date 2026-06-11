from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_CONFIG_DIR = "configs"
DEFAULT_USAGE_PROFILE = "usage_profile.yaml"
DEFAULT_DEVELOPMENT_PROFILE = "development_profile.yaml"
DEFAULT_CALIBRATION_PROFILE = "calibration_profile.yaml"


@dataclass(frozen=True)
class AgentConfig:
    deepseek_api_key: str | None = None
    deepseek_base_url: str = DEFAULT_BASE_URL
    deepseek_model: str = DEFAULT_MODEL
    request_timeout_s: int = 60
    dry_run: bool = True
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    ros2_config: dict[str, Any] = field(default_factory=dict)
    hardware_io: dict[str, Any] = field(default_factory=dict)
    safety_limits: dict[str, Any] = field(default_factory=dict)
    foundationpose: dict[str, Any] = field(default_factory=dict)
    data_logging: dict[str, Any] = field(default_factory=dict)
    object_registry: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, Any] = field(default_factory=dict)
    skill_bank: dict[str, Any] = field(default_factory=dict)
    skill_runtime_bindings: dict[str, Any] = field(default_factory=dict)
    skill_preview_templates: dict[str, Any] = field(default_factory=dict)
    external_capabilities: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, *, dry_run: bool | None = None) -> "AgentConfig":
        project_root = Path(__file__).resolve().parent.parent
        local_env = _load_dotenv(project_root / ".env")
        local_env.update(_load_dotenv(project_root / "deepseek.env"))
        configs = {
            "ros2_config": load_config_file(project_root / "robot_agent" / DEFAULT_CONFIG_DIR / "ros2_config.yaml"),
            "hardware_io": load_config_file(project_root / "robot_agent" / DEFAULT_CONFIG_DIR / "hardware_io.yaml"),
            "safety_limits": load_config_file(project_root / "robot_agent" / DEFAULT_CONFIG_DIR / "safety_limits.yaml"),
            "foundationpose": load_config_file(project_root / "robot_agent" / DEFAULT_CONFIG_DIR / "foundationpose.yaml"),
            "data_logging": load_config_file(project_root / "robot_agent" / DEFAULT_CONFIG_DIR / "data_logging.yaml"),
            "object_registry": {},
            "capabilities": {},
            "skill_bank": {},
            "skill_runtime_bindings": {},
            "skill_preview_templates": {},
            "external_capabilities": {},
            "calibration": load_config_file(_config_file_from_env(
                "ROBOT_AGENT_CALIBRATION_PROFILE",
                local_env,
                project_root,
                DEFAULT_CALIBRATION_PROFILE,
            )),
        }
        for profile, profile_path in _load_profile_configs(project_root, local_env):
            _apply_profile_overlay(configs, profile, profile_path.parent)
        _apply_calibration_runtime_config(configs)
        foundationpose = configs["foundationpose"]
        _apply_foundationpose_env_overrides(foundationpose, local_env)
        return cls(
            deepseek_api_key=_env("DEEPSEEK_API_KEY", local_env),
            deepseek_base_url=_env("DEEPSEEK_BASE_URL", local_env, DEFAULT_BASE_URL).rstrip("/"),
            deepseek_model=_env("DEEPSEEK_MODEL", local_env, DEFAULT_MODEL),
            request_timeout_s=int(_env("DEEPSEEK_TIMEOUT_S", local_env, "60")),
            dry_run=_env_bool("ROBOT_AGENT_DRY_RUN", default=True) if dry_run is None else dry_run,
            project_root=project_root,
            ros2_config=configs["ros2_config"],
            hardware_io=configs["hardware_io"],
            safety_limits=configs["safety_limits"],
            foundationpose=foundationpose,
            data_logging=configs["data_logging"],
            object_registry=configs["object_registry"],
            capabilities=configs["capabilities"],
            skill_bank=configs["skill_bank"],
            skill_runtime_bindings=configs["skill_runtime_bindings"],
            skill_preview_templates=configs["skill_preview_templates"],
            external_capabilities=configs["external_capabilities"],
            calibration=configs["calibration"],
        )


def _env(name: str, local_env: dict[str, str], default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is not None:
        return value
    return local_env.get(name, default)


def _env_bool(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def load_config_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(f"{path} is not JSON-compatible YAML and PyYAML is not installed") from exc
        data = yaml.safe_load(text)
        return data or {}


def config_path(project_root: Path, name: str) -> Path:
    return project_root / "robot_agent" / DEFAULT_CONFIG_DIR / name


def _config_file_from_env(
    env_name: str,
    local_env: dict[str, str],
    project_root: Path,
    default_name: str,
) -> Path:
    raw_path = _env(env_name, local_env, default_name)
    path = Path(str(raw_path)).expanduser()
    if not path.is_absolute():
        path = project_root / "robot_agent" / DEFAULT_CONFIG_DIR / path
    return path


def _load_profile_configs(project_root: Path, local_env: dict[str, str]) -> list[tuple[dict[str, Any], Path]]:
    config_dir = project_root / "robot_agent" / DEFAULT_CONFIG_DIR
    usage_path = _profile_path(
        _env("ROBOT_AGENT_USAGE_PROFILE", local_env, str(config_dir / DEFAULT_USAGE_PROFILE)),
        project_root,
    )
    development_path = _profile_path(
        _env("ROBOT_AGENT_DEVELOPMENT_PROFILE", local_env, str(config_dir / DEFAULT_DEVELOPMENT_PROFILE)),
        project_root,
    )
    profiles: list[tuple[dict[str, Any], Path]] = []
    for path in [usage_path, development_path]:
        if path is None:
            continue
        profile = load_config_file(path)
        if profile.get("enabled", True):
            profiles.append((profile, path))
    return profiles


def _profile_path(raw_path: str | None, project_root: Path) -> Path | None:
    if raw_path is None:
        return None
    text = raw_path.strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = project_root / "robot_agent" / DEFAULT_CONFIG_DIR / path
    return path


def _apply_profile_overlay(configs: dict[str, dict[str, Any]], profile: dict[str, Any], profile_dir: Path) -> None:
    for key in [
        "ros2_config",
        "hardware_io",
        "safety_limits",
        "foundationpose",
        "data_logging",
        "capabilities",
        "skill_bank",
        "skill_runtime_bindings",
        "skill_preview_templates",
        "external_capabilities",
        "calibration",
    ]:
        value = _resolve_profile_section(profile.get(key), profile_dir)
        if isinstance(value, dict):
            configs[key] = _deep_merge(configs.get(key, {}), value)
    object_registry = _resolve_profile_section(profile.get("object_registry"), profile_dir)
    if isinstance(object_registry, dict):
        configs["object_registry"] = _merge_object_registry_overlay(
            configs.get("object_registry", {}),
            object_registry,
        )


def _apply_calibration_runtime_config(configs: dict[str, dict[str, Any]]) -> None:
    calibration = configs.get("calibration", {})
    if not isinstance(calibration, dict):
        return
    scene_origin = calibration.get("scene_origin")
    if isinstance(scene_origin, dict):
        configs.setdefault("ros2_config", {})["scene_origin"] = dict(scene_origin)


def _resolve_profile_section(value: Any, profile_dir: Path) -> Any:
    if isinstance(value, str):
        return _load_config_ref(value, profile_dir)
    if isinstance(value, dict) and isinstance(value.get("file") or value.get("path"), str):
        loaded = _load_config_ref(str(value.get("file") or value.get("path")), profile_dir)
        override = value.get("overrides", {})
        inline_override = {
            key: item
            for key, item in value.items()
            if key not in {"file", "path", "overrides", "description"}
        }
        if isinstance(inline_override, dict) and inline_override:
            loaded = _deep_merge(loaded, inline_override)
        if isinstance(override, dict):
            loaded = _deep_merge(loaded, override)
        return loaded
    return value


def _load_config_ref(raw_path: str, profile_dir: Path) -> dict[str, Any]:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = profile_dir / path
    if not path.exists():
        raise FileNotFoundError(f"Referenced config file not found: {path}")
    return load_config_file(path)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _merge_object_registry_overlay(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = _deep_merge({key: value for key, value in base.items() if key != "objects"}, {key: value for key, value in override.items() if key != "objects"})
    objects_by_name: dict[str, dict[str, Any]] = {}
    for item in _object_overlay_items(base.get("objects")):
        objects_by_name[str(item["name"])] = dict(item)
    for item in _object_overlay_items(override.get("objects")):
        name = str(item["name"])
        existing = objects_by_name.get(name, {})
        objects_by_name[name] = _deep_merge(existing, dict(item))
    result["objects"] = list(objects_by_name.values())
    return result


def _object_overlay_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict) and item.get("name")]
    if isinstance(value, dict):
        items = []
        for name, item in value.items():
            if isinstance(item, dict):
                merged = dict(item)
                merged.setdefault("name", name)
                items.append(merged)
        return items
    return []


def _apply_foundationpose_env_overrides(config: dict[str, Any], local_env: dict[str, str]) -> None:
    foundationpose = config.setdefault("foundationpose", {})
    service = foundationpose.setdefault("service", {})
    enabled = _env("FOUNDATIONPOSE_ENABLED", local_env)
    if enabled is not None:
        foundationpose["enabled"] = enabled.strip().lower() in {"1", "true", "yes", "on"}
    strict = _env("FOUNDATIONPOSE_STRICT_PERCEPTION", local_env)
    if strict is not None:
        foundationpose["strict_perception"] = strict.strip().lower() in {"1", "true", "yes", "on"}
    base_url = _env("FOUNDATIONPOSE_BASE_URL", local_env)
    if base_url:
        service["base_url"] = base_url.rstrip("/")
    timeout_s = _env("FOUNDATIONPOSE_TIMEOUT_S", local_env)
    if timeout_s:
        service["timeout_s"] = float(timeout_s)
    targets = _env("FOUNDATIONPOSE_TARGET_QUERIES", local_env)
    if targets:
        service["target_queries"] = [item.strip() for item in targets.split(",") if item.strip()]
