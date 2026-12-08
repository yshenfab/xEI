from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_OPEN_DIR = "open"
DEFAULT_PROFILE_DIR = "profiles"
DEFAULT_USAGE_PROFILE = "usage_profile.yaml"
DEFAULT_DEVELOPMENT_PROFILE = "development_profile.yaml"
DEFAULT_CALIBRATION_PROFILE = "calibration_profile.yaml"
OPERATION_PARAMETER_ACTION_TEMPLATES = {
    "insert_object",
    "move_object",
    "pick_up_object",
    "place_held_object",
    "press",
    "push_pull_control",
    "slide_control",
    "swipe",
    "toggle_control",
    "transfer_liquid",
    "twist_control",
}
CORE_ACTION_TEMPLATE_BY_SKILL = {
    "axis_home": "axis_home",
    "axis_move_abs": "axis_move_abs",
    "axis_move_rel": "axis_move_rel",
    "axis_stop": "axis_stop",
    "base_move_relative": "base_move_relative",
    "base_stop": "base_stop",
    "insert_object": "insert_object",
    "move_object": "move_object",
    "navigate_to": "navigate_to",
    "observe": "observe",
    "pick_up_object": "pick_up_object",
    "place_held_object": "place_held_object",
    "press": "press",
    "push_pull_control": "push_pull_control",
    "slide_control": "slide_control",
    "stop_navigation": "stop_navigation",
    "swipe": "swipe",
    "toggle_control": "toggle_control",
    "transfer_liquid": "transfer_liquid",
    "twist_control": "twist_control",
}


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
    skills: dict[str, Any] = field(default_factory=dict)
    skill_bank: dict[str, Any] = field(default_factory=dict)
    recipe_bank: dict[str, Any] = field(default_factory=dict)
    skill_action_bindings: dict[str, Any] = field(default_factory=dict)
    skill_preview_templates: dict[str, Any] = field(default_factory=dict)
    external_capabilities: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, *, dry_run: bool | None = None) -> "AgentConfig":
        project_root = Path(__file__).resolve().parent.parent
        local_env = _load_dotenv(project_root / ".env")
        local_env.update(_load_dotenv(project_root / "deepseek.env"))
        profile_dir = profile_root(project_root)
        configs = {
            "ros2_config": load_config_file(profile_dir / "ros2_config.yaml"),
            "hardware_io": load_config_file(profile_dir / "hardware_io.yaml"),
            "safety_limits": load_config_file(profile_dir / "safety_limits.yaml"),
            "foundationpose": load_config_file(profile_dir / "foundationpose.yaml"),
            "data_logging": load_config_file(profile_dir / "data_logging.yaml"),
            "object_registry": {},
            "capabilities": {},
            "skills": {},
            "skill_bank": {},
            "recipe_bank": {},
            "skill_action_bindings": {},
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
            dry_run=(
                _env_bool("ROBOT_AGENT_DRY_RUN", local_env, default=True)
                if dry_run is None
                else dry_run
            ),
            project_root=project_root,
            ros2_config=configs["ros2_config"],
            hardware_io=configs["hardware_io"],
            safety_limits=configs["safety_limits"],
            foundationpose=foundationpose,
            data_logging=configs["data_logging"],
            object_registry=configs["object_registry"],
            capabilities=configs["capabilities"],
            skills=configs["skills"],
            skill_bank=configs["skill_bank"],
            recipe_bank=configs["recipe_bank"],
            skill_action_bindings=configs["skill_action_bindings"],
            skill_preview_templates=configs["skill_preview_templates"],
            external_capabilities=configs["external_capabilities"],
            calibration=configs["calibration"],
        )

    @property
    def skill_runtime_bindings(self) -> dict[str, Any]:
        """Backward-compatible alias for older callers."""

        return self.skill_action_bindings


def _env(name: str, local_env: dict[str, str], default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is not None:
        return value
    return local_env.get(name, default)


def _env_bool(name: str, local_env: dict[str, str], *, default: bool) -> bool:
    raw = _env(name, local_env)
    if raw is None:
        return default
    return _config_bool(raw, name)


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
    return profile_root(project_root) / name


def profile_root(project_root: Path) -> Path:
    return project_root / DEFAULT_OPEN_DIR / DEFAULT_PROFILE_DIR


def _config_file_from_env(
    env_name: str,
    local_env: dict[str, str],
    project_root: Path,
    default_name: str,
) -> Path:
    raw_path = _env(env_name, local_env, default_name)
    path = Path(str(raw_path)).expanduser()
    if not path.is_absolute():
        path = profile_root(project_root) / path
    return path


def _load_profile_configs(project_root: Path, local_env: dict[str, str]) -> list[tuple[dict[str, Any], Path]]:
    config_dir = profile_root(project_root)
    usage_path = _profile_path(
        _env("ROBOT_AGENT_USAGE_PROFILE", local_env, str(config_dir / DEFAULT_USAGE_PROFILE)),
        project_root,
    )
    development_path = _profile_path(
        _env("ROBOT_AGENT_DEVELOPMENT_PROFILE", local_env, str(config_dir / DEFAULT_DEVELOPMENT_PROFILE)),
        project_root,
    )
    runtime_path = _profile_path(
        _env("ROBOT_AGENT_RUNTIME_PROFILE", local_env),
        project_root,
    )
    profiles: list[tuple[dict[str, Any], Path]] = []
    for path in [usage_path, development_path, runtime_path]:
        if path is None:
            continue
        profile = load_config_file(path)
        if _config_bool(profile.get("enabled", True), f"{path}.enabled"):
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
        path = profile_root(project_root) / path
    return path


def _apply_profile_overlay(configs: dict[str, dict[str, Any]], profile: dict[str, Any], profile_dir: Path) -> None:
    for key in [
        "ros2_config",
        "hardware_io",
        "safety_limits",
        "foundationpose",
        "data_logging",
        "capabilities",
        "recipe_bank",
        "external_capabilities",
        "calibration",
    ]:
        value = _resolve_profile_section(profile.get(key), profile_dir)
        if isinstance(value, dict):
            configs[key] = _deep_merge(configs.get(key, {}), value)
    for key in ["skill_bank", "skill_action_bindings", "skill_preview_templates"]:
        value = _resolve_profile_section(profile.get(key), profile_dir)
        if isinstance(value, dict):
            configs[key] = _deep_merge(configs.get(key, {}), value)
    unified_skills = _resolve_profile_section(profile.get("skills"), profile_dir)
    if isinstance(unified_skills, dict):
        configs["skills"] = _deep_merge(configs.get("skills", {}), unified_skills)
        derived = derive_skill_sections_from_unified_skills(unified_skills)
        for key in ["skill_bank", "skill_action_bindings", "skill_preview_templates"]:
            configs[key] = _deep_merge(configs.get(key, {}), derived[key])
    legacy_bindings = _resolve_profile_section(profile.get("skill_runtime_bindings"), profile_dir)
    if isinstance(legacy_bindings, dict):
        configs["skill_action_bindings"] = _deep_merge(
            configs.get("skill_action_bindings", {}),
            _normalize_legacy_action_bindings(legacy_bindings),
        )
    object_registry = _resolve_profile_section(profile.get("object_registry"), profile_dir)
    if isinstance(object_registry, dict):
        configs["object_registry"] = _merge_object_registry_overlay(
            configs.get("object_registry", {}),
            object_registry,
        )


def normalize_development_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Return a profile with legacy skill sections derived from unified skills."""

    if not isinstance(profile, dict):
        return {}
    normalized = dict(profile)
    skills = profile.get("skills")
    if isinstance(skills, dict):
        derived = derive_skill_sections_from_unified_skills(skills)
        for key in ["skill_bank", "skill_action_bindings", "skill_preview_templates"]:
            existing = normalized.get(key)
            normalized[key] = _deep_merge(existing if isinstance(existing, dict) else {}, derived[key])
    return normalized


def derive_skill_sections_from_unified_skills(skills: dict[str, Any]) -> dict[str, dict[str, Any]]:
    skill_bank: dict[str, Any] = {
        "bank_schema_version": "0.5",
        "description": "Planner-facing skill bank derived from development_profile.skills.",
        "cross_scene_skills": {},
        "domain_skill_banks": {},
    }
    bindings: dict[str, Any] = {}
    previews: dict[str, Any] = {}

    for raw_name, raw_skill in skills.items():
        name = str(raw_name).strip()
        if not name or not isinstance(raw_skill, dict):
            continue
        contract = _skill_contract_from_unified(raw_skill)
        domain = str(raw_skill.get("domain") or raw_skill.get("bank") or "cross_scene").strip()
        if domain and domain not in {"cross_scene", "cross_scene_skills"}:
            domain_bank = skill_bank["domain_skill_banks"].setdefault(domain, {"skills": {}})
            if isinstance(raw_skill.get("domain_description"), str):
                domain_bank["description"] = raw_skill["domain_description"]
            domain_bank["skills"][name] = contract
        else:
            skill_bank["cross_scene_skills"][name] = contract

        binding = _skill_binding_from_unified(name, raw_skill)
        if binding:
            bindings[name] = binding
        preview = _skill_preview_from_unified(raw_skill)
        if preview:
            previews[name] = preview

    return {
        "skill_bank": skill_bank,
        "skill_action_bindings": bindings,
        "skill_preview_templates": previews,
    }


def _skill_contract_from_unified(skill: dict[str, Any]) -> dict[str, Any]:
    contract: dict[str, Any] = {}
    for key in [
        "description",
        "owner",
        "target",
        "args",
        "preconditions",
        "unsupported_requests",
        "internal_process",
    ]:
        if key in skill:
            contract[key] = skill[key]
    contract.setdefault("args", {})
    return contract


def _skill_binding_from_unified(name: str, skill: dict[str, Any]) -> dict[str, Any]:
    execution = skill.get("execution")
    if not isinstance(execution, dict):
        execution = {}
    binding: dict[str, Any] = {}
    raw_template = execution.get("action_template", skill.get("action_template"))
    action_template = raw_template.strip() if isinstance(raw_template, str) and raw_template.strip() else None
    if not action_template:
        action_template = CORE_ACTION_TEMPLATE_BY_SKILL.get(name)
    if action_template:
        binding["action_template"] = action_template
        binding["implemented"] = bool(execution.get("implemented", skill.get("implemented", True)))
    elif "implemented" in execution or "implemented" in skill:
        binding["implemented"] = bool(execution.get("implemented", skill.get("implemented")))

    if "default_args" in skill:
        binding["default_args"] = skill["default_args"]
    elif "default_args" in execution:
        binding["default_args"] = execution["default_args"]

    action_template = binding.get("action_template")
    if isinstance(action_template, str) and action_template in OPERATION_PARAMETER_ACTION_TEMPLATES:
        binding["operation_parameters"] = {"enabled": True, "kind": action_template}
    teaching = _skill_teaching_from_unified(skill.get("teaching"))
    if teaching:
        binding["teaching"] = teaching
    return binding


def _skill_teaching_from_unified(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    teaching: dict[str, Any] = {}
    if "required" in value:
        teaching["required"] = bool(value["required"])
    phases = value.get("phases", value.get("default_phases"))
    if isinstance(phases, list):
        teaching["default_phases"] = phases
    return teaching


def _skill_preview_from_unified(skill: dict[str, Any]) -> dict[str, Any]:
    preview = skill.get("preview")
    if isinstance(preview, dict):
        return dict(preview)
    if isinstance(preview, str) and preview.strip():
        return {"zh": preview.strip()}
    return {}


def _normalize_legacy_action_bindings(bindings: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for name, raw in bindings.items():
        if not isinstance(raw, dict):
            normalized[name] = raw
            continue
        item = dict(raw)
        if "action_template" not in item and "skill" in item:
            item["action_template"] = item.pop("skill")
        item.pop("mode", None)
        normalized[name] = item
    return normalized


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
        foundationpose["enabled"] = _config_bool(enabled, "FOUNDATIONPOSE_ENABLED")
    strict = _env("FOUNDATIONPOSE_STRICT_PERCEPTION", local_env)
    if strict is not None:
        foundationpose["strict_perception"] = _config_bool(
            strict, "FOUNDATIONPOSE_STRICT_PERCEPTION"
        )
    base_url = _env("FOUNDATIONPOSE_BASE_URL", local_env)
    if base_url:
        service["base_url"] = base_url.rstrip("/")
    timeout_s = _env("FOUNDATIONPOSE_TIMEOUT_S", local_env)
    if timeout_s:
        service["timeout_s"] = float(timeout_s)
    targets = _env("FOUNDATIONPOSE_TARGET_QUERIES", local_env)
    if targets:
        service["target_queries"] = [item.strip() for item in targets.split(",") if item.strip()]


def _config_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")
