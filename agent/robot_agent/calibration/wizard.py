from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Callable

from robot_agent.config import AgentConfig, config_path, load_config_file
from robot_agent.calibration import CalibrationVerifier


InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


class CalibrationWizard:
    """Conservative command-line wizard for first-pass calibration entry."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        input_fn: InputFn = input,
        output_fn: OutputFn = print,
    ):
        self.config = config
        self.input = input_fn
        self.output = output_fn
        self.path = _calibration_profile_path(config)

    def run(self) -> dict:
        profile = load_config_file(self.path)
        if not profile:
            profile = dict(self.config.calibration)
        self.output("Calibration wizard")
        self.output("This wizard records first-pass calibration values. It does not move the robot.")
        self.output("Keep the emergency stop available and confirm the robot is powered safely.")
        if not _confirm(self.input, "Type yes after the robot is homed, clear, and safe to configure: "):
            return {"ok": False, "message": "wizard cancelled before editing calibration"}

        metadata = profile.setdefault("metadata", {})
        metadata["calibrated_at"] = _prompt_text(
            self.input,
            "Calibration timestamp",
            metadata.get("calibrated_at") or datetime.now().astimezone().isoformat(timespec="seconds"),
        )

        self._edit_static_transforms(profile)
        self._edit_table(profile)
        self._edit_scene_origin(profile)

        if not _confirm(self.input, f"Write calibration profile to {self.path}? Type yes to save: "):
            return {"ok": False, "message": "wizard cancelled before saving"}
        self.path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        verified_config = AgentConfig.from_env(dry_run=True)
        report = CalibrationVerifier(verified_config).run()
        return {
            "ok": report.ok,
            "message": "calibration profile saved",
            "path": str(self.path),
            "verification": report.to_dict(),
        }

    def _edit_static_transforms(self, profile: dict) -> None:
        transforms = profile.setdefault("static_transforms", [])
        if not isinstance(transforms, list):
            transforms = []
            profile["static_transforms"] = transforms
        self.output("Static transforms: enter xyz/rpy values in meters/radians, or press Enter to keep defaults.")
        for transform in transforms:
            if not isinstance(transform, dict):
                continue
            name = str(transform.get("name") or f"{transform.get('parent_frame')}->{transform.get('child_frame')}")
            transform["xyz"] = _prompt_float_list(self.input, f"{name} xyz", transform.get("xyz", [0.0, 0.0, 0.0]), 3)
            transform["rpy"] = _prompt_float_list(self.input, f"{name} rpy", transform.get("rpy", [0.0, 0.0, 0.0]), 3)

    def _edit_table(self, profile: dict) -> None:
        primary_table = profile.setdefault("table", {}).setdefault("primary_table", {})
        tag = primary_table.setdefault("tag", {})
        tag["id"] = _prompt_int(self.input, "Table AprilTag id", tag.get("id", 0))
        tag["size_m"] = _prompt_float(self.input, "Table AprilTag side length in meters", tag.get("size_m", 0.08))
        tag.setdefault("frame_id", f"table_tag_{tag['id']}")
        tag_to_table = tag.setdefault("tag_to_table", {})
        tag_to_table["xyz"] = _prompt_float_list(self.input, "tag_to_table xyz", tag_to_table.get("xyz", [0.0, 0.0, 0.0]), 3)
        tag_to_table["rpy"] = _prompt_float_list(self.input, "tag_to_table rpy", tag_to_table.get("rpy", [0.0, 0.0, 0.0]), 3)

        plane = primary_table.setdefault("plane", {})
        plane["height_m"] = _prompt_float(self.input, "Table height in meters", plane.get("height_m", 0.0))
        plane["normal"] = _prompt_float_list(self.input, "Table normal", plane.get("normal", [0.0, 0.0, 1.0]), 3)
        bounds = primary_table.setdefault("bounds", {})
        for axis, default in [("x", [-0.60, 0.60]), ("y", [-0.40, 0.40]), ("z", [0.0, 0.50])]:
            bounds[axis] = _prompt_float_list(self.input, f"Table bounds {axis} min max", bounds.get(axis, default), 2)

    def _edit_scene_origin(self, profile: dict) -> None:
        scene_origin = profile.setdefault("scene_origin", {})
        scene_origin["enabled"] = _prompt_bool(self.input, "Enable scene origin navigation", scene_origin.get("enabled", True))
        scene_origin["frame_id"] = _prompt_text(self.input, "Scene origin frame", scene_origin.get("frame_id", "map"))
        pose = scene_origin.setdefault("pose", {})
        for key in ["x", "y", "z", "roll", "pitch", "yaw"]:
            pose[key] = _prompt_float(self.input, f"Scene origin {key}", pose.get(key, 0.0))


def _calibration_profile_path(config: AgentConfig) -> Path:
    local_env = _load_local_env(config.project_root)
    raw_path = os.getenv(
        "ROBOT_AGENT_CALIBRATION_PROFILE",
        local_env.get("ROBOT_AGENT_CALIBRATION_PROFILE", "calibration_profile.yaml"),
    )
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = config_path(config.project_root, str(path))
    return path


def _load_local_env(project_root: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for name in [".env", "deepseek.env"]:
        path = project_root / name
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key:
                values[key] = value.strip().strip('"').strip("'")
    return values


def _confirm(input_fn: InputFn, prompt: str) -> bool:
    return input_fn(prompt).strip().lower() == "yes"


def _prompt_text(input_fn: InputFn, label: str, default) -> str:
    raw = input_fn(f"{label} [{default}]: ").strip()
    return raw or str(default)


def _prompt_bool(input_fn: InputFn, label: str, default) -> bool:
    raw = input_fn(f"{label} [{'yes' if bool(default) else 'no'}]: ").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "y", "on"}


def _prompt_int(input_fn: InputFn, label: str, default) -> int:
    raw = input_fn(f"{label} [{default}]: ").strip()
    return int(raw) if raw else int(default)


def _prompt_float(input_fn: InputFn, label: str, default) -> float:
    raw = input_fn(f"{label} [{default}]: ").strip()
    return float(raw) if raw else float(default)


def _prompt_float_list(input_fn: InputFn, label: str, default, length: int) -> list[float]:
    default_values = [float(item) for item in default]
    raw = input_fn(f"{label} [{' '.join(str(item) for item in default_values)}]: ").strip()
    if not raw:
        return default_values
    values = [float(item) for item in raw.replace(",", " ").split()]
    if len(values) != length:
        raise ValueError(f"{label} requires {length} numbers")
    return values
