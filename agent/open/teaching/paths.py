from __future__ import annotations

import os
from pathlib import Path


AGENT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = AGENT_ROOT.parent


def creo_control_root() -> Path:
    configured = os.environ.get("CREO_CONTROL_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return PROJECT_ROOT.parent / "Creo OpenArm Edition" / "Control"


def teaching_assets_dir() -> Path:
    return AGENT_ROOT / "assets" / "teaching"


def default_teaching_mat_manifest() -> Path:
    return teaching_assets_dir() / "teaching_mat_a4_light_manifest.json"


def openarm_ros2_src_dir() -> Path:
    return creo_control_root() / "ros2_ws" / "src"


def drag_teach_recorder_dir() -> Path:
    return creo_control_root() / "legacy" / "openarm_drag_teach"
