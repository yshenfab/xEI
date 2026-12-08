from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from open.config import load_config_file
from core.runtime.skills import MotionGoal


POSE_AXES = frozenset({"x", "y", "z", "roll", "pitch", "yaw"})


@dataclass(frozen=True)
class RuntimeSafetyLimits:
    workspace: dict[str, tuple[float, float]]
    max_relative_translation_m: float
    max_relative_rotation_deg: float

    @classmethod
    def from_config(cls, data: dict[str, Any]) -> "RuntimeSafetyLimits":
        data = _merge_config(_default_safety_config(), data)
        raw_workspace = data.get("workspace", {})
        if not isinstance(raw_workspace, dict):
            raise ValueError("safety workspace must be an object")
        workspace = {}
        for axis, values in raw_workspace.items():
            if axis not in {"x", "y", "z"}:
                raise ValueError(f"unsupported safety workspace axis: {axis}")
            if not isinstance(values, list) or len(values) != 2:
                raise ValueError(
                    f"safety workspace {axis} must contain exactly [low, high]"
                )
            if any(isinstance(value, bool) for value in values):
                raise ValueError(
                    f"safety workspace {axis} must contain numeric low and high"
                )
            try:
                low, high = (float(values[0]), float(values[1]))
            except (TypeError, ValueError):
                raise ValueError(
                    f"safety workspace {axis} must contain numeric low and high"
                ) from None
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                raise ValueError(f"safety workspace {axis} must contain finite low < high")
            workspace[axis] = (low, high)
        motion = data.get("motion", {})
        if not isinstance(motion, dict):
            raise ValueError("safety motion limits must be an object")
        max_relative_translation_m = _finite_number(
            _require(motion, "max_relative_translation_m"),
            "max_relative_translation_m",
        )
        max_relative_rotation_deg = _finite_number(
            _require(motion, "max_relative_rotation_deg"),
            "max_relative_rotation_deg",
        )
        limits = cls(
            workspace=workspace,
            max_relative_translation_m=max_relative_translation_m,
            max_relative_rotation_deg=max_relative_rotation_deg,
        )
        if (
            not math.isfinite(limits.max_relative_translation_m)
            or limits.max_relative_translation_m <= 0.0
        ):
            raise ValueError("max_relative_translation_m must be positive and finite")
        if (
            not math.isfinite(limits.max_relative_rotation_deg)
            or limits.max_relative_rotation_deg <= 0.0
        ):
            raise ValueError("max_relative_rotation_deg must be positive and finite")
        return limits


class RuntimeSafetyGate:
    def __init__(self, limits: RuntimeSafetyLimits | None = None):
        self.limits = limits or RuntimeSafetyLimits.from_config({})

    def validate_goal(self, goal: MotionGoal) -> None:
        if goal.action.startswith("nav_") or goal.action.startswith("base_") or goal.action == "stop_navigation":
            return
        if goal.pose is not None:
            self._validate_workspace(goal.pose)
        if goal.relative is not None:
            self._validate_relative(goal)
        if goal.joint_positions is not None:
            self._validate_joint_positions(goal.joint_positions)

    @staticmethod
    def _validate_joint_positions(values: Any) -> None:
        if not isinstance(values, list) or len(values) != 7:
            raise ValueError(
                "safety gate requires exactly seven arm joint positions"
            )
        if any(isinstance(value, bool) for value in values):
            raise ValueError("safety gate rejected non-numeric joint positions")
        try:
            positions = [float(value) for value in values]
        except (TypeError, ValueError):
            raise ValueError(
                "safety gate rejected non-numeric joint positions"
            ) from None
        if not all(math.isfinite(value) for value in positions):
            raise ValueError("safety gate rejected non-finite joint positions")

    def _validate_workspace(self, pose: dict[str, float]) -> None:
        if not isinstance(pose, dict):
            raise ValueError("safety gate requires pose to be an object")
        unknown = set(pose) - POSE_AXES
        if unknown:
            raise ValueError(
                "safety gate rejected unsupported pose axes: "
                + ", ".join(sorted(unknown))
            )
        for axis, raw_value in pose.items():
            if isinstance(raw_value, bool):
                raise ValueError(f"safety gate rejected non-numeric pose {axis}")
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"safety gate rejected non-numeric pose {axis}"
                ) from None
            if not math.isfinite(value):
                raise ValueError(f"safety gate rejected non-finite pose {axis}")
        for axis, (low, high) in self.limits.workspace.items():
            value = pose.get(axis)
            if value is None:
                continue
            value = float(value)
            if value < low or value > high:
                raise ValueError(f"safety gate rejected pose {axis}={value:.3f}; allowed [{low:.3f}, {high:.3f}]")

    def _validate_relative(self, goal: MotionGoal) -> None:
        rel = goal.relative or {}
        if not isinstance(rel, dict):
            raise ValueError("safety gate requires relative motion to be an object")
        unknown = set(rel) - POSE_AXES
        if unknown:
            raise ValueError(
                "safety gate rejected unsupported relative axes: "
                + ", ".join(sorted(unknown))
            )
        if any(isinstance(rel.get(axis, 0.0), bool) for axis in POSE_AXES):
            raise ValueError("safety gate rejected non-numeric relative motion")
        try:
            values = {
                axis: float(rel.get(axis, 0.0))
                for axis in ["x", "y", "z", "roll", "pitch", "yaw"]
            }
        except (TypeError, ValueError):
            raise ValueError(
                "safety gate rejected non-numeric relative motion"
            ) from None
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("safety gate rejected non-finite relative motion")
        translation = math.sqrt(
            sum(values[axis] ** 2 for axis in ["x", "y", "z"])
        )
        rotation_rad = math.sqrt(
            sum(values[axis] ** 2 for axis in ["roll", "pitch", "yaw"])
        )
        rotation_deg = math.degrees(rotation_rad)
        if translation > self.limits.max_relative_translation_m:
            raise ValueError(
                f"safety gate rejected relative translation {translation:.3f}m; "
                f"max {self.limits.max_relative_translation_m:.3f}m"
            )
        if rotation_deg > self.limits.max_relative_rotation_deg:
            raise ValueError(
                f"safety gate rejected relative rotation {rotation_deg:.1f}deg; "
                f"max {self.limits.max_relative_rotation_deg:.1f}deg"
            )


def _default_safety_config() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[2] / "open" / "profiles" / "safety_limits.yaml"
    data = load_config_file(path)
    if not data:
        raise RuntimeError(f"safety limits config is missing or empty: {path}")
    return data


def _merge_config(defaults: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(value)
            merged[key] = nested
        else:
            merged[key] = value
    return merged


def _require(data: dict[str, Any], key: str) -> Any:
    if key not in data:
        raise ValueError(f"safety limits config is missing motion.{key}")
    return data[key]


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number
