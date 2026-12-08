from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from core.execution.config_values import config_bool
from core.execution.execution_feedback import failed, succeeded
from core.runtime.skills import MotionGoal


FrameProvider = Callable[[], Optional[Any]]


@dataclass(frozen=True)
class CameraExecutorConfig:
    max_frame_age_s: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.max_frame_age_s, bool):
            raise ValueError(
                "camera max_frame_age_s must be positive and finite"
            )
        try:
            max_frame_age_s = float(self.max_frame_age_s)
        except (TypeError, ValueError):
            raise ValueError(
                "camera max_frame_age_s must be positive and finite"
            ) from None
        if not math.isfinite(max_frame_age_s) or max_frame_age_s <= 0.0:
            raise ValueError("camera max_frame_age_s must be positive and finite")
        object.__setattr__(self, "max_frame_age_s", max_frame_age_s)


class CameraCaptureExecutor:
    """Consume a fresh synchronized RGB-D frame for an observe skill.

    Semantic grounding happens before execution.  The explicit observation
    step confirms that the camera is still producing a fresh RGB-D frame; it
    is not a mechanical-arm action.
    """

    def __init__(
        self,
        frame_provider: FrameProvider | None = None,
        *,
        config: CameraExecutorConfig | None = None,
        dry_run: bool = True,
    ) -> None:
        self.frame_provider = frame_provider
        self.config = config or CameraExecutorConfig()
        self.dry_run = config_bool(dry_run, "camera.dry_run")

    def validate_goal(self, goal: MotionGoal) -> None:
        if goal.action != "capture_image":
            raise ValueError(f"Unsupported camera action: {goal.action}")

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.action != "capture_image":
            return failed(
                f"Unsupported camera action: {goal.action}",
                action=goal.action,
                backend="camera",
                status="unsupported",
            )
        if self.dry_run:
            return succeeded(
                "dry-run RGB-D capture",
                action=goal.action,
                backend="camera_dry_run",
                metadata=goal.metadata or {},
            )
        if self.frame_provider is None:
            return failed(
                "RGB-D frame provider is not configured",
                action=goal.action,
                backend="camera",
            )
        try:
            frame = self.frame_provider()
        except Exception as exc:
            return failed(
                f"RGB-D frame read failed: {exc}",
                action=goal.action,
                backend="camera",
            )
        if frame is None:
            return failed(
                "no synchronized RGB-D frame is available",
                action=goal.action,
                backend="camera",
                status="timeout",
            )
        try:
            timestamp, frame_id, width, height = _validate_frame(frame)
        except (AttributeError, TypeError, ValueError) as exc:
            return failed(
                str(exc),
                action=goal.action,
                backend="camera",
                status="rejected",
            )
        age_s = time.time() - timestamp
        if age_s > self.config.max_frame_age_s:
            return failed(
                "latest synchronized RGB-D frame is stale",
                action=goal.action,
                backend="camera",
                status="timeout",
                frame_age_s=age_s,
                max_frame_age_s=self.config.max_frame_age_s,
            )
        if age_s < -self.config.max_frame_age_s:
            return failed(
                "latest synchronized RGB-D frame timestamp is in the future",
                action=goal.action,
                backend="camera",
                status="rejected",
                frame_age_s=age_s,
                max_future_offset_s=self.config.max_frame_age_s,
            )
        return succeeded(
            "fresh synchronized RGB-D frame captured",
            action=goal.action,
            backend="camera",
            frame_timestamp=timestamp,
            frame_age_s=age_s,
            frame_id=frame_id,
            width=width,
            height=height,
            metadata=goal.metadata or {},
        )


def _validate_frame(frame: Any) -> tuple[float, str, int, int]:
    if getattr(frame, "rgb", None) is None or getattr(frame, "depth", None) is None:
        raise ValueError("RGB-D frame requires both rgb and depth data")
    timestamp = _finite_number(getattr(frame, "timestamp", None), "RGB-D timestamp")
    if timestamp <= 0.0:
        raise ValueError("RGB-D frame timestamp must be positive")
    camera_info = getattr(frame, "camera_info", None)
    if camera_info is None:
        raise ValueError("RGB-D frame camera_info is missing")
    frame_id = getattr(camera_info, "frame_id", None)
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("RGB-D camera frame_id must not be empty")
    width = _positive_integer(getattr(camera_info, "width", None), "RGB-D width")
    height = _positive_integer(getattr(camera_info, "height", None), "RGB-D height")
    _positive_number(getattr(camera_info, "fx", None), "RGB-D fx")
    _positive_number(getattr(camera_info, "fy", None), "RGB-D fy")
    _finite_number(getattr(camera_info, "cx", None), "RGB-D cx")
    _finite_number(getattr(camera_info, "cy", None), "RGB-D cy")
    return timestamp, frame_id.strip(), width, height


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive_number(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _positive_integer(value: Any, name: str) -> int:
    number = _finite_number(value, name)
    if not number.is_integer() or number < 1.0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)
