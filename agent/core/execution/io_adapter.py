from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from core.execution.config_values import config_bool
from core.execution.execution_feedback import failed, succeeded


class DigitalIOBackend(Protocol):
    def set_do(self, channel: int, value: int | float | bool) -> bool:
        ...


@dataclass
class DigitalIOAdapter:
    backend: DigitalIOBackend | None = None
    dry_run: bool = True
    last_outputs: dict[int, int | float | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dry_run = config_bool(self.dry_run, "digital_io.dry_run")

    def set_do(self, channel: int, value: int | float | bool) -> dict:
        try:
            channel, value = validate_digital_output(channel, value)
        except ValueError as exc:
            return failed(
                str(exc),
                action="set_do",
                backend="digital_io",
                status="rejected",
            )
        if self.dry_run:
            self.last_outputs[channel] = value
            return succeeded(f"dry-run set DO {channel}={value}", action="set_do", backend="digital_io", channel=channel, value=value)
        if self.backend is None:
            return failed("No digital IO backend configured", action="set_do", backend="digital_io", channel=channel, value=value)
        ok = self.backend.set_do(channel, value)
        if ok is True:
            self.last_outputs[channel] = value
            return succeeded(f"set DO {channel}={value}", action="set_do", backend="digital_io", channel=channel, value=value)
        return failed(f"failed to set DO {channel}={value}", action="set_do", backend="digital_io", channel=channel, value=value)


def validate_digital_output(channel: Any, value: Any) -> tuple[int, int | bool]:
    if isinstance(channel, bool):
        raise ValueError("digital output channel must be a non-negative integer")
    try:
        numeric_channel = float(channel)
    except (TypeError, ValueError):
        raise ValueError("digital output channel must be a non-negative integer") from None
    if (
        not math.isfinite(numeric_channel)
        or not numeric_channel.is_integer()
        or numeric_channel < 0.0
    ):
        raise ValueError("digital output channel must be a non-negative integer")

    if isinstance(value, bool):
        normalized_value: int | bool = value
    else:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError("digital output value must be 0, 1, or boolean") from None
        if not math.isfinite(numeric_value) or numeric_value not in (0.0, 1.0):
            raise ValueError("digital output value must be 0, 1, or boolean")
        normalized_value = int(numeric_value)
    return int(numeric_channel), normalized_value
