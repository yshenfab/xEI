from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from robot_agent.execution.execution_feedback import failed, succeeded


class DigitalIOBackend(Protocol):
    def set_do(self, channel: int, value: int | float | bool) -> bool:
        ...


@dataclass
class DigitalIOAdapter:
    backend: DigitalIOBackend | None = None
    dry_run: bool = True
    last_outputs: dict[int, int | float | bool] = field(default_factory=dict)

    def set_do(self, channel: int, value: int | float | bool) -> dict:
        self.last_outputs[channel] = value
        if self.dry_run:
            return succeeded(f"dry-run set DO {channel}={value}", action="set_do", backend="digital_io", channel=channel, value=value)
        if self.backend is None:
            return failed("No digital IO backend configured", action="set_do", backend="digital_io", channel=channel, value=value)
        ok = self.backend.set_do(channel, value)
        if ok:
            return succeeded(f"set DO {channel}={value}", action="set_do", backend="digital_io", channel=channel, value=value)
        return failed(f"failed to set DO {channel}={value}", action="set_do", backend="digital_io", channel=channel, value=value)
