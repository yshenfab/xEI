from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Any

from open.types import ExecutionResult


@dataclass
class MemoryEntry:
    timestamp: float
    instruction: str
    ok: bool
    message: str
    plan: dict[str, Any] | None = None
    plan_preview: str | None = None
    user_feedback: list[dict[str, Any]] = field(default_factory=list)
    runtime_state: dict[str, Any] | None = None
    data_log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "instruction": self.instruction,
            "ok": self.ok,
            "message": self.message,
            "plan": self.plan,
            "plan_preview": self.plan_preview,
            "user_feedback": self.user_feedback,
            "runtime_state": self.runtime_state,
            "data_log_path": self.data_log_path,
        }


@dataclass
class AgentMemory:
    max_entries: int = 5
    entries: list[MemoryEntry] = field(default_factory=list)

    def add_result(self, instruction: str, result: ExecutionResult) -> None:
        self.entries.append(
            MemoryEntry(
                timestamp=time(),
                instruction=instruction,
                ok=result.ok,
                message=result.message,
                plan=result.plan,
                plan_preview=result.plan_preview,
                user_feedback=list(result.user_feedback),
                runtime_state=result.runtime_state,
                data_log_path=result.data_log_path,
            )
        )
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries :]

    def to_context(self) -> dict[str, Any]:
        recent = [entry.to_dict() for entry in self.entries]
        failures = [entry for entry in recent if not entry["ok"]]
        return {
            "recent_executions": recent,
            "last_execution": recent[-1] if recent else None,
            "last_failure": failures[-1] if failures else None,
        }
