from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


ExecutionStatus = Literal["succeeded", "failed", "timeout", "rejected", "unsupported"]


@dataclass(frozen=True)
class ExecutionFeedback:
    ok: bool
    status: ExecutionStatus
    message: str
    action: str | None = None
    backend: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "action": self.action,
            "backend": self.backend,
            "details": self.details,
        }


def succeeded(message: str, *, action: str | None = None, backend: str | None = None, **details: Any) -> dict[str, Any]:
    return ExecutionFeedback(True, "succeeded", message, action=action, backend=backend, details=details).to_dict()


def failed(
    message: str,
    *,
    action: str | None = None,
    backend: str | None = None,
    status: ExecutionStatus = "failed",
    **details: Any,
) -> dict[str, Any]:
    return ExecutionFeedback(False, status, message, action=action, backend=backend, details=details).to_dict()
