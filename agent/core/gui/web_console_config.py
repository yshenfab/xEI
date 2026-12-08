from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_PORT = 8765


@dataclass(frozen=True)
class ConsoleConfig:
    repo_root: Path
    agent_root: Path
    data_root: Path
    host: str
    port: int
    token: str | None
    allow_real: bool
    max_upload_bytes: int
    mock: bool = False


@dataclass(frozen=True)
class CommandSpec:
    argv: list[str]
    timeout_s: float = 120.0
    parse_json: bool = True
