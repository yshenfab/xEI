from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from core.gui.web_console_protocol import mock_replay_payloads


def sessions_dir(data_root: Path) -> Path:
    return data_root / "debug_sessions"


def current_session_path(data_root: Path) -> Path:
    return sessions_dir(data_root) / "current_session.txt"


def start_session(data_root: Path) -> dict[str, Any]:
    session_id = time.strftime("%Y%m%d_%H%M%S")
    root = sessions_dir(data_root) / session_id
    root.mkdir(parents=True, exist_ok=True)
    metadata = {
        "session_id": session_id,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "snapshots": [],
    }
    (root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    current_session_path(data_root).parent.mkdir(parents=True, exist_ok=True)
    current_session_path(data_root).write_text(session_id + "\n", encoding="utf-8")
    return {"session_id": session_id, "path": str(root), "metadata": metadata}


def active_session_id(data_root: Path) -> str:
    path = current_session_path(data_root)
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def ensure_session(data_root: Path) -> dict[str, Any]:
    session_id = active_session_id(data_root)
    root = sessions_dir(data_root) / session_id if session_id else None
    if not session_id or root is None or not root.exists():
        return start_session(data_root)
    return {"session_id": session_id, "path": str(root), "metadata": read_session_metadata(data_root, session_id)}


def read_session_metadata(data_root: Path, session_id: str) -> dict[str, Any]:
    path = sessions_dir(data_root) / session_id / "metadata.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"session_id": session_id, "snapshots": []}
    return data if isinstance(data, dict) else {"session_id": session_id, "snapshots": []}


def write_session_snapshot(data_root: Path, snapshot: dict[str, Any]) -> dict[str, Any]:
    session = ensure_session(data_root)
    session_id = session["session_id"]
    root = Path(session["path"])
    index = len(read_session_metadata(data_root, session_id).get("snapshots", [])) + 1
    snapshot_id = f"snapshot_{index:03d}"
    payload = {
        "snapshot_id": snapshot_id,
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **snapshot,
    }
    snapshot_path = root / f"{snapshot_id}.json"
    snapshot_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = read_session_metadata(data_root, session_id)
    snapshots = metadata.get("snapshots")
    if not isinstance(snapshots, list):
        snapshots = []
    snapshots.append({"snapshot_id": snapshot_id, "path": str(snapshot_path), "captured_at": payload["captured_at"]})
    metadata["snapshots"] = snapshots
    (root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"session_id": session_id, "snapshot_id": snapshot_id, "path": str(snapshot_path), "metadata": metadata}


def list_sessions(data_root: Path) -> list[dict[str, Any]]:
    root = sessions_dir(data_root)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(root.iterdir(), reverse=True):
        if not path.is_dir():
            continue
        metadata = read_session_metadata(data_root, path.name)
        items.append(
            {
                "session_id": path.name,
                "path": str(path),
                "started_at": metadata.get("started_at", ""),
                "snapshot_count": len(metadata.get("snapshots", []) if isinstance(metadata.get("snapshots"), list) else []),
            }
        )
    return items


def replay_items() -> list[dict[str, Any]]:
    return mock_replay_payloads()


def replay_item(item_id: str) -> dict[str, Any] | None:
    return next((item for item in mock_replay_payloads() if item["id"] == item_id), None)
