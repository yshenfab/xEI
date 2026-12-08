from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Any
from uuid import uuid4

from core.perception.world_grounding.schemas import RGBDFrame
from open.types import ExecutionResult, RobotState, WorldObject


@dataclass
class EpisodeRecorderConfig:
    enabled: bool = False
    log_dir: Path = field(default_factory=lambda: Path("logs") / "episodes")
    include_rgbd_refs: bool = True


class EpisodeRecorder:
    """Append OpenEI-style execution episodes as JSONL records."""

    def __init__(self, config: EpisodeRecorderConfig | None = None):
        self.config = config or EpisodeRecorderConfig()
        if self.config.enabled:
            self.config.log_dir.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        instruction: str,
        result: ExecutionResult,
        world: list[WorldObject],
        robot_state: RobotState,
        runtime_state: dict[str, Any] | None = None,
        rgbd_ref: dict[str, Any] | None = None,
        rgbd_frame: RGBDFrame | None = None,
    ) -> Path | None:
        if not self.config.enabled:
            return None
        episode_id = f"episode_{uuid4().hex[:12]}"
        if self.config.include_rgbd_refs and rgbd_ref is None and rgbd_frame is not None:
            rgbd_ref = self._write_rgbd_files(episode_id, rgbd_frame)
        payload = {
            "episode_id": episode_id,
            "timestamp": time(),
            "instruction": instruction,
            "plan_state": result.plan,
            "runtime_state": runtime_state or {},
            "world": [item.to_dict() for item in world],
            "robot_state": robot_state.to_dict(),
            "execution_result": result.to_dict(),
            "success": result.ok,
            "failure_message": None if result.ok else result.message,
            "rgbd_ref": rgbd_ref if self.config.include_rgbd_refs else None,
            "intervention": None,
        }
        path = self.config.log_dir / f"{episode_id}.jsonl"
        path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def _write_rgbd_files(self, episode_id: str, frame: RGBDFrame) -> dict[str, Any]:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - numpy is expected in RGB-D runtime
            raise RuntimeError("RGB-D episode recording requires numpy") from exc

        episode_dir = self.config.log_dir / episode_id
        episode_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = episode_dir / "rgb.npy"
        depth_path = episode_dir / "depth.npy"
        camera_info_path = episode_dir / "camera_info.json"
        np.save(rgb_path, np.asarray(frame.rgb), allow_pickle=False)
        np.save(depth_path, np.asarray(frame.depth), allow_pickle=False)
        camera_info_path.write_text(
            json.dumps(
                {
                    "frame_id": frame.camera_info.frame_id,
                    "width": frame.camera_info.width,
                    "height": frame.camera_info.height,
                    "fx": frame.camera_info.fx,
                    "fy": frame.camera_info.fy,
                    "cx": frame.camera_info.cx,
                    "cy": frame.camera_info.cy,
                    "depth_scale": frame.camera_info.depth_scale,
                    "timestamp": frame.timestamp,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "camera_info_path": str(camera_info_path),
            "timestamp": frame.timestamp,
            "camera_frame": frame.camera_info.frame_id,
        }
