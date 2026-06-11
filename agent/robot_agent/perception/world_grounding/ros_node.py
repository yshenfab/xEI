"""ROS2 integration shell for world grounding.

This file keeps ROS-specific imports out of the core package so the grounding
pipeline can be tested on a normal Python runtime. In a ROS2 workspace, wire
image subscriptions and tf2 into WorldGroundingNode.
"""

from __future__ import annotations

import json
from typing import Optional, Sequence

from .grounding import WorldGrounding
from .schemas import RGBDFrame, WorldState


class WorldGroundingNode:
    """Thin ROS-facing wrapper around WorldGrounding.

    The current project workspace is not a ROS2 package yet, so this class is a
    framework-neutral shell. Once placed inside a ROS2 package, the ``spin``
    method can be expanded with rclpy subscriptions and publishers.
    """

    def __init__(self, grounding: WorldGrounding):
        self.grounding = grounding
        self.last_world_state: Optional[WorldState] = None

    def process_frame(
        self,
        frame: RGBDFrame,
        target_queries: Optional[Sequence[str]] = None,
    ) -> WorldState:
        self.last_world_state = self.grounding.ground(frame, target_queries)
        return self.last_world_state

    def last_world_state_json(self) -> str:
        if self.last_world_state is None:
            return "{}"
        return json.dumps(self.last_world_state.to_dict(), ensure_ascii=False, indent=2)

    def spin(self) -> None:
        raise NotImplementedError(
            "ROS2 wiring is intentionally left as an integration step. "
            "Use process_frame() with synchronized RGB-D frames, then publish "
            "WorldState JSON or a custom ROS message."
        )
