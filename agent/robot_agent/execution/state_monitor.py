from __future__ import annotations

from robot_agent.types import RobotState


class StateMonitor:
    def current_state(self) -> RobotState:
        return RobotState()

