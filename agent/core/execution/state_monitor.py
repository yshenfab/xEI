from __future__ import annotations

from open.types import RobotState


class StateMonitor:
    def current_state(self) -> RobotState:
        return RobotState()

