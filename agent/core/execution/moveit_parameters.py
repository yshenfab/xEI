"""Validation helpers shared by the ROS MoveIt client and local tests."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MoveItTuning:
    planning_time_s: float
    planning_attempts: int
    velocity_scaling: float
    acceleration_scaling: float
    server_timeout_s: float
    goal_response_timeout_s: float
    result_timeout_s: float


def validate_moveit_tuning(
    *,
    planning_time_s: float,
    planning_attempts: int,
    velocity_scaling: float,
    acceleration_scaling: float,
    server_timeout_s: float,
    goal_response_timeout_s: float,
    result_timeout_s: float,
) -> MoveItTuning:
    values = _finite_tuning_values(
        {
        "planning_time_s": planning_time_s,
        "velocity_scaling": velocity_scaling,
        "acceleration_scaling": acceleration_scaling,
        "server_timeout_s": server_timeout_s,
        "goal_response_timeout_s": goal_response_timeout_s,
        "result_timeout_s": result_timeout_s,
        }
    )
    _validate_positive_timings(values)
    _validate_scalings(values)
    attempts = _planning_attempts(planning_attempts)
    return MoveItTuning(
        planning_time_s=values["planning_time_s"],
        planning_attempts=attempts,
        velocity_scaling=values["velocity_scaling"],
        acceleration_scaling=values["acceleration_scaling"],
        server_timeout_s=values["server_timeout_s"],
        goal_response_timeout_s=values["goal_response_timeout_s"],
        result_timeout_s=values["result_timeout_s"],
    )


def _finite_tuning_values(raw_values: dict[str, float]) -> dict[str, float]:
    if any(isinstance(value, bool) for value in raw_values.values()):
        raise ValueError("MoveIt timing and scaling values must be finite")
    try:
        values = {name: float(value) for name, value in raw_values.items()}
    except (TypeError, ValueError):
        raise ValueError("MoveIt timing and scaling values must be finite") from None
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("MoveIt timing and scaling values must be finite")
    return values


def _validate_positive_timings(values: dict[str, float]) -> None:
    for name in (
        "planning_time_s",
        "server_timeout_s",
        "goal_response_timeout_s",
        "result_timeout_s",
    ):
        if values[name] <= 0.0:
            raise ValueError(f"MoveIt {name} must be greater than zero")


def _validate_scalings(values: dict[str, float]) -> None:
    for name in ("velocity_scaling", "acceleration_scaling"):
        if not 0.0 < values[name] <= 1.0:
            raise ValueError(f"MoveIt {name} must be in (0, 1]")


def _planning_attempts(value: int) -> int:
    if isinstance(value, bool):
        raise ValueError("MoveIt planning_attempts must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError("MoveIt planning_attempts must be an integer") from None
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError("MoveIt planning_attempts must be an integer")
    attempts = int(numeric)
    if attempts < 1:
        raise ValueError("MoveIt planning_attempts must be at least 1")
    return attempts
