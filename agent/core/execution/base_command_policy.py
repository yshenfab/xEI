"""Pure safety policy for planar mobile-base velocity commands."""

from __future__ import annotations

import math
from dataclasses import dataclass


DEFAULT_MAX_LINEAR_SPEED_M_S = 0.26
DEFAULT_MAX_ANGULAR_SPEED_RAD_S = 1.0


@dataclass(frozen=True)
class PlanarTwist:
    linear_x: float
    linear_y: float
    angular_z: float


def sanitize_planar_twist(
    linear_x: float,
    linear_y: float,
    angular_z: float,
    *,
    max_linear_speed_m_s: float,
    max_angular_speed_rad_s: float,
) -> PlanarTwist:
    """Validate and clamp a planar velocity command while preserving direction."""

    raw_values = (
        linear_x,
        linear_y,
        angular_z,
        max_linear_speed_m_s,
        max_angular_speed_rad_s,
    )
    if any(isinstance(value, bool) for value in raw_values):
        raise ValueError("base velocity command and limits must be finite numbers")
    try:
        values = [float(value) for value in raw_values]
    except (TypeError, ValueError):
        raise ValueError(
            "base velocity command and limits must be finite numbers"
        ) from None
    if not all(math.isfinite(value) for value in values):
        raise ValueError("base velocity command and limits must be finite")
    max_linear = values[3]
    max_angular = values[4]
    if max_linear <= 0.0 or max_angular <= 0.0:
        raise ValueError("base velocity limits must be greater than zero")

    vx, vy, wz = values[:3]
    linear_norm = math.hypot(vx, vy)
    if linear_norm > max_linear:
        scale = max_linear / linear_norm
        vx *= scale
        vy *= scale
    wz = max(-max_angular, min(max_angular, wz))
    return PlanarTwist(vx, vy, wz)
