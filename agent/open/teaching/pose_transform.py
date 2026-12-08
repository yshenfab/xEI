from __future__ import annotations

import math
from typing import Any


AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def relative_pose(reference_pose: dict[str, Any], world_pose: dict[str, Any]) -> dict[str, float]:
    """Return world_pose expressed in reference_pose coordinates."""

    ref_t = _translation(reference_pose)
    world_t = _translation(world_pose)
    ref_r = _rotation_from_pose(reference_pose)
    world_r = _rotation_from_pose(world_pose)
    ref_r_t = _transpose(ref_r)
    rel_t = _mat_vec(ref_r_t, [world_t[i] - ref_t[i] for i in range(3)])
    rel_r = _mat_mul(ref_r_t, world_r)
    roll, pitch, yaw = _matrix_to_rpy(rel_r)
    return _clean_pose(
        {
            "x": rel_t[0],
            "y": rel_t[1],
            "z": rel_t[2],
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
        }
    )


def compose_pose(reference_pose: dict[str, Any], local_pose: dict[str, Any]) -> dict[str, float]:
    """Return local_pose transformed by reference_pose into world coordinates."""

    ref_t = _translation(reference_pose)
    local_t = _translation(local_pose)
    ref_r = _rotation_from_pose(reference_pose)
    local_r = _rotation_from_pose(local_pose)
    world_t_delta = _mat_vec(ref_r, local_t)
    world_r = _mat_mul(ref_r, local_r)
    roll, pitch, yaw = _matrix_to_rpy(world_r)
    return _clean_pose(
        {
            "x": ref_t[0] + world_t_delta[0],
            "y": ref_t[1] + world_t_delta[1],
            "z": ref_t[2] + world_t_delta[2],
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
        }
    )


def csv_row_pose(row: dict[str, Any]) -> dict[str, float]:
    return {
        "x": _float(row, "x"),
        "y": _float(row, "y"),
        "z": _float(row, "z"),
        "qx": _float(row, "qx"),
        "qy": _float(row, "qy"),
        "qz": _float(row, "qz"),
        "qw": _float(row, "qw"),
    }


def normalize_pose(value: dict[str, Any], *, context: str) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    for axis in ("x", "y", "z"):
        if axis not in value:
            raise ValueError(f"{context} missing required field {axis!r}")
    pose = {
        "x": _float(value, "x"),
        "y": _float(value, "y"),
        "z": _float(value, "z"),
    }
    has_rpy = all(axis in value for axis in ("roll", "pitch", "yaw"))
    has_quat = all(axis in value for axis in ("qx", "qy", "qz", "qw"))
    if has_rpy:
        pose.update(
            {
                "roll": _float(value, "roll"),
                "pitch": _float(value, "pitch"),
                "yaw": _float(value, "yaw"),
            }
        )
        return pose
    if has_quat:
        roll, pitch, yaw = _matrix_to_rpy(_quat_to_matrix(_float(value, "qx"), _float(value, "qy"), _float(value, "qz"), _float(value, "qw")))
        pose.update({"roll": roll, "pitch": pitch, "yaw": yaw})
        return _clean_pose(pose)
    raise ValueError(f"{context} must include roll/pitch/yaw or qx/qy/qz/qw")


def _translation(pose: dict[str, Any]) -> list[float]:
    return [float(pose.get("x", 0.0)), float(pose.get("y", 0.0)), float(pose.get("z", 0.0))]


def _rotation_from_pose(pose: dict[str, Any]) -> list[list[float]]:
    if all(axis in pose for axis in ("roll", "pitch", "yaw")):
        return _rpy_to_matrix(float(pose["roll"]), float(pose["pitch"]), float(pose["yaw"]))
    if all(axis in pose for axis in ("qx", "qy", "qz", "qw")):
        return _quat_to_matrix(float(pose["qx"]), float(pose["qy"]), float(pose["qz"]), float(pose["qw"]))
    return _rpy_to_matrix(0.0, 0.0, 0.0)


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _quat_to_matrix(qx: float, qy: float, qz: float, qw: float) -> list[list[float]]:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm == 0.0:
        raise ValueError("quaternion norm must be non-zero")
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _matrix_to_rpy(matrix: list[list[float]]) -> tuple[float, float, float]:
    sy = -matrix[2][0]
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    cp = math.cos(pitch)
    if abs(cp) > 1e-9:
        roll = math.atan2(matrix[2][1], matrix[2][2])
        yaw = math.atan2(matrix[1][0], matrix[0][0])
    else:
        roll = 0.0
        yaw = math.atan2(-matrix[0][1], matrix[1][1])
    return roll, pitch, yaw


def _transpose(matrix: list[list[float]]) -> list[list[float]]:
    return [[matrix[j][i] for j in range(3)] for i in range(3)]


def _mat_vec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [sum(matrix[row][col] * vector[col] for col in range(3)) for row in range(3)]


def _mat_mul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [
        [sum(left[row][k] * right[k][col] for k in range(3)) for col in range(3)]
        for row in range(3)
    ]


def _float(data: dict[str, Any], key: str) -> float:
    try:
        return float(data[key])
    except KeyError as exc:
        raise ValueError(f"pose missing required field {key!r}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pose field {key!r} must be numeric") from exc


def _clean_pose(pose: dict[str, float]) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    for key in AXES:
        value = float(pose.get(key, 0.0))
        cleaned[key] = 0.0 if abs(value) < 1e-12 else round(value, 12)
    return cleaned
