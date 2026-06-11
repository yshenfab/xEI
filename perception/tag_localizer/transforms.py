from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


class TransformError(ValueError):
    """Raised when rigid transforms cannot be composed or parsed."""


@dataclass(frozen=True)
class RigidTransform:
    """Pose of ``child_frame`` expressed in ``parent_frame``.

    Composition follows the ROS tf convention:
    ``T_a_c = T_a_b.compose(T_b_c)``.
    """

    parent_frame: str
    child_frame: str
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @classmethod
    def identity(cls, frame_id: str) -> "RigidTransform":
        return cls(parent_frame=frame_id, child_frame=frame_id)

    @classmethod
    def from_xyz_rpy(
        cls,
        *,
        parent_frame: str,
        child_frame: str,
        xyz: Iterable[float] = (0.0, 0.0, 0.0),
        rpy: Iterable[float] = (0.0, 0.0, 0.0),
    ) -> "RigidTransform":
        return cls(
            parent_frame=parent_frame,
            child_frame=child_frame,
            translation=_vector3(xyz, "xyz"),
            rotation_xyzw=quaternion_from_rpy(*_vector3(rpy, "rpy")),
        )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        parent_frame: str,
        child_frame: str,
    ) -> "RigidTransform":
        return cls.from_xyz_rpy(
            parent_frame=parent_frame,
            child_frame=child_frame,
            xyz=data.get("xyz", (0.0, 0.0, 0.0)),
            rpy=data.get("rpy", (0.0, 0.0, 0.0)),
        ).with_rotation(data.get("quaternion_xyzw"))

    def with_rotation(self, rotation_xyzw: Iterable[float] | None) -> "RigidTransform":
        if rotation_xyzw is None:
            return self
        return RigidTransform(
            parent_frame=self.parent_frame,
            child_frame=self.child_frame,
            translation=self.translation,
            rotation_xyzw=normalize_quaternion(_quaternion(rotation_xyzw, "quaternion_xyzw")),
        )

    def compose(self, other: "RigidTransform") -> "RigidTransform":
        if self.child_frame != other.parent_frame:
            raise TransformError(
                f"Cannot compose {self.parent_frame}->{self.child_frame} "
                f"with {other.parent_frame}->{other.child_frame}"
            )
        left = self.as_matrix()
        right = other.as_matrix()
        return RigidTransform.from_matrix(
            parent_frame=self.parent_frame,
            child_frame=other.child_frame,
            matrix=_matmul4(left, right),
        )

    def inverse(self) -> "RigidTransform":
        matrix = self.as_matrix()
        rotation = [row[:3] for row in matrix[:3]]
        rotation_t = _transpose3(rotation)
        translation = [matrix[0][3], matrix[1][3], matrix[2][3]]
        inverse_translation = _matvec3(rotation_t, tuple(-value for value in translation))
        inverse_matrix = [
            [rotation_t[0][0], rotation_t[0][1], rotation_t[0][2], inverse_translation[0]],
            [rotation_t[1][0], rotation_t[1][1], rotation_t[1][2], inverse_translation[1]],
            [rotation_t[2][0], rotation_t[2][1], rotation_t[2][2], inverse_translation[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
        return RigidTransform.from_matrix(
            parent_frame=self.child_frame,
            child_frame=self.parent_frame,
            matrix=inverse_matrix,
        )

    def as_matrix(self) -> list[list[float]]:
        rotation = rotation_matrix_from_quaternion(self.rotation_xyzw)
        x, y, z = self.translation
        return [
            [rotation[0][0], rotation[0][1], rotation[0][2], x],
            [rotation[1][0], rotation[1][1], rotation[1][2], y],
            [rotation[2][0], rotation[2][1], rotation[2][2], z],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @classmethod
    def from_matrix(
        cls,
        *,
        parent_frame: str,
        child_frame: str,
        matrix: list[list[float]],
    ) -> "RigidTransform":
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise TransformError("Transform matrix must be 4x4")
        rotation = [row[:3] for row in matrix[:3]]
        return cls(
            parent_frame=parent_frame,
            child_frame=child_frame,
            translation=(float(matrix[0][3]), float(matrix[1][3]), float(matrix[2][3])),
            rotation_xyzw=quaternion_from_rotation_matrix(rotation),
        )

    def as_pose_dict(self) -> dict[str, float]:
        roll, pitch, yaw = rpy_from_quaternion(self.rotation_xyzw)
        x, y, z = self.translation
        return {
            "x": x,
            "y": y,
            "z": z,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_frame": self.parent_frame,
            "child_frame": self.child_frame,
            "translation": list(self.translation),
            "rotation_xyzw": list(self.rotation_xyzw),
            "pose": self.as_pose_dict(),
        }


def quaternion_from_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return normalize_quaternion(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )
    )


def rpy_from_quaternion(rotation_xyzw: Iterable[float]) -> tuple[float, float, float]:
    x, y, z, w = normalize_quaternion(_quaternion(rotation_xyzw, "rotation_xyzw"))
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return (roll, pitch, yaw)


def rotation_matrix_from_quaternion(rotation_xyzw: Iterable[float]) -> list[list[float]]:
    x, y, z, w = normalize_quaternion(_quaternion(rotation_xyzw, "rotation_xyzw"))
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


def quaternion_from_rotation_matrix(matrix: list[list[float]]) -> tuple[float, float, float, float]:
    m00, m01, m02 = matrix[0]
    m10, m11, m12 = matrix[1]
    m20, m21, m22 = matrix[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return normalize_quaternion((x, y, z, w))


def normalize_quaternion(rotation_xyzw: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(value * value for value in rotation_xyzw))
    if norm <= 0.0:
        raise TransformError("Quaternion norm must be positive")
    return tuple(value / norm for value in rotation_xyzw)  # type: ignore[return-value]


def _vector3(values: Iterable[float], name: str) -> tuple[float, float, float]:
    result = tuple(float(value) for value in values)
    if len(result) != 3:
        raise TransformError(f"{name} must contain exactly 3 values")
    return result


def _quaternion(values: Iterable[float], name: str) -> tuple[float, float, float, float]:
    result = tuple(float(value) for value in values)
    if len(result) != 4:
        raise TransformError(f"{name} must contain exactly 4 values")
    return result


def _matmul4(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [
        [sum(left[row][idx] * right[idx][col] for idx in range(4)) for col in range(4)]
        for row in range(4)
    ]


def _transpose3(matrix: list[list[float]]) -> list[list[float]]:
    return [[matrix[col][row] for col in range(3)] for row in range(3)]


def _matvec3(matrix: list[list[float]], vector: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(matrix[row][idx] * vector[idx] for idx in range(3)) for row in range(3))  # type: ignore[return-value]
