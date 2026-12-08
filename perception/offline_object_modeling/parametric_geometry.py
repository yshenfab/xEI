"""Dependency-free procedural mesh primitives for laboratory vessels.

All coordinates are millimetres in a right-handed frame with +Z upward.
These helpers deliberately operate on triangle meshes so the parametric
backend remains usable on systems without a CAD kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .mesh_utils import TriangleMesh


@dataclass(frozen=True)
class MeshResolution:
    radial_segments: int = 96
    profile_samples: int = 8
    curve_samples: int = 48
    sweep_segments: int = 32

    def validated(self) -> "MeshResolution":
        if self.radial_segments < 12:
            raise ValueError("radial_segments must be at least 12")
        if self.profile_samples < 1:
            raise ValueError("profile_samples must be positive")
        if self.curve_samples < 4:
            raise ValueError("curve_samples must be at least 4")
        if self.sweep_segments < 8:
            raise ValueError("sweep_segments must be at least 8")
        return self


def merge_meshes(meshes: Sequence[TriangleMesh]) -> TriangleMesh:
    """Concatenate mesh components while retaining their exact geometry."""

    nonempty = [mesh for mesh in meshes if mesh.vertex_count and mesh.face_count]
    if not nonempty:
        return TriangleMesh(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
        )
    vertices = []
    faces = []
    colors = []
    offset = 0
    has_colors = any(mesh.colors is not None for mesh in nonempty)
    for mesh in nonempty:
        vertices.append(np.asarray(mesh.vertices, dtype=np.float32))
        faces.append(np.asarray(mesh.faces, dtype=np.int32) + offset)
        if has_colors:
            colors.append(
                np.asarray(mesh.colors, dtype=np.uint8)
                if mesh.colors is not None
                else np.full((mesh.vertex_count, 3), 180, dtype=np.uint8)
            )
        offset += mesh.vertex_count
    return TriangleMesh(
        vertices=np.vstack(vertices),
        faces=np.vstack(faces),
        colors=np.vstack(colors) if has_colors else None,
    )


def sample_monotone_profile(
    control_points_rz: Sequence[Sequence[float]],
    samples_per_interval: int,
) -> np.ndarray:
    """Interpolate a radius-versus-height profile without radius overshoot."""

    points = np.asarray(control_points_rz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("profile requires at least two (radius, z) points")
    radii = points[:, 0]
    heights = points[:, 1]
    if np.any(~np.isfinite(points)) or np.any(radii < 0):
        raise ValueError("profile coordinates must be finite and radii non-negative")
    intervals = np.diff(heights)
    if np.any(intervals <= 0):
        raise ValueError("profile heights must be strictly increasing")
    slopes = np.diff(radii) / intervals
    derivatives = np.empty_like(radii)
    derivatives[0] = slopes[0]
    derivatives[-1] = slopes[-1]
    for index in range(1, len(radii) - 1):
        left = slopes[index - 1]
        right = slopes[index]
        if left == 0.0 or right == 0.0 or np.sign(left) != np.sign(right):
            derivatives[index] = 0.0
        else:
            w1 = 2.0 * intervals[index] + intervals[index - 1]
            w2 = intervals[index] + 2.0 * intervals[index - 1]
            derivatives[index] = (w1 + w2) / (w1 / left + w2 / right)

    sampled = []
    count = max(1, int(samples_per_interval))
    for index in range(len(points) - 1):
        dz = intervals[index]
        for local_index in range(count):
            t = local_index / float(count)
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            radius = (
                h00 * radii[index]
                + h10 * dz * derivatives[index]
                + h01 * radii[index + 1]
                + h11 * dz * derivatives[index + 1]
            )
            z = heights[index] + t * dz
            sampled.append((max(0.0, float(radius)), float(z)))
    sampled.append((float(radii[-1]), float(heights[-1])))
    return np.asarray(sampled, dtype=np.float64)


def revolve_profile(
    profile_rz: Sequence[Sequence[float]],
    *,
    radial_segments: int,
    cap_start: bool = False,
    cap_end: bool = False,
) -> TriangleMesh:
    """Revolve a bottom-to-top profile around +Z into an oriented mesh."""

    profile = np.asarray(profile_rz, dtype=np.float64)
    if profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 2:
        raise ValueError("profile must contain at least two (radius, z) points")
    if np.any(~np.isfinite(profile)) or np.any(profile[:, 0] < 0):
        raise ValueError("profile must be finite with non-negative radii")
    if np.any(np.diff(profile[:, 1]) <= 0):
        raise ValueError("profile heights must be strictly increasing")
    segments = int(radial_segments)
    if segments < 12:
        raise ValueError("radial_segments must be at least 12")

    vertices: list[list[float]] = []
    layers: list[list[int]] = []
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    for radius, z in profile:
        if radius <= 1e-9:
            layers.append([len(vertices)])
            vertices.append([0.0, 0.0, float(z)])
        else:
            layer = []
            for angle in angles:
                layer.append(len(vertices))
                vertices.append(
                    [float(radius * np.cos(angle)), float(radius * np.sin(angle)), float(z)]
                )
            layers.append(layer)

    faces: list[list[int]] = []
    for lower, upper in zip(layers[:-1], layers[1:]):
        if len(lower) == 1 and len(upper) == segments:
            pole = lower[0]
            for index in range(segments):
                faces.append([pole, upper[(index + 1) % segments], upper[index]])
        elif len(lower) == segments and len(upper) == 1:
            pole = upper[0]
            for index in range(segments):
                faces.append([lower[index], lower[(index + 1) % segments], pole])
        elif len(lower) == segments and len(upper) == segments:
            for index in range(segments):
                next_index = (index + 1) % segments
                a, b = lower[index], lower[next_index]
                c, d = upper[index], upper[next_index]
                faces.extend(([a, b, d], [a, d, c]))
        else:  # consecutive poles have no surface area
            continue

    if cap_start and len(layers[0]) == segments:
        center = len(vertices)
        vertices.append([0.0, 0.0, float(profile[0, 1])])
        for index in range(segments):
            faces.append([center, layers[0][(index + 1) % segments], layers[0][index]])
    if cap_end and len(layers[-1]) == segments:
        center = len(vertices)
        vertices.append([0.0, 0.0, float(profile[-1, 1])])
        for index in range(segments):
            faces.append([center, layers[-1][index], layers[-1][(index + 1) % segments]])
    return TriangleMesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32).reshape((-1, 3)),
    )


def cylinder_mesh(
    radius: float,
    height: float,
    *,
    radial_segments: int,
    z_offset: float = 0.0,
    cap_start: bool = True,
    cap_end: bool = True,
) -> TriangleMesh:
    return revolve_profile(
        [(float(radius), float(z_offset)), (float(radius), float(z_offset + height))],
        radial_segments=radial_segments,
        cap_start=cap_start,
        cap_end=cap_end,
    )


def box_mesh(
    size_xyz: Sequence[float],
    *,
    center_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    open_top: bool = False,
) -> TriangleMesh:
    size = np.asarray(size_xyz, dtype=np.float64)
    center = np.asarray(center_xyz, dtype=np.float64)
    if size.shape != (3,) or center.shape != (3,) or np.any(size <= 0):
        raise ValueError("box size and center must be three-vectors with positive size")
    half = size * 0.5
    vertices = np.asarray(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    vertices = vertices * half + center
    faces = [
        [0, 2, 1], [0, 3, 2],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ]
    if not open_top:
        faces.extend(([4, 5, 6], [4, 6, 7]))
    return TriangleMesh(
        vertices=vertices.astype(np.float32),
        faces=np.asarray(faces, dtype=np.int32),
    )


def cubic_bezier(control_points: Sequence[Sequence[float]], samples: int) -> np.ndarray:
    points = np.asarray(control_points, dtype=np.float64)
    if points.shape != (4, 3):
        raise ValueError("cubic Bezier curve requires four 3D control points")
    count = max(4, int(samples))
    t = np.linspace(0.0, 1.0, count)[:, None]
    return (
        (1.0 - t) ** 3 * points[0]
        + 3.0 * (1.0 - t) ** 2 * t * points[1]
        + 3.0 * (1.0 - t) * t**2 * points[2]
        + t**3 * points[3]
    )


def sweep_ellipse(
    path_xyz: Sequence[Sequence[float]],
    *,
    width: float,
    depth: float,
    cross_section_segments: int,
    cap_ends: bool = True,
) -> TriangleMesh:
    """Sweep an ellipse along a 3D polyline using parallel-transport frames."""

    path = np.asarray(path_xyz, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
        raise ValueError("sweep path must contain at least two 3D points")
    if width <= 0 or depth <= 0 or np.any(~np.isfinite(path)):
        raise ValueError("sweep dimensions must be positive and path finite")
    deltas = np.gradient(path, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("sweep path contains a zero-length tangent")
    tangents = deltas / lengths[:, None]
    reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(reference, tangents[0]))) > 0.95:
        reference = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    normal = np.cross(reference, tangents[0])
    normal /= np.linalg.norm(normal)
    normals = [normal]
    binormals = [np.cross(tangents[0], normal)]
    binormals[0] /= np.linalg.norm(binormals[0])
    for index in range(1, len(path)):
        projected = normals[-1] - tangents[index] * np.dot(normals[-1], tangents[index])
        if np.linalg.norm(projected) <= 1e-8:
            projected = np.cross(binormals[-1], tangents[index])
        projected /= np.linalg.norm(projected)
        binormal = np.cross(tangents[index], projected)
        binormal /= np.linalg.norm(binormal)
        normals.append(projected)
        binormals.append(binormal)
    normals_array = np.asarray(normals)
    binormals_array = np.asarray(binormals)

    segments = max(8, int(cross_section_segments))
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    vertices = []
    for center, normal_axis, binormal_axis in zip(path, normals_array, binormals_array):
        for angle in angles:
            vertices.append(
                center
                + 0.5 * width * np.cos(angle) * normal_axis
                + 0.5 * depth * np.sin(angle) * binormal_axis
            )
    faces = []
    for layer in range(len(path) - 1):
        lower_offset = layer * segments
        upper_offset = (layer + 1) * segments
        for index in range(segments):
            next_index = (index + 1) % segments
            a, b = lower_offset + index, lower_offset + next_index
            c, d = upper_offset + index, upper_offset + next_index
            faces.extend(([a, b, d], [a, d, c]))
    if cap_ends:
        start_center = len(vertices)
        vertices.append(path[0])
        end_center = len(vertices)
        vertices.append(path[-1])
        end_offset = (len(path) - 1) * segments
        for index in range(segments):
            next_index = (index + 1) % segments
            faces.append([start_center, next_index, index])
            faces.append([end_center, end_offset + index, end_offset + next_index])
    return TriangleMesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
    )


def add_spout_deformation(
    mesh: TriangleMesh,
    *,
    vessel_height: float,
    spout_depth: float,
    spout_height: float,
    angular_width_deg: float,
    direction_deg: float = 0.0,
) -> TriangleMesh:
    """Deform the upper wall into a smooth pouring spout without changing topology."""

    if spout_depth <= 0 or spout_height <= 0:
        return mesh
    vertices = mesh.vertices.astype(np.float64).copy()
    radii = np.linalg.norm(vertices[:, :2], axis=1)
    valid = radii > 1e-9
    angles = np.arctan2(vertices[:, 1], vertices[:, 0])
    direction = np.deg2rad(float(direction_deg))
    delta = (angles - direction + np.pi) % (2.0 * np.pi) - np.pi
    half_width = max(np.deg2rad(float(angular_width_deg)) * 0.5, 1e-6)
    angular_weight = np.zeros(len(vertices), dtype=np.float64)
    inside = np.abs(delta) < half_width
    angular_weight[inside] = 0.5 * (1.0 + np.cos(np.pi * delta[inside] / half_width))
    height_weight = np.clip(
        (vertices[:, 2] - (float(vessel_height) - float(spout_height)))
        / float(spout_height),
        0.0,
        1.0,
    )
    height_weight = height_weight * height_weight * (3.0 - 2.0 * height_weight)
    displacement = float(spout_depth) * angular_weight * height_weight
    vertices[valid, 0] += displacement[valid] * np.cos(angles[valid])
    vertices[valid, 1] += displacement[valid] * np.sin(angles[valid])
    return TriangleMesh(
        vertices=vertices.astype(np.float32),
        faces=mesh.faces.copy(),
        colors=mesh.colors.copy() if mesh.colors is not None else None,
    )
