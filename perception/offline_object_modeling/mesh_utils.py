"""PLY mesh IO and cleanup helpers for offline object modeling."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TriangleMesh:
    vertices: np.ndarray
    faces: np.ndarray
    colors: Optional[np.ndarray] = None

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])

    @property
    def bbox_min(self) -> np.ndarray:
        if self.vertex_count == 0:
            return np.zeros(3, dtype=np.float32)
        return self.vertices.min(axis=0)

    @property
    def bbox_max(self) -> np.ndarray:
        if self.vertex_count == 0:
            return np.zeros(3, dtype=np.float32)
        return self.vertices.max(axis=0)

    @property
    def bbox_size(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min


_PLY_STRUCT_TYPES = {
    "char": ("b", np.int8),
    "int8": ("b", np.int8),
    "uchar": ("B", np.uint8),
    "uint8": ("B", np.uint8),
    "short": ("h", np.int16),
    "int16": ("h", np.int16),
    "ushort": ("H", np.uint16),
    "uint16": ("H", np.uint16),
    "int": ("i", np.int32),
    "int32": ("i", np.int32),
    "uint": ("I", np.uint32),
    "uint32": ("I", np.uint32),
    "float": ("f", np.float32),
    "float32": ("f", np.float32),
    "double": ("d", np.float64),
    "float64": ("d", np.float64),
}


def _parse_header(handle) -> Tuple[str, List[Dict[str, object]]]:
    first = handle.readline().decode("ascii", errors="replace").strip()
    if first != "ply":
        raise ValueError("Not a PLY file")
    fmt = None
    elements: List[Dict[str, object]] = []
    current: Optional[Dict[str, object]] = None
    while True:
        raw = handle.readline()
        if not raw:
            raise ValueError("Unexpected end of PLY header")
        line = raw.decode("ascii", errors="replace").strip()
        if line == "end_header":
            break
        if line.startswith("format "):
            fmt = line.split()[1]
        elif line.startswith("element "):
            parts = line.split()
            current = {"name": parts[1], "count": int(parts[2]), "properties": []}
            elements.append(current)
        elif line.startswith("property ") and current is not None:
            parts = line.split()
            props = current["properties"]
            if parts[1] == "list":
                props.append(("list", parts[4], parts[2], parts[3]))
            else:
                props.append(("scalar", parts[2], parts[1], None))
    if fmt is None:
        raise ValueError("PLY format line is missing")
    return fmt, elements


def _dtype_for_properties(properties: Sequence[Tuple[str, str, str, Optional[str]]]) -> np.dtype:
    fields = []
    for kind, name, typ, _item_type in properties:
        if kind != "scalar":
            raise ValueError("Structured dtype only supports scalar properties")
        if typ not in _PLY_STRUCT_TYPES:
            raise ValueError("Unsupported PLY property type: %s" % typ)
        fields.append((name, "<" + np.dtype(_PLY_STRUCT_TYPES[typ][1]).str[1:]))
    return np.dtype(fields)


def _read_binary_scalar(handle, typ: str):
    if typ not in _PLY_STRUCT_TYPES:
        raise ValueError("Unsupported PLY property type: %s" % typ)
    code, _dtype = _PLY_STRUCT_TYPES[typ]
    return struct.unpack("<" + code, handle.read(struct.calcsize("<" + code)))[0]


def _triangulate(indices: Sequence[int]) -> List[List[int]]:
    if len(indices) < 3:
        return []
    if len(indices) == 3:
        return [list(indices)]
    return [[int(indices[0]), int(indices[i]), int(indices[i + 1])] for i in range(1, len(indices) - 1)]


def read_mesh_ply(path: Path) -> TriangleMesh:
    """Read vertices, RGB colors, and triangular faces from ASCII or binary little-endian PLY."""

    vertex_data: Dict[str, np.ndarray] = {}
    faces: List[List[int]] = []
    with path.open("rb") as handle:
        fmt, elements = _parse_header(handle)
        for element in elements:
            name = str(element["name"])
            count = int(element["count"])
            properties = element["properties"]
            if fmt == "ascii":
                if name == "vertex":
                    rows = [handle.readline().decode("ascii", errors="replace").split() for _ in range(count)]
                    for column, (_kind, prop_name, typ, _item_type) in enumerate(properties):
                        dtype = _PLY_STRUCT_TYPES.get(typ, ("f", np.float32))[1]
                        vertex_data[prop_name] = np.array([row[column] for row in rows], dtype=dtype)
                elif name == "face":
                    for _ in range(count):
                        row = handle.readline().decode("ascii", errors="replace").split()
                        cursor = 0
                        for kind, prop_name, _typ, _item_type in properties:
                            if kind == "list":
                                item_count = int(row[cursor])
                                cursor += 1
                                values = [int(v) for v in row[cursor : cursor + item_count]]
                                cursor += item_count
                                if prop_name in ("vertex_indices", "vertex_index"):
                                    faces.extend(_triangulate(values))
                            else:
                                cursor += 1
                else:
                    for _ in range(count):
                        handle.readline()
            elif fmt == "binary_little_endian":
                if name == "vertex":
                    dtype = _dtype_for_properties(properties)
                    array = np.frombuffer(handle.read(dtype.itemsize * count), dtype=dtype)
                    vertex_data.update({prop_name: array[prop_name] for _kind, prop_name, _typ, _item_type in properties})
                else:
                    for _ in range(count):
                        for kind, prop_name, typ, item_type in properties:
                            if kind == "list":
                                item_count = int(_read_binary_scalar(handle, typ))
                                values = [_read_binary_scalar(handle, item_type or "int") for _ in range(item_count)]
                                if name == "face" and prop_name in ("vertex_indices", "vertex_index"):
                                    faces.extend(_triangulate([int(v) for v in values]))
                            else:
                                _read_binary_scalar(handle, typ)
            else:
                raise ValueError("Unsupported PLY format: %s" % fmt)

    if not {"x", "y", "z"}.issubset(vertex_data.keys()):
        raise ValueError("PLY mesh vertex properties must include x, y, z")
    vertices = np.column_stack([vertex_data["x"], vertex_data["y"], vertex_data["z"]]).astype(np.float32)
    color_names = None
    for candidate in (("red", "green", "blue"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if set(candidate).issubset(vertex_data.keys()):
            color_names = candidate
            break
    colors = None
    if color_names is not None:
        colors = np.column_stack([vertex_data[color_names[0]], vertex_data[color_names[1]], vertex_data[color_names[2]]]).astype(np.uint8)
    return TriangleMesh(vertices=vertices, faces=np.array(faces, dtype=np.int32).reshape((-1, 3)), colors=colors)


def write_mesh_ply(path: Path, mesh: TriangleMesh, comments: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = mesh.colors
    if colors is None:
        colors = np.full((mesh.vertex_count, 3), 180, dtype=np.uint8)
    normals = compute_vertex_normals(mesh)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        for comment in comments or []:
            handle.write("comment %s\n" % comment)
        handle.write("element vertex %d\n" % mesh.vertex_count)
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property float nx\n")
        handle.write("property float ny\n")
        handle.write("property float nz\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write("element face %d\n" % mesh.face_count)
        handle.write("property list uchar int vertex_indices\n")
        handle.write("end_header\n")
        for vertex, normal, color in zip(mesh.vertices, normals, colors):
            handle.write(
                "%.6f %.6f %.6f %.7f %.7f %.7f %d %d %d\n"
                % (
                    vertex[0], vertex[1], vertex[2],
                    normal[0], normal[1], normal[2],
                    int(color[0]), int(color[1]), int(color[2]),
                )
            )
        for face in mesh.faces:
            handle.write("3 %d %d %d\n" % (int(face[0]), int(face[1]), int(face[2])))


def compute_vertex_normals(mesh: TriangleMesh) -> np.ndarray:
    normals = np.zeros((mesh.vertex_count, 3), dtype=np.float64)
    if mesh.face_count == 0:
        return normals.astype(np.float32)
    triangles = mesh.vertices[mesh.faces].astype(np.float64)
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    for corner in range(3):
        np.add.at(normals, mesh.faces[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals[valid] /= lengths[valid, None]
    return normals.astype(np.float32)


def _reindex_faces(mesh: TriangleMesh, face_mask: np.ndarray) -> TriangleMesh:
    kept_faces = mesh.faces[face_mask]
    if kept_faces.size == 0:
        return TriangleMesh(vertices=np.zeros((0, 3), dtype=np.float32), faces=np.zeros((0, 3), dtype=np.int32), colors=None)
    used_vertices = np.unique(kept_faces.reshape(-1))
    remap = np.full(mesh.vertex_count, -1, dtype=np.int32)
    remap[used_vertices] = np.arange(len(used_vertices), dtype=np.int32)
    vertices = mesh.vertices[used_vertices]
    colors = mesh.colors[used_vertices] if mesh.colors is not None else None
    return TriangleMesh(vertices=vertices, faces=remap[kept_faces], colors=colors)


def remove_invalid_mesh(mesh: TriangleMesh) -> TriangleMesh:
    if mesh.vertex_count == 0:
        return mesh
    valid_vertices = np.isfinite(mesh.vertices).all(axis=1)
    face_mask = valid_vertices[mesh.faces].all(axis=1) if mesh.face_count else np.zeros(0, dtype=bool)
    return _reindex_faces(mesh, face_mask)


def transform_mesh(mesh: TriangleMesh, scale: float, rotation: np.ndarray, translation: np.ndarray) -> TriangleMesh:
    vertices = (scale * mesh.vertices.astype(np.float64).dot(rotation.T) + translation).astype(np.float32)
    return TriangleMesh(vertices=vertices, faces=mesh.faces.copy(), colors=mesh.colors)


def transform_mesh_matrix(mesh: TriangleMesh, transform: np.ndarray) -> TriangleMesh:
    """Apply a homogeneous 4x4 transform without changing mesh units."""

    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("mesh transform must have shape 4x4")
    homogeneous = np.column_stack(
        [mesh.vertices.astype(np.float64), np.ones(mesh.vertex_count, dtype=np.float64)]
    )
    vertices = homogeneous.dot(matrix.T)[:, :3].astype(np.float32)
    return TriangleMesh(
        vertices=vertices,
        faces=mesh.faces.copy(),
        colors=(mesh.colors.copy() if mesh.colors is not None else None),
    )


def crop_mesh_to_bounds(
    mesh: TriangleMesh,
    bounds: Dict[str, float],
    plane_exclusion_mm: float = 0.0,
    z_abs_max_mm: Optional[float] = None,
    strict_vertices: bool = False,
    max_face_area_mm2: Optional[float] = None,
) -> TriangleMesh:
    if mesh.face_count == 0:
        return mesh
    face_vertices = mesh.vertices[mesh.faces]
    centroids = face_vertices.mean(axis=1)
    if strict_vertices:
        face_mask = (
            (face_vertices[:, :, 0] >= bounds["x_min_mm"])
            & (face_vertices[:, :, 0] <= bounds["x_max_mm"])
            & (face_vertices[:, :, 1] >= bounds["y_min_mm"])
            & (face_vertices[:, :, 1] <= bounds["y_max_mm"])
        ).all(axis=1)
    else:
        face_mask = (
            (centroids[:, 0] >= bounds["x_min_mm"])
            & (centroids[:, 0] <= bounds["x_max_mm"])
            & (centroids[:, 1] >= bounds["y_min_mm"])
            & (centroids[:, 1] <= bounds["y_max_mm"])
        )
    if plane_exclusion_mm > 0:
        if strict_vertices:
            face_mask &= ~(
                np.abs(face_vertices[:, :, 2]) <= float(plane_exclusion_mm)
            ).all(axis=1)
        else:
            face_mask &= np.abs(centroids[:, 2]) > float(plane_exclusion_mm)
    if z_abs_max_mm is not None and z_abs_max_mm > 0:
        if strict_vertices:
            face_mask &= (
                np.abs(face_vertices[:, :, 2]) <= float(z_abs_max_mm)
            ).all(axis=1)
        else:
            face_mask &= np.abs(centroids[:, 2]) <= float(z_abs_max_mm)
    if max_face_area_mm2 is not None and max_face_area_mm2 > 0:
        double_areas = np.linalg.norm(
            np.cross(
                face_vertices[:, 1] - face_vertices[:, 0],
                face_vertices[:, 2] - face_vertices[:, 0],
            ),
            axis=1,
        )
        face_mask &= (0.5 * double_areas) <= float(max_face_area_mm2)
    return _reindex_faces(mesh, face_mask)


def _mesh_component_labels(mesh: TriangleMesh) -> np.ndarray:
    """Label face components using shared mesh edges."""

    if mesh.face_count == 0:
        return np.zeros(0, dtype=np.int32)
    parent = np.arange(mesh.face_count, dtype=np.int32)

    def find(index: int) -> int:
        while int(parent[index]) != index:
            parent[index] = parent[int(parent[index])]
            index = int(parent[index])
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    edge_owner: Dict[Tuple[int, int], int] = {}
    for face_index, face in enumerate(mesh.faces):
        for left, right in (
            (int(face[0]), int(face[1])),
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
        ):
            edge = (left, right) if left < right else (right, left)
            owner = edge_owner.get(edge)
            if owner is None:
                edge_owner[edge] = face_index
            else:
                union(face_index, owner)
    roots = np.asarray([find(index) for index in range(mesh.face_count)])
    _unique, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)


def largest_connected_component(mesh: TriangleMesh) -> TriangleMesh:
    labels = _mesh_component_labels(mesh)
    if labels.size == 0:
        return mesh
    counts = np.bincount(labels)
    return _reindex_faces(mesh, labels == int(np.argmax(counts)))


def mesh_quality_summary(mesh: TriangleMesh) -> dict:
    if mesh.face_count == 0:
        summary = summarize_mesh(mesh)
        summary.update(
            {
                "connected_components": 0,
                "largest_component_face_ratio": 0.0,
                "boundary_edges": 0,
                "nonmanifold_edges": 0,
                "degenerate_faces": 0,
                "surface_area_mm2": 0.0,
            }
        )
        return summary
    face_vertices = mesh.vertices[mesh.faces].astype(np.float64)
    double_areas = np.linalg.norm(
        np.cross(
            face_vertices[:, 1] - face_vertices[:, 0],
            face_vertices[:, 2] - face_vertices[:, 0],
        ),
        axis=1,
    )
    labels = _mesh_component_labels(mesh)
    component_counts = np.bincount(labels)
    edge_counts: Dict[Tuple[int, int], int] = {}
    for face in mesh.faces:
        for left, right in (
            (int(face[0]), int(face[1])),
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
        ):
            edge = (left, right) if left < right else (right, left)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    summary = summarize_mesh(mesh)
    summary.update(
        {
            "connected_components": int(len(component_counts)),
            "component_face_counts": sorted(
                [int(value) for value in component_counts], reverse=True
            ),
            "largest_component_face_ratio": float(
                np.max(component_counts) / float(mesh.face_count)
            ),
            "boundary_edges": int(sum(value == 1 for value in edge_counts.values())),
            "nonmanifold_edges": int(sum(value > 2 for value in edge_counts.values())),
            "degenerate_faces": int(np.sum(double_areas <= 1e-8)),
            "surface_area_mm2": float(0.5 * np.sum(double_areas)),
        }
    )
    return summary


def _clean_mesh_topology(mesh: TriangleMesh) -> Tuple[TriangleMesh, dict]:
    """Remove invalid, degenerate, and duplicate faces, then drop unused vertices."""

    before_faces = mesh.face_count
    mesh = remove_invalid_mesh(mesh)
    if mesh.face_count == 0:
        return mesh, {
            "invalid_or_degenerate_faces_removed": int(before_faces),
            "duplicate_faces_removed": 0,
        }
    triangles = mesh.vertices[mesh.faces].astype(np.float64)
    double_areas = np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        ),
        axis=1,
    )
    valid = double_areas > 1e-8
    valid_faces = mesh.faces[valid]
    canonical = np.sort(valid_faces, axis=1)
    _unique, unique_indices = np.unique(canonical, axis=0, return_index=True)
    unique_mask = np.zeros(len(valid_faces), dtype=bool)
    unique_mask[np.sort(unique_indices)] = True
    face_mask = np.zeros(mesh.face_count, dtype=bool)
    valid_indices = np.flatnonzero(valid)
    face_mask[valid_indices[unique_mask]] = True
    cleaned = _reindex_faces(mesh, face_mask)
    return cleaned, {
        "invalid_or_degenerate_faces_removed": int(np.sum(~valid) + before_faces - mesh.face_count),
        "duplicate_faces_removed": int(len(valid_faces) - np.sum(unique_mask)),
    }


def orient_mesh_faces_consistently(mesh: TriangleMesh) -> Tuple[TriangleMesh, dict]:
    """Propagate consistent winding across manifold face adjacencies."""

    if mesh.face_count == 0:
        return mesh, {"faces_flipped": 0, "components_oriented": 0}
    faces = mesh.faces.copy()
    edge_uses: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for face_index, face in enumerate(faces):
        for left, right in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            left_i, right_i = int(left), int(right)
            key = (left_i, right_i) if left_i < right_i else (right_i, left_i)
            direction = 1 if (left_i, right_i) == key else -1
            edge_uses.setdefault(key, []).append((face_index, direction))
    adjacency: Dict[int, List[Tuple[int, bool]]] = {}
    for uses in edge_uses.values():
        if len(uses) != 2:
            continue
        (left_face, left_direction), (right_face, right_direction) = uses
        same_orientation = left_direction == right_direction
        adjacency.setdefault(left_face, []).append((right_face, same_orientation))
        adjacency.setdefault(right_face, []).append((left_face, same_orientation))
    flip_state = np.full(mesh.face_count, -1, dtype=np.int8)
    component_count = 0
    for root in range(mesh.face_count):
        if flip_state[root] >= 0:
            continue
        component_count += 1
        flip_state[root] = 0
        queue = [root]
        while queue:
            current = queue.pop()
            for neighbor, same_orientation in adjacency.get(current, []):
                required = int(flip_state[current]) ^ int(same_orientation)
                if flip_state[neighbor] < 0:
                    flip_state[neighbor] = required
                    queue.append(neighbor)
    faces[flip_state == 1] = faces[flip_state == 1][:, [0, 2, 1]]
    oriented = TriangleMesh(
        vertices=mesh.vertices.copy(),
        faces=faces,
        colors=(mesh.colors.copy() if mesh.colors is not None else None),
    )
    signed_volume = 0.0
    if oriented.face_count:
        triangles = oriented.vertices[oriented.faces].astype(np.float64)
        signed_volume = float(
            np.sum(
                np.einsum(
                    "ij,ij->i",
                    triangles[:, 0],
                    np.cross(triangles[:, 1], triangles[:, 2]),
                )
            )
            / 6.0
        )
    globally_flipped = signed_volume < 0.0
    if globally_flipped:
        oriented.faces = oriented.faces[:, [0, 2, 1]]
    return oriented, {
        "faces_flipped": int(np.sum(flip_state == 1)),
        "components_oriented": int(component_count),
        "global_volume_flip": bool(globally_flipped),
        "signed_volume_mm3_before_global_flip": signed_volume,
    }


def _boundary_loops(mesh: TriangleMesh) -> Tuple[List[List[int]], int]:
    """Return simple closed boundary loops and the number of unresolved edges."""

    edge_counts: Dict[Tuple[int, int], int] = {}
    for face in mesh.faces:
        for left, right in (
            (int(face[0]), int(face[1])),
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
        ):
            edge = (left, right) if left < right else (right, left)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    boundary_edges = {edge for edge, count in edge_counts.items() if count == 1}
    adjacency: Dict[int, List[int]] = {}
    for left, right in boundary_edges:
        adjacency.setdefault(left, []).append(right)
        adjacency.setdefault(right, []).append(left)

    unused = set(boundary_edges)
    loops: List[List[int]] = []
    unresolved_edges = 0
    while unused:
        first_edge = min(unused)
        start, current = first_edge
        loop = [start]
        previous = start
        unused.remove(first_edge)
        closed = False
        for _ in range(len(boundary_edges) + 1):
            loop.append(current)
            candidates = [
                vertex
                for vertex in adjacency.get(current, [])
                if vertex != previous
                and ((current, vertex) if current < vertex else (vertex, current)) in unused
            ]
            if current == start:
                closed = True
                break
            if not candidates:
                closing = (current, start) if current < start else (start, current)
                if closing in unused:
                    unused.remove(closing)
                    closed = True
                break
            next_vertex = min(candidates)
            edge = (
                (current, next_vertex)
                if current < next_vertex
                else (next_vertex, current)
            )
            unused.remove(edge)
            previous, current = current, next_vertex
        if closed:
            if loop[-1] == loop[0]:
                loop.pop()
            if len(loop) >= 3 and all(len(adjacency.get(vertex, [])) == 2 for vertex in loop):
                loops.append(loop)
            else:
                unresolved_edges += len(loop)
        else:
            unresolved_edges += max(len(loop) - 1, 1)
    return loops, unresolved_edges


def _signed_area_2d(points: np.ndarray) -> float:
    return float(
        0.5
        * np.sum(
            points[:, 0] * np.roll(points[:, 1], -1)
            - np.roll(points[:, 0], -1) * points[:, 1]
        )
    )


def _polygon_centroid_2d(points: np.ndarray) -> np.ndarray:
    area = _signed_area_2d(points)
    if abs(area) <= 1e-10:
        return points.mean(axis=0)
    cross = (
        points[:, 0] * np.roll(points[:, 1], -1)
        - np.roll(points[:, 0], -1) * points[:, 1]
    )
    return np.array(
        [
            np.sum((points[:, 0] + np.roll(points[:, 0], -1)) * cross),
            np.sum((points[:, 1] + np.roll(points[:, 1], -1)) * cross),
        ],
        dtype=np.float64,
    ) / (6.0 * area)


def _cross_2d(left: np.ndarray, right: np.ndarray) -> float:
    return float(left[0] * right[1] - left[1] * right[0])


def _point_in_triangle_2d(point: np.ndarray, triangle: np.ndarray, epsilon: float) -> bool:
    a, b, c = triangle
    cross0 = _cross_2d(b - a, point - a)
    cross1 = _cross_2d(c - b, point - b)
    cross2 = _cross_2d(a - c, point - c)
    return bool(cross0 >= -epsilon and cross1 >= -epsilon and cross2 >= -epsilon)


def _triangulate_polygon_2d(loop: Sequence[int], points: np.ndarray) -> List[List[int]]:
    """Deterministic ear-clipping triangulation for a simple projected loop."""

    if len(loop) < 3:
        return []
    order = list(range(len(loop)))
    if _signed_area_2d(points) < 0.0:
        order.reverse()
    scale = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1.0)
    epsilon = 1e-10 * scale * scale
    triangles: List[List[int]] = []
    guard = 0
    while len(order) > 3 and guard < len(loop) * len(loop):
        guard += 1
        ear_found = False
        for cursor in range(len(order)):
            previous = order[(cursor - 1) % len(order)]
            current = order[cursor]
            following = order[(cursor + 1) % len(order)]
            triangle = points[[previous, current, following]]
            if _cross_2d(triangle[1] - triangle[0], triangle[2] - triangle[1]) <= epsilon:
                continue
            if any(
                _point_in_triangle_2d(points[index], triangle, epsilon)
                for index in order
                if index not in {previous, current, following}
            ):
                continue
            triangles.append([int(loop[previous]), int(loop[current]), int(loop[following])])
            order.pop(cursor)
            ear_found = True
            break
        if not ear_found:
            return []
    if len(order) == 3:
        triangle = points[order]
        if abs(_cross_2d(triangle[1] - triangle[0], triangle[2] - triangle[0])) > epsilon:
            triangles.append([int(loop[index]) for index in order])
    return triangles


def repair_mat_base_holes(
    mesh: TriangleMesh,
    *,
    mat_plane_z_mm: float = 0.0,
    plane_exclusion_mm: float = 2.0,
    maximum_base_distance_mm: float = 12.0,
) -> Tuple[TriangleMesh, dict]:
    """Conservatively cap only simple, planar boundary loops next to the mat.

    Object Capture's aligned object normally lies on one side of ``z=0``.
    Openings away from that calibrated plane are reported and preserved.
    """

    cleaned, cleanup = _clean_mesh_topology(mesh)
    loops, unresolved_edges = _boundary_loops(cleaned)
    if cleaned.vertex_count == 0:
        return cleaned, {
            "status": "empty_mesh",
            "cleanup": cleanup,
            "boundary_loops": [],
            "unresolved_boundary_edges": int(unresolved_edges),
            "filled_loop_count": 0,
        }

    signed_offsets = cleaned.vertices[:, 2].astype(np.float64) - float(mat_plane_z_mm)
    nonzero_offsets = signed_offsets[np.abs(signed_offsets) > 1e-6]
    object_side_sign = -1 if len(nonzero_offsets) == 0 else int(np.sign(np.median(nonzero_offsets)))
    object_height_mm = float(np.ptp(cleaned.vertices[:, 2]))
    base_distance_threshold_mm = min(
        float(maximum_base_distance_mm),
        max(float(plane_exclusion_mm) + 2.0, 0.005 * object_height_mm, 2.0),
    )
    planarity_threshold_mm = max(1.5, 0.25 * base_distance_threshold_mm)

    added_faces: List[List[int]] = []
    loop_reports: List[dict[str, Any]] = []
    for loop_index, loop in enumerate(loops):
        vertices = cleaned.vertices[np.asarray(loop, dtype=np.int32)].astype(np.float64)
        projected = vertices[:, :2]
        segment_lengths = np.linalg.norm(vertices - np.roll(vertices, -1, axis=0), axis=1)
        offsets = vertices[:, 2] - float(mat_plane_z_mm)
        near_plane_ratio = float(np.mean(np.abs(offsets) <= base_distance_threshold_mm))
        on_object_side_ratio = float(np.mean(offsets * object_side_sign >= -1.0))
        plane_z = float(np.mean(vertices[:, 2]))
        planarity_rmse_mm = float(np.sqrt(np.mean((vertices[:, 2] - plane_z) ** 2)))
        signed_area = _signed_area_2d(projected)
        centroid_xy = _polygon_centroid_2d(projected)
        classification = "semantic_or_unknown_opening"
        action = "preserved"
        reason = "boundary_is_not_confidently_on_the_calibrated_mat_plane"
        triangles: List[List[int]] = []
        is_base = (
            near_plane_ratio >= 0.9
            and on_object_side_ratio >= 0.9
            and planarity_rmse_mm <= planarity_threshold_mm
            and abs(signed_area) > 1e-6
        )
        if is_base:
            cap_loop = list(loop)
            desired_normal_z = -float(object_side_sign)
            if np.sign(signed_area) != np.sign(desired_normal_z):
                cap_loop.reverse()
                projected = projected[::-1]
            triangles = _triangulate_polygon_2d(cap_loop, projected)
            if len(triangles) == len(loop) - 2:
                added_faces.extend(triangles)
                classification = "base_missing_surface"
                action = "filled"
                reason = "simple_planar_loop_adjacent_to_calibrated_mat_plane"
            else:
                classification = "base_candidate_unresolved"
                reason = "constrained_triangulation_failed"
        loop_reports.append(
            {
                "id": int(loop_index),
                "edge_count": int(len(loop)),
                "perimeter_mm": float(np.sum(segment_lengths)),
                "projected_area_mm2": float(abs(signed_area)),
                "distance_to_mat_min_mm": float(np.min(np.abs(offsets))),
                "distance_to_mat_max_mm": float(np.max(np.abs(offsets))),
                "near_mat_vertex_ratio": near_plane_ratio,
                "planarity_rmse_mm": planarity_rmse_mm,
                "center_mesh_mm": [float(centroid_xy[0]), float(centroid_xy[1]), plane_z],
                "classification": classification,
                "action": action,
                "reason": reason,
                "faces_added": int(len(triangles)),
            }
        )

    repaired = cleaned
    local_remesh_report = {
        "method": "quality_triggered_cap_centroid_split",
        "triangles_split": 0,
        "vertices_added": 0,
    }
    if added_faces:
        base_edges = np.vstack(
            [
                cleaned.faces[:, [0, 1]],
                cleaned.faces[:, [1, 2]],
                cleaned.faces[:, [2, 0]],
            ]
        )
        base_edge_lengths = np.linalg.norm(
            cleaned.vertices[base_edges[:, 0]].astype(np.float64)
            - cleaned.vertices[base_edges[:, 1]].astype(np.float64),
            axis=1,
        )
        median_edge_mm = float(np.median(base_edge_lengths[base_edge_lengths > 1e-9]))
        maximum_edge_mm = max(4.0 * median_edge_mm, 4.0)
        vertices = cleaned.vertices.tolist()
        colors = cleaned.colors.tolist() if cleaned.colors is not None else None
        refined_added_faces: List[List[int]] = []
        for face in added_faces:
            triangle = cleaned.vertices[np.asarray(face, dtype=np.int32)].astype(np.float64)
            lengths = np.array(
                [
                    np.linalg.norm(triangle[1] - triangle[0]),
                    np.linalg.norm(triangle[2] - triangle[1]),
                    np.linalg.norm(triangle[0] - triangle[2]),
                ],
                dtype=np.float64,
            )
            area2 = float(
                np.linalg.norm(
                    np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                )
            )
            altitude = area2 / max(float(np.max(lengths)), 1e-9)
            aspect = float(np.max(lengths) / max(altitude, 1e-9))
            if float(np.max(lengths)) > maximum_edge_mm or aspect > 10.0:
                centroid_index = len(vertices)
                vertices.append(triangle.mean(axis=0).tolist())
                if colors is not None:
                    colors.append(
                        np.rint(cleaned.colors[np.asarray(face)].mean(axis=0)).astype(np.uint8).tolist()
                    )
                refined_added_faces.extend(
                    [
                        [face[0], face[1], centroid_index],
                        [face[1], face[2], centroid_index],
                        [face[2], face[0], centroid_index],
                    ]
                )
                local_remesh_report["triangles_split"] += 1
                local_remesh_report["vertices_added"] += 1
            else:
                refined_added_faces.append(face)
        local_remesh_report["median_source_edge_mm"] = median_edge_mm
        local_remesh_report["maximum_cap_edge_mm"] = maximum_edge_mm
        repaired = TriangleMesh(
            vertices=np.asarray(vertices, dtype=np.float32),
            faces=np.vstack([cleaned.faces, np.asarray(refined_added_faces, dtype=np.int32)]),
            colors=(np.asarray(colors, dtype=np.uint8) if colors is not None else None),
        )
        repaired, second_cleanup = _clean_mesh_topology(repaired)
        cleanup = {
            key: int(cleanup.get(key, 0)) + int(second_cleanup.get(key, 0))
            for key in set(cleanup) | set(second_cleanup)
        }

    repaired, orientation_report = orient_mesh_faces_consistently(repaired)
    after_loops, after_unresolved = _boundary_loops(repaired)
    return repaired, {
        "status": "complete",
        "mat_plane_z_mm": float(mat_plane_z_mm),
        "object_side_sign": int(object_side_sign),
        "base_distance_threshold_mm": float(base_distance_threshold_mm),
        "planarity_threshold_mm": float(planarity_threshold_mm),
        "cleanup": cleanup,
        "boundary_loops": loop_reports,
        "unresolved_boundary_edges": int(unresolved_edges),
        "filled_loop_count": int(sum(item["action"] == "filled" for item in loop_reports)),
        "preserved_loop_count": int(sum(item["action"] == "preserved" for item in loop_reports)),
        "faces_added": int(len(added_faces)),
        "local_remesh": local_remesh_report,
        "orientation": orientation_report,
        "remaining_boundary_loop_count": int(len(after_loops)),
        "remaining_unresolved_boundary_edges": int(after_unresolved),
        "smoothing": {
            "method": "none",
            "iterations": 0,
            "reason": "planar constrained cap introduces no new seam vertices; global smoothing would alter measured geometry",
        },
    }


def foundationpose_frame_from_mat(
    mesh: TriangleMesh,
    repair_report: Optional[dict] = None,
    *,
    mat_plane_z_mm: float = 0.0,
) -> dict:
    """Create a deterministic right-handed, millimetre object frame.

    The origin is the repaired base-loop centre when available. +Z points away
    from the mat and +X follows mat +X. A negative-side reconstruction uses a
    180-degree X rotation, rather than a handedness-changing axis reflection.
    """

    if mesh.vertex_count == 0:
        raise ValueError("cannot establish an object frame for an empty mesh")
    loop_reports = (repair_report or {}).get("boundary_loops", [])
    filled = [item for item in loop_reports if item.get("action") == "filled"]
    if filled:
        primary = max(filled, key=lambda item: float(item.get("projected_area_mm2", 0.0)))
        origin = np.asarray(primary["center_mesh_mm"], dtype=np.float64)
        origin_source = "largest_repaired_base_loop_center"
    else:
        bbox_min = mesh.bbox_min.astype(np.float64)
        bbox_max = mesh.bbox_max.astype(np.float64)
        signed_offsets = mesh.vertices[:, 2].astype(np.float64) - float(mat_plane_z_mm)
        object_side_sign = -1 if float(np.median(signed_offsets)) < 0.0 else 1
        plane_facing_z = bbox_max[2] if object_side_sign < 0 else bbox_min[2]
        origin = np.array(
            [0.5 * (bbox_min[0] + bbox_max[0]), 0.5 * (bbox_min[1] + bbox_max[1]), plane_facing_z],
            dtype=np.float64,
        )
        origin_source = "plane_facing_bbox_center_fallback"

    object_side_sign = int((repair_report or {}).get("object_side_sign", 0))
    if object_side_sign == 0:
        object_side_sign = -1 if float(np.median(mesh.vertices[:, 2] - mat_plane_z_mm)) < 0.0 else 1
    rotation = (
        np.diag([1.0, -1.0, -1.0])
        if object_side_sign < 0
        else np.eye(3, dtype=np.float64)
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation.dot(origin)
    inverse = np.linalg.inv(transform)
    return {
        "schema_version": 1,
        "mesh_units": "millimetres",
        "foundationpose_internal_units": "millimetres",
        "mesh_frame": "modeling_mat",
        "foundationpose_frame": "object_canonical",
        "origin_source": origin_source,
        "origin_in_mesh_mm": origin.tolist(),
        "axis_convention": {
            "+x": "modeling mat +X",
            "+z": "away from modeling mat",
            "handedness": "right",
        },
        "T_foundationpose_from_mesh": transform.tolist(),
        "T_mesh_from_foundationpose": inverse.tolist(),
    }


def sample_mesh_surface(
    mesh: TriangleMesh,
    count: int,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Area-weighted deterministic mesh sampling for registration."""

    if mesh.face_count == 0 or count <= 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
    triangles = mesh.vertices[mesh.faces].astype(np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_areas = np.linalg.norm(cross, axis=1)
    valid = double_areas > 1e-12
    if not np.any(valid):
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
    triangles = triangles[valid]
    cross = cross[valid]
    double_areas = double_areas[valid]
    probabilities = double_areas / np.sum(double_areas)
    rng = np.random.default_rng(seed)
    face_indices = rng.choice(len(triangles), size=int(count), p=probabilities)
    chosen = triangles[face_indices]
    random_uv = rng.random((int(count), 2))
    reflect = np.sum(random_uv, axis=1) > 1.0
    random_uv[reflect] = 1.0 - random_uv[reflect]
    points = (
        chosen[:, 0]
        + random_uv[:, :1] * (chosen[:, 1] - chosen[:, 0])
        + random_uv[:, 1:] * (chosen[:, 2] - chosen[:, 0])
    )
    face_normals = cross / double_areas[:, None]
    normals = face_normals[face_indices]
    return points.astype(np.float32), normals.astype(np.float32)


def write_points_normals_ply(
    path: Path,
    points: np.ndarray,
    normals: np.ndarray,
    comments: Optional[Sequence[str]] = None,
) -> None:
    if points.shape != normals.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Registration points and normals must both have shape (N, 3)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        for comment in comments or []:
            handle.write("comment %s\n" % comment)
        handle.write("element vertex %d\n" % len(points))
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property float nx\nproperty float ny\nproperty float nz\n")
        handle.write("end_header\n")
        for point, normal in zip(points, normals):
            handle.write(
                "%.6f %.6f %.6f %.7f %.7f %.7f\n"
                % (*point, *normal)
            )


def summarize_mesh(mesh: TriangleMesh) -> dict:
    return {
        "vertices": mesh.vertex_count,
        "faces": mesh.face_count,
        "bbox_min": np.round(mesh.bbox_min, 6).tolist(),
        "bbox_max": np.round(mesh.bbox_max, 6).tolist(),
        "bbox_size": np.round(mesh.bbox_size, 6).tolist(),
        "has_color": mesh.colors is not None,
    }
