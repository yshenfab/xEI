"""Small PLY reader/writer and point-cloud cleanup utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PointCloud:
    points: np.ndarray
    colors: Optional[np.ndarray] = None

    @property
    def count(self) -> int:
        return int(self.points.shape[0])

    @property
    def bbox_min(self) -> np.ndarray:
        if self.count == 0:
            return np.zeros(3, dtype=np.float32)
        return self.points.min(axis=0)

    @property
    def bbox_max(self) -> np.ndarray:
        if self.count == 0:
            return np.zeros(3, dtype=np.float32)
        return self.points.max(axis=0)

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


def _parse_header(handle) -> Tuple[str, int, List[Tuple[str, str]]]:
    first = handle.readline().decode("ascii", errors="replace").strip()
    if first != "ply":
        raise ValueError("Not a PLY file")
    fmt = None
    vertex_count = 0
    vertex_properties = []
    current_element = None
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
            current_element = parts[1]
            if current_element == "vertex":
                vertex_count = int(parts[2])
        elif line.startswith("property ") and current_element == "vertex":
            parts = line.split()
            if parts[1] == "list":
                continue
            vertex_properties.append((parts[2], parts[1]))
    if fmt is None:
        raise ValueError("PLY format line is missing")
    return fmt, vertex_count, vertex_properties


def read_ply(path: Path) -> PointCloud:
    """Read vertex positions and RGB colors from ASCII or binary little-endian PLY."""

    with path.open("rb") as handle:
        fmt, vertex_count, properties = _parse_header(handle)
        names = [name for name, _typ in properties]
        if not {"x", "y", "z"}.issubset(set(names)):
            raise ValueError("PLY vertex properties must include x, y, z")

        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                line = handle.readline().decode("ascii", errors="replace")
                if not line:
                    break
                rows.append(line.split())
            data = {}
            for column, (name, typ) in enumerate(properties):
                dtype = _PLY_STRUCT_TYPES.get(typ, ("f", np.float32))[1]
                data[name] = np.array([row[column] for row in rows], dtype=dtype)
        elif fmt == "binary_little_endian":
            dtype_fields = []
            for name, typ in properties:
                if typ not in _PLY_STRUCT_TYPES:
                    raise ValueError("Unsupported PLY property type: %s" % typ)
                dtype_fields.append((name, "<" + np.dtype(_PLY_STRUCT_TYPES[typ][1]).str[1:]))
            array = np.frombuffer(handle.read(np.dtype(dtype_fields).itemsize * vertex_count), dtype=np.dtype(dtype_fields))
            data = {name: array[name] for name, _typ in properties}
        else:
            raise ValueError("Unsupported PLY format: %s" % fmt)

    points = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float32)
    color_names = None
    for candidate in (("red", "green", "blue"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if set(candidate).issubset(data.keys()):
            color_names = candidate
            break
    colors = None
    if color_names is not None:
        colors = np.column_stack([data[color_names[0]], data[color_names[1]], data[color_names[2]]]).astype(np.uint8)
    return PointCloud(points=points, colors=colors)


def write_ply(path: Path, cloud: PointCloud, comments: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = cloud.colors
    if colors is None:
        colors = np.full((cloud.count, 3), 180, dtype=np.uint8)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        for comment in comments or []:
            handle.write("comment %s\n" % comment)
        handle.write("element vertex %d\n" % cloud.count)
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(cloud.points, colors):
            handle.write(
                "%.6f %.6f %.6f %d %d %d\n"
                % (point[0], point[1], point[2], int(color[0]), int(color[1]), int(color[2]))
            )


def summarize_cloud(cloud: PointCloud) -> dict:
    return {
        "points": cloud.count,
        "bbox_min": np.round(cloud.bbox_min, 6).tolist(),
        "bbox_max": np.round(cloud.bbox_max, 6).tolist(),
        "bbox_size": np.round(cloud.bbox_size, 6).tolist(),
        "has_color": cloud.colors is not None,
    }
