"""Build compact YOLOE visual-prompt references from reviewed modeling views."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np


REFERENCE_MANIFEST = "reference_frames/manifest.json"


def infer_assisted_session(model_dir: Path, report: dict[str, Any]) -> Path | None:
    candidates = [
        report.get("assisted_measurement", {}).get("session"),
        report.get("object_capture", {}).get("assisted_session"),
    ]
    object_json = model_dir / "object.json"
    if object_json.is_file():
        data = json.loads(object_json.read_text(encoding="utf-8"))
        candidates.append(data.get("metadata", {}).get("assisted_session"))
    for value in candidates:
        if not value:
            continue
        path = Path(str(value)).expanduser()
        if path.is_dir():
            path = path / "session.json"
        if path.is_file():
            return path.resolve()
    return None


def build_reference_frames(
    *,
    session_path: Path,
    output_dir: Path,
    object_name: str,
    overwrite: bool,
    max_dimension: int = 1280,
    margin_fraction: float = 0.08,
    preserve_context: bool = True,
) -> dict[str, Any]:
    """Crop approved object contours and write a portable reference manifest."""

    session = json.loads(session_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    references: list[dict[str, Any]] = []
    for view in session.get("views", []):
        if not view.get("approved", False):
            continue
        points = _outer_contour_points(view)
        if not points:
            continue
        source = _resolve_source_image(session_path, view)
        image = _read_image(source)
        x1, y1, x2, y2 = (
            (0, 0, image.shape[1], image.shape[0])
            if preserve_context
            else _expanded_bbox(points, image.shape[:2], margin_fraction)
        )
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError(f"empty reference crop for {source}")
        scale = min(1.0, float(max_dimension) / max(crop.shape[:2]))
        if scale < 1.0:
            crop = cv2.resize(
                crop,
                (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        px = np.asarray(points, dtype=np.float64)
        prompt_box = [
            float((px[:, 0].min() - x1) * scale),
            float((px[:, 1].min() - y1) * scale),
            float((px[:, 0].max() - x1) * scale),
            float((px[:, 1].max() - y1) * scale),
        ]
        view_id = str(view.get("id") or f"view_{len(references) + 1:02d}")
        destination = output_dir / f"{view_id}.jpg"
        if destination.exists() and not overwrite:
            raise RuntimeError(f"reference frame already exists: {destination}")
        if not cv2.imwrite(str(destination), crop, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"could not write reference frame: {destination}")
        references.append(
            {
                "view_id": view_id,
                "path": destination.name,
                "visual_prompt_bbox_xyxy": prompt_box,
                "source": str(source),
                "source_view_title": view.get("title"),
                "width": int(crop.shape[1]),
                "height": int(crop.shape[0]),
            }
        )
    if not references:
        raise ValueError(f"no approved object contours in {session_path}")
    manifest = {
        "schema_version": 1,
        "object_name": object_name,
        "prompt_source": "reviewed_modeling_keyframes",
        "preserve_modeling_context": preserve_context,
        "references": references,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"manifest": str(manifest_path), "reference_count": len(references)}


def copy_reference_frames(source_dir: Path, destination_dir: Path, overwrite: bool) -> None:
    if destination_dir.exists():
        if not overwrite:
            raise RuntimeError(f"reference frame directory already exists: {destination_dir}")
        shutil.rmtree(destination_dir)
    shutil.copytree(source_dir, destination_dir)


def _outer_contour_points(view: dict[str, Any]) -> list[list[float]]:
    for annotation in view.get("annotations", []):
        if annotation.get("role") == "object_outer" and annotation.get("points_px"):
            return annotation["points_px"]
    return []


def _resolve_source_image(session_path: Path, view: dict[str, Any]) -> Path:
    raw = Path(str(view.get("source_image", ""))).expanduser()
    candidates = [raw]
    if not raw.is_absolute():
        candidates.append(session_path.parent / raw)
    candidates.append(session_path.parents[2] / raw.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"modeling reference image not found: {raw.name}")


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    if path.suffix.lower() not in {".heic", ".heif"} or shutil.which("sips") is None:
        raise RuntimeError(f"OpenCV could not read reference image: {path}")
    with tempfile.TemporaryDirectory() as tmp:
        converted = Path(tmp) / "reference.jpg"
        subprocess.run(
            ["sips", "-s", "format", "jpeg", str(path), "--out", str(converted)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        image = cv2.imread(str(converted), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"could not convert reference image: {path}")
    return image


def _expanded_bbox(
    points: list[list[float]], image_shape: tuple[int, int], margin_fraction: float
) -> tuple[int, int, int, int]:
    px = np.asarray(points, dtype=np.float64)
    left, top = px.min(axis=0)
    right, bottom = px.max(axis=0)
    margin = margin_fraction * max(right - left, bottom - top)
    height, width = image_shape
    return (
        max(0, int(np.floor(left - margin))),
        max(0, int(np.floor(top - margin))),
        min(width, int(np.ceil(right + margin))),
        min(height, int(np.ceil(bottom + margin))),
    )
