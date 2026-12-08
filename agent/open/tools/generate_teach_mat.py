#!/usr/bin/env python3
"""Generate a printable A4 teaching-position mat with AprilTag references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


MAT_SPECS = {
    "A4": {
        "width_mm": 297.0,
        "height_mm": 210.0,
        "tag_size_mm": 30.0,
        "tag_pad_mm": 42.0,
        "tag_margin_mm": 11.0,
        "work_area_mm": [150.0, 100.0],
        "scale_bar_mm": 100.0,
    }
}

THEMES = {
    "light": {
        "background": "#fbfbf7",
        "grid_minor": "#e2e2dc",
        "grid_major": "#c7c7bf",
        "line": "#202020",
        "muted_line": "#676767",
        "text": "#1f1f1f",
        "red": "#b7342c",
        "green": "#24723a",
        "blue": "#245d8f",
        "work_fill": "#f2f2ec",
        "work_edge": "#444444",
    }
}


def _require_generation_deps() -> None:
    global cv2, np, plt, Circle, FancyArrowPatch, Rectangle
    try:
        import cv2  # type: ignore
        import matplotlib  # type: ignore
        import numpy as np  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Teaching-mat generation requires opencv-contrib-python, "
            "matplotlib, and numpy. Install them with: "
            "python3 -m pip install opencv-contrib-python matplotlib numpy"
        ) from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "Teaching-mat generation requires OpenCV with cv2.aruco. "
            "Install opencv-contrib-python rather than opencv-python."
        )


def _dictionary_for_family(family: str):
    normalized = family.lower().replace("_", "")
    candidates = []
    if normalized in ("tag36h11", "apriltag36h11"):
        candidates = ["DICT_APRILTAG_36h11", "DICT_APRILTAG_36H11"]
    else:
        raise ValueError("Unsupported AprilTag family: %s" % family)
    for candidate in candidates:
        if hasattr(cv2.aruco, candidate):
            return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, candidate))
    raise RuntimeError("OpenCV does not provide an AprilTag dictionary for %s" % family)


def _marker_image(tag_id: int, family: str, pixels: int = 1200) -> np.ndarray:
    dictionary = _dictionary_for_family(family)
    return cv2.aruco.generateImageMarker(dictionary, tag_id, pixels, borderBits=1)


def _tag_positions(spec: Dict[str, float], tag_ids: Sequence[int]) -> List[Dict[str, float]]:
    width = float(spec["width_mm"])
    height = float(spec["height_mm"])
    pad = float(spec["tag_pad_mm"])
    margin = float(spec["tag_margin_mm"])
    names = ["top_left", "top_right", "bottom_right", "bottom_left"]
    pads = [
        (margin, margin),
        (width - margin - pad, margin),
        (width - margin - pad, height - margin - pad),
        (margin, height - margin - pad),
    ]
    return [{"id": int(tag_id), "name": name, "pad_x": x, "pad_y": y} for tag_id, name, (x, y) in zip(tag_ids, names, pads)]


def _draw_grid(ax, width: float, height: float, theme: Dict[str, str]) -> None:
    for step, color, line_width in ((5, theme["grid_minor"], 0.25), (10, theme["grid_minor"], 0.45), (50, theme["grid_major"], 0.75)):
        xs = np.arange(0, width + 0.01, step)
        ys = np.arange(0, height + 0.01, step)
        for x in xs:
            ax.plot([x, x], [0, height], color=color, linewidth=line_width, zorder=1)
        for y in ys:
            ax.plot([0, width], [y, y], color=color, linewidth=line_width, zorder=1)


def _draw_tags(ax, spec: Dict[str, float], theme: Dict[str, str], tag_ids: Sequence[int], family: str) -> List[Dict[str, float]]:
    tag_size = float(spec["tag_size_mm"])
    pad = float(spec["tag_pad_mm"])
    tag_margin = (pad - tag_size) / 2.0
    records = []
    for pos in _tag_positions(spec, tag_ids):
        px = float(pos["pad_x"])
        py = float(pos["pad_y"])
        tx = px + tag_margin
        ty = py + tag_margin
        tag_id = int(pos["id"])
        ax.add_patch(Rectangle((px, py), pad, pad, facecolor="white", edgecolor=theme["line"], linewidth=0.8, zorder=8))
        ax.imshow(
            _marker_image(tag_id, family),
            cmap="gray",
            interpolation="nearest",
            extent=(tx, tx + tag_size, ty + tag_size, ty),
            zorder=10,
        )
        label_y = py + pad + 4 if py < float(spec["height_mm"]) / 2 else py - 4
        va = "top" if py < float(spec["height_mm"]) / 2 else "bottom"
        ax.text(px + pad / 2, label_y, "%s ID %d" % (family, tag_id), color=theme["text"], ha="center", va=va, fontsize=6, zorder=12)
        records.append(
            {
                "id": tag_id,
                "name": pos["name"],
                "family": family,
                "marker_x_mm": tx,
                "marker_y_mm": ty,
                "marker_size_mm": tag_size,
                "center_x_mm": tx + tag_size / 2.0,
                "center_y_mm": ty + tag_size / 2.0,
                "center_x_from_origin_mm": tx + tag_size / 2.0 - float(spec["width_mm"]) / 2.0,
                "center_y_from_origin_mm": float(spec["height_mm"]) / 2.0 - (ty + tag_size / 2.0),
            }
        )
    return records


def _draw_center_guides(ax, spec: Dict[str, float], theme: Dict[str, str]) -> Dict[str, float]:
    width = float(spec["width_mm"])
    height = float(spec["height_mm"])
    cx = width / 2.0
    cy = height / 2.0
    work_w, work_h = spec["work_area_mm"]
    x0 = cx - work_w / 2.0
    y0 = cy - work_h / 2.0

    ax.add_patch(
        Rectangle(
            (x0, y0),
            work_w,
            work_h,
            facecolor=theme["work_fill"],
            edgecolor=theme["work_edge"],
            linewidth=1.0,
            linestyle=(0, (5, 4)),
            zorder=4,
        )
    )
    ax.add_patch(Circle((cx, cy), 4.0, facecolor="white", edgecolor=theme["line"], linewidth=1.0, zorder=6))
    ax.plot([cx - 18, cx + 18], [cy, cy], color=theme["line"], linewidth=0.9, zorder=6)
    ax.plot([cx, cx], [cy - 18, cy + 18], color=theme["line"], linewidth=0.9, zorder=6)
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + 55, cy), arrowstyle="-|>", mutation_scale=12, linewidth=1.6, color=theme["red"], zorder=7))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx, cy - 45), arrowstyle="-|>", mutation_scale=12, linewidth=1.6, color=theme["green"], zorder=7))
    ax.text(cx + 59, cy + 3, "+X", color=theme["red"], ha="left", va="center", fontsize=11, weight="bold", zorder=7)
    ax.text(cx + 4, cy - 49, "+Y / FRONT", color=theme["green"], ha="left", va="center", fontsize=9, weight="bold", zorder=7)
    ax.text(cx, cy + 13, "OBJECT CENTER", color=theme["text"], ha="center", va="bottom", fontsize=8, weight="bold", zorder=7)
    ax.text(cx, cy + 24, "align object center and yaw to +Y", color=theme["muted_line"], ha="center", va="bottom", fontsize=6.5, zorder=7)
    return {"x_mm": x0, "y_mm": y0, "width_mm": work_w, "height_mm": work_h}


def _draw_ruler(ax, spec: Dict[str, float], theme: Dict[str, str]) -> None:
    width = float(spec["width_mm"])
    height = float(spec["height_mm"])
    scale = float(spec["scale_bar_mm"])
    x0 = width / 2.0 - scale / 2.0
    y0 = height - 13.5
    ax.plot([x0, x0 + scale], [y0, y0], color=theme["line"], linewidth=1.1, zorder=7)
    for i in range(int(scale // 10) + 1):
        x = x0 + i * 10
        tick = 5 if i % 5 == 0 else 3
        ax.plot([x, x], [y0 - tick / 2.0, y0 + tick / 2.0], color=theme["line"], linewidth=0.9, zorder=7)
    ax.text(
        width / 2.0,
        y0 - 5.5,
        "%d mm print check - print at 100%% scale" % int(scale),
        color=theme["text"],
        ha="center",
        va="bottom",
        fontsize=7,
        zorder=7,
    )


def generate(
    output_dir: Path,
    size: str = "A4",
    theme_name: str = "light",
    family: str = "tag36h11",
    tag_ids: Sequence[int] = (0, 1, 2, 3),
) -> Dict[str, str]:
    _require_generation_deps()
    if len(tag_ids) != 4:
        raise ValueError("Exactly four tag ids are required")
    spec = dict(MAT_SPECS[size])
    theme = THEMES[theme_name]
    width = float(spec["width_mm"])
    height = float(spec["height_mm"])
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "teaching_mat_%s_%s" % (size.lower(), theme_name)

    fig = plt.figure(figsize=(width / 25.4, height / 25.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), width, height, facecolor=theme["background"], edgecolor="none", zorder=0))
    _draw_grid(ax, width, height, theme)
    object_area = _draw_center_guides(ax, spec, theme)
    tag_records = _draw_tags(ax, spec, theme, tag_ids, family)
    ax.add_patch(Rectangle((5, 5), width - 10, height - 10, fill=False, edgecolor=theme["line"], linewidth=0.9, zorder=9))
    ax.text(width / 2.0, 8.0, "Robot teaching positioning mat - %s landscape" % size, color=theme["text"], ha="center", va="top", fontsize=8, zorder=12)
    ax.text(width / 2.0, height - 8.0, "Origin: object center. +X right, +Y front/up on sheet. Tag marker size: %.0f mm." % spec["tag_size_mm"], color=theme["text"], ha="center", va="bottom", fontsize=6.5, zorder=12)
    _draw_ruler(ax, spec, theme)

    pdf_path = output_dir / ("%s.pdf" % stem)
    svg_path = output_dir / ("%s.svg" % stem)
    png_path = output_dir / ("%s_preview.png" % stem)
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(svg_path, format="svg", dpi=300)
    fig.savefig(png_path, format="png", dpi=180)
    plt.close(fig)

    manifest = {
        "file_stem": stem,
        "page_size": size,
        "theme": theme_name,
        "width_mm": width,
        "height_mm": height,
        "coordinate_origin": "object_center_at_page_center",
        "coordinate_frame": {
            "origin": "page_center",
            "x_positive": "right_on_sheet",
            "y_positive": "toward_top_of_sheet",
            "z_positive": "out_of_sheet",
            "page_coordinates": "millimeters_from_top_left_corner",
        },
        "object_area": object_area,
        "object_center": {
            "page_x_mm": width / 2.0,
            "page_y_mm": height / 2.0,
            "x_from_origin_mm": 0.0,
            "y_from_origin_mm": 0.0,
        },
        "tags": tag_records,
        "print_instructions": [
            "Print at 100 percent scale.",
            "Disable fit-to-page scaling.",
            "Verify the printed scale bar is exactly 100 mm.",
            "Keep the four AprilTags visible to the camera during teaching.",
            "Place the object center on the origin and align its teaching yaw with +Y / FRONT.",
        ],
        "teaching_pose_note": (
            "When the object center is aligned to the origin, the teach-time object x/y/yaw can be "
            "derived from this mat frame. Object-specific z and origin convention still come from the object profile."
        ),
    }
    manifest_path = output_dir / ("%s_manifest.json" % stem)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "svg": str(svg_path), "preview": str(png_path), "manifest": str(manifest_path)}


def _parse_tag_ids(values: Iterable[str]) -> List[int]:
    tag_ids = [int(value) for value in values]
    if len(tag_ids) != 4:
        raise argparse.ArgumentTypeError("Provide exactly four tag IDs")
    return tag_ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a printable teaching positioning mat.")
    parser.add_argument("--output-dir", default="output/pdf", help="Directory for PDF, SVG, PNG preview, and manifest outputs.")
    parser.add_argument("--page-size", default="A4", choices=sorted(MAT_SPECS), help="Printable page size.")
    parser.add_argument("--theme", default="light", choices=sorted(THEMES), help="Visual theme.")
    parser.add_argument("--family", default="tag36h11", help="AprilTag family.")
    parser.add_argument("--tag-ids", nargs=4, default=["0", "1", "2", "3"], help="Four tag IDs: top-left top-right bottom-right bottom-left.")
    args = parser.parse_args()

    result = generate(
        output_dir=Path(args.output_dir),
        size=args.page_size,
        theme_name=args.theme,
        family=args.family,
        tag_ids=_parse_tag_ids(args.tag_ids),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
