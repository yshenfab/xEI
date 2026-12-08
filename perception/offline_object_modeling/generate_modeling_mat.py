#!/usr/bin/env python3
"""Generate printable AprilTag modeling mats for phone-based object scanning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle


MAT_SPECS = {
    "A4": {
        "width_mm": 297.0,
        "height_mm": 210.0,
        "tag_size_mm": 30.0,
        "tag_pad_mm": 42.0,
        "tag_margin_mm": 12.0,
        "object_zone_mm": [130.0, 90.0],
        "scale_bar_mm": 80.0,
    },
}


THEMES = {
    "dark": {
        "background": "#242424",
        "texture": "#6d6d6d",
        "texture_alpha": 0.28,
        "line": "#d8d8d8",
        "muted_line": "#909090",
        "text": "#f0f0f0",
        "object_fill": "#303030",
        "object_edge": "#e0e0e0",
    },
    "light": {
        "background": "#d5d5d0",
        "texture": "#868686",
        "texture_alpha": 0.20,
        "line": "#333333",
        "muted_line": "#777777",
        "text": "#202020",
        "object_fill": "#c8c8c2",
        "object_edge": "#303030",
    },
}


def _marker_image(tag_id: int, pixels: int = 1200) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, pixels, borderBits=1)
    return marker


def _draw_marker_vector(ax, tag_id: int, x_mm: float, y_mm: float, size_mm: float) -> None:
    """Draw the 8x8 AprilTag cells as vector rectangles.

    Matplotlib's raster-image artist can retain stale normalization state when
    several themed PDFs are generated in one process. Explicit cells are also
    sharper in print and avoid that stateful failure entirely.
    """

    marker = _marker_image(tag_id, pixels=8)
    cell = size_mm / float(marker.shape[0])
    for row in range(marker.shape[0]):
        for column in range(marker.shape[1]):
            color = "white" if int(marker[row, column]) >= 128 else "black"
            ax.add_patch(
                Rectangle(
                    (x_mm + column * cell, y_mm + row * cell),
                    cell,
                    cell,
                    facecolor=color,
                    edgecolor="none",
                    zorder=10,
                )
            )


def _tag_positions(spec: Dict[str, float]) -> List[Dict[str, float]]:
    width = spec["width_mm"]
    height = spec["height_mm"]
    pad = spec["tag_pad_mm"]
    margin = spec["tag_margin_mm"]
    return [
        {"id": 0, "name": "top_left", "pad_x": margin, "pad_y": margin},
        {"id": 1, "name": "top_right", "pad_x": width - margin - pad, "pad_y": margin},
        {"id": 2, "name": "bottom_right", "pad_x": width - margin - pad, "pad_y": height - margin - pad},
        {"id": 3, "name": "bottom_left", "pad_x": margin, "pad_y": height - margin - pad},
    ]


def _rects_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


def _draw_texture(ax, spec: Dict[str, float], theme: Dict[str, str], rng: np.random.Generator) -> None:
    width = spec["width_mm"]
    height = spec["height_mm"]
    pad = spec["tag_pad_mm"]
    blocked = []
    for pos in _tag_positions(spec):
        x = pos["pad_x"] - 3
        y = pos["pad_y"] - 3
        blocked.append((x, y, x + pad + 6, y + pad + 6))
    zone_w, zone_h = spec["object_zone_mm"]
    cx, cy = width / 2, height / 2
    blocked.append((cx - zone_w / 2, cy - zone_h / 2, cx + zone_w / 2, cy + zone_h / 2))

    line_count = int(width * height / 70)
    for _ in range(line_count):
        x = float(rng.uniform(0, width))
        y = float(rng.uniform(0, height))
        length = float(rng.uniform(2.0, 8.0))
        angle = float(rng.uniform(0, np.pi))
        x2 = x + np.cos(angle) * length
        y2 = y + np.sin(angle) * length
        rect = (min(x, x2), min(y, y2), max(x, x2), max(y, y2))
        if any(_rects_overlap(rect, b) for b in blocked):
            continue
        ax.plot([x, x2], [y, y2], color=theme["texture"], alpha=theme["texture_alpha"], linewidth=0.35)

    dot_count = int(width * height / 240)
    xs = rng.uniform(0, width, dot_count)
    ys = rng.uniform(0, height, dot_count)
    sizes = rng.uniform(0.10, 0.35, dot_count)
    for x, y, radius in zip(xs, ys, sizes):
        rect = (x - radius, y - radius, x + radius, y + radius)
        if any(_rects_overlap(rect, b) for b in blocked):
            continue
        ax.add_patch(Circle((x, y), radius, facecolor=theme["texture"], edgecolor="none", alpha=theme["texture_alpha"]))


def _draw_transparent_pattern(
    ax,
    spec: Dict[str, float],
    theme_name: str,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Draw an aperiodic multi-scale texture used as a refractive background."""

    width = spec["width_mm"]
    height = spec["height_mm"]
    pad = spec["tag_pad_mm"]
    blocked = [
        (
            pos["pad_x"] - 3.0,
            pos["pad_y"] - 3.0,
            pos["pad_x"] + pad + 3.0,
            pos["pad_y"] + pad + 3.0,
        )
        for pos in _tag_positions(spec)
    ]
    palette = (
        ["#0d0d0d", "#777777", "#dedede", "#383838"]
        if theme_name == "dark"
        else ["#202020", "#747474", "#f5f5f5", "#a7a7a7"]
    )
    spacing = 4.5
    rows = int(np.ceil(height / spacing))
    columns = int(np.ceil(width / spacing))
    feature_count = 0
    for row in range(rows):
        for column in range(columns):
            x = (column + 0.5) * spacing + float(rng.uniform(-1.45, 1.45))
            y = (row + 0.5) * spacing + float(rng.uniform(-1.45, 1.45))
            if not (2.5 < x < width - 2.5 and 2.5 < y < height - 2.5):
                continue
            radius = float(rng.uniform(0.45, 1.65))
            rect = (x - radius, y - radius, x + radius, y + radius)
            if any(_rects_overlap(rect, item) for item in blocked):
                continue
            color = palette[int(rng.integers(0, len(palette)))]
            selector = float(rng.random())
            if selector < 0.48:
                ax.add_patch(
                    Circle(
                        (x, y),
                        radius,
                        facecolor=color,
                        edgecolor="none",
                        alpha=0.92,
                    )
                )
            elif selector < 0.78:
                angle = float(rng.uniform(0, np.pi))
                length = float(rng.uniform(1.5, 4.8))
                ax.plot(
                    [x - 0.5 * length * np.cos(angle), x + 0.5 * length * np.cos(angle)],
                    [y - 0.5 * length * np.sin(angle), y + 0.5 * length * np.sin(angle)],
                    color=color,
                    linewidth=float(rng.uniform(0.7, 1.8)),
                    solid_capstyle="round",
                    alpha=0.95,
                )
            else:
                side = 1.6 * radius
                ax.add_patch(
                    Rectangle(
                        (x - side / 2, y - side / 2),
                        side,
                        side,
                        angle=float(rng.uniform(0, 90)),
                        rotation_point="center",
                        facecolor=color,
                        edgecolor="none",
                        alpha=0.9,
                    )
                )
            feature_count += 1
    return {
        "style": "aperiodic_multiscale_grayscale_v1",
        "seed": 20260717 + int(width) + (0 if theme_name == "dark" else 1000),
        "nominal_feature_spacing_mm": spacing,
        "nominal_feature_size_mm": [0.9, 4.8],
        "feature_count": feature_count,
        "region": {"x_mm": 0.0, "y_mm": 0.0, "width_mm": width, "height_mm": height},
    }


def _draw_ruler(ax, spec: Dict[str, float], theme: Dict[str, str]) -> None:
    width = spec["width_mm"]
    height = spec["height_mm"]
    scale = spec["scale_bar_mm"]
    x0 = width / 2 - scale / 2
    y0 = height - 13
    ax.plot([x0, x0 + scale], [y0, y0], color=theme["line"], linewidth=1.1, zorder=20)
    for i in range(int(scale // 10) + 1):
        x = x0 + i * 10
        tick = 4 if i % 5 == 0 else 2.5
        ax.plot([x, x], [y0 - tick / 2, y0 + tick / 2], color=theme["line"], linewidth=0.8, zorder=20)
    ax.text(width / 2, y0 - 5.5, "%d mm print check" % int(scale), color=theme["text"], ha="center", va="top", fontsize=7, zorder=20)


def _draw_object_zone(ax, spec: Dict[str, float], theme: Dict[str, str]) -> Dict[str, float]:
    width = spec["width_mm"]
    height = spec["height_mm"]
    zone_w, zone_h = spec["object_zone_mm"]
    x = width / 2 - zone_w / 2
    y = height / 2 - zone_h / 2
    ax.add_patch(
        Rectangle(
            (x, y),
            zone_w,
            zone_h,
            facecolor=theme["object_fill"],
            edgecolor=theme["object_edge"],
            linewidth=1.0,
            linestyle=(0, (6, 4)),
        )
    )
    ax.plot([width / 2 - 12, width / 2 + 12], [height / 2, height / 2], color=theme["muted_line"], linewidth=0.6)
    ax.plot([width / 2, width / 2], [height / 2 - 12, height / 2 + 12], color=theme["muted_line"], linewidth=0.6)
    ax.text(width / 2, y + 8, "OBJECT AREA", color=theme["text"], ha="center", va="center", fontsize=9, weight="bold")
    ax.text(width / 2, y + zone_h - 7, "%.0f x %.0f mm" % (zone_w, zone_h), color=theme["text"], ha="center", va="center", fontsize=7)
    return {"x_mm": x, "y_mm": y, "width_mm": zone_w, "height_mm": zone_h}


def _draw_transparent_object_zone(
    ax, spec: Dict[str, float], theme: Dict[str, str]
) -> Dict[str, float]:
    """Mark placement with small corner ticks without obscuring the texture."""

    width = spec["width_mm"]
    height = spec["height_mm"]
    zone_w, zone_h = spec["object_zone_mm"]
    x = width / 2 - zone_w / 2
    y = height / 2 - zone_h / 2
    tick = 7.0
    color = theme["object_edge"]
    for corner_x, corner_y, sx, sy in (
        (x, y, 1, 1),
        (x + zone_w, y, -1, 1),
        (x + zone_w, y + zone_h, -1, -1),
        (x, y + zone_h, 1, -1),
    ):
        ax.plot([corner_x, corner_x + sx * tick], [corner_y, corner_y], color=color, linewidth=0.7)
        ax.plot([corner_x, corner_x], [corner_y, corner_y + sy * tick], color=color, linewidth=0.7)
    ax.add_patch(Circle((width / 2, height / 2), 1.2, fill=False, edgecolor=color, linewidth=0.6))
    return {"x_mm": x, "y_mm": y, "width_mm": zone_w, "height_mm": zone_h}


def _draw_tags(ax, spec: Dict[str, float], theme: Dict[str, str]) -> List[Dict[str, float]]:
    tag_size = spec["tag_size_mm"]
    pad = spec["tag_pad_mm"]
    tag_margin = (pad - tag_size) / 2
    records = []
    for pos in _tag_positions(spec):
        px = pos["pad_x"]
        py = pos["pad_y"]
        tx = px + tag_margin
        ty = py + tag_margin
        tag_id = int(pos["id"])
        ax.add_patch(Rectangle((px, py), pad, pad, facecolor="white", edgecolor=theme["line"], linewidth=0.6))
        _draw_marker_vector(ax, tag_id, tx, ty, tag_size)
        label_y = py + pad + 4 if py < spec["height_mm"] / 2 else py - 4
        va = "top" if py < spec["height_mm"] / 2 else "bottom"
        ax.text(
            px + pad / 2,
            label_y,
            "AprilTag 36h11 ID %d" % tag_id,
            color=theme["text"],
            ha="center",
            va=va,
            fontsize=6,
            bbox={
                "facecolor": theme["background"],
                "edgecolor": "none",
                "alpha": 0.78,
                "pad": 0.7,
            },
        )
        records.append(
            {
                "id": tag_id,
                "name": pos["name"],
                "family": "tag36h11",
                "marker_x_mm": tx,
                "marker_y_mm": ty,
                "marker_size_mm": tag_size,
                "center_x_mm": tx + tag_size / 2,
                "center_y_mm": ty + tag_size / 2,
            }
        )
    return records


def generate(
    size: str,
    theme_name: str,
    output_dir: Path,
    layout: str = "standard",
    write_debug_assets: bool = False,
) -> Dict[str, object]:
    spec = dict(MAT_SPECS[size])
    theme = THEMES[theme_name]
    width = spec["width_mm"]
    height = spec["height_mm"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if layout not in ("standard", "transparent"):
        raise ValueError("Unknown modeling-mat layout: %s" % layout)
    stem = (
        "modeling_mat_%s_%s" % (size.lower(), theme_name)
        if layout == "standard"
        else "modeling_mat_%s_transparent_%s" % (size.lower(), theme_name)
    )

    fig = plt.figure(figsize=(width / 25.4, height / 25.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), width, height, facecolor=theme["background"], edgecolor="none"))
    seed = (
        20260623 + int(width) + (0 if theme_name == "dark" else 1000)
        if layout == "standard"
        else 20260717 + int(width) + (0 if theme_name == "dark" else 1000)
    )
    rng = np.random.default_rng(seed)
    transparent_pattern = None
    if layout == "transparent":
        transparent_pattern = _draw_transparent_pattern(ax, spec, theme_name, rng)
        object_zone = _draw_transparent_object_zone(ax, spec, theme)
        ax.add_patch(
            Rectangle(
                (width / 2 - 67, 3.5),
                134,
                12,
                facecolor=theme["background"],
                edgecolor="none",
                alpha=0.88,
                zorder=5,
            )
        )
        ax.add_patch(
            Rectangle(
                (width / 2 - 66, height - 21),
                132,
                19,
                facecolor=theme["background"],
                edgecolor="none",
                alpha=0.88,
                zorder=5,
            )
        )
    else:
        _draw_texture(ax, spec, theme, rng)
        object_zone = _draw_object_zone(ax, spec, theme)
    tag_records = _draw_tags(ax, spec, theme)
    ax.add_patch(Rectangle((5, 5), width - 10, height - 10, fill=False, edgecolor=theme["line"], linewidth=0.8, zorder=20))
    title = (
        "%s transparent-object modeling mat - print at 100%% scale" % size
        if layout == "transparent"
        else "%s phone modeling mat - print at 100%% scale" % size
    )
    ax.text(width / 2, 10, title, color=theme["text"], ha="center", va="top", fontsize=8, zorder=20)
    ax.text(width / 2, height - 5, "Coordinate origin: object-area center. Tag marker size: %.0f mm." % spec["tag_size_mm"], color=theme["text"], ha="center", va="bottom", fontsize=6, zorder=20)
    _draw_ruler(ax, spec, theme)

    pdf_path = output_dir / ("%s.pdf" % stem)
    svg_path = output_dir / ("%s.svg" % stem)
    png_path = output_dir / ("%s_preview.png" % stem)
    fig.savefig(pdf_path, format="pdf", dpi=300)
    if write_debug_assets:
        fig.savefig(svg_path, format="svg", dpi=300)
        fig.savefig(png_path, format="png", dpi=160)
    plt.close(fig)

    manifest = {
        "file_stem": stem,
        "page_size": size,
        "theme": theme_name,
        "layout": layout,
        "width_mm": width,
        "height_mm": height,
        "coordinate_origin": "object_area_center",
        "object_area": object_zone,
        "tags": tag_records,
        "print_instructions": [
            "Print at 100 percent scale.",
            "Disable fit-to-page scaling.",
            "Verify the printed scale bar length with a ruler.",
        ],
    }
    if transparent_pattern is not None:
        manifest["transparent_sensing"] = {
            "background_reference_required": True,
            "pattern": transparent_pattern,
            "recommended_atlas_pixels_per_mm": 3.0,
            "capture": [
                "Lock exposure, white balance, and focus before both recordings.",
                "Record the empty mat first, then place the object without moving the mat or lights.",
                "Keep the complete object projection over the textured mat whenever possible.",
            ],
        }
    manifest_path = output_dir / ("%s_manifest.json" % stem)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    outputs = {"pdf": str(pdf_path), "manifest": str(manifest_path)}
    if write_debug_assets:
        outputs.update({"svg": str(svg_path), "preview": str(png_path)})
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate printable AprilTag modeling mats.")
    parser.add_argument("--output-dir", default="outputs/modeling_mat")
    parser.add_argument("--themes", nargs="+", default=["dark", "light"], choices=sorted(THEMES))
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=["standard"],
        choices=["standard", "transparent"],
    )
    parser.add_argument(
        "--debug-assets",
        action="store_true",
        help="Also write SVG and PNG preview files for visual generator debugging.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    results = []
    for theme in args.themes:
        for layout in args.layouts:
            results.append(
                generate(
                    "A4",
                    theme,
                    output_dir,
                    layout=layout,
                    write_debug_assets=args.debug_assets,
                )
            )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
