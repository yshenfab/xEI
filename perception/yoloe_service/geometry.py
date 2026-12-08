from __future__ import annotations

import cv2
import numpy as np


def geometry_check(
    mask: np.ndarray,
    depth_m: np.ndarray,
    focal_px: float,
    mesh_extents_m: np.ndarray,
) -> dict:
    """Reject masks whose RGB-D size cannot represent the registered mesh."""

    height, width = mask.shape
    ys, xs = np.where(mask)
    valid_depth = depth_m[mask & np.isfinite(depth_m) & (depth_m > 0)]
    if len(xs) < 3 or not valid_depth.size:
        return {"valid": False, "reason": "missing_mask_or_depth"}
    median_depth_m = float(np.median(valid_depth))
    (_, _), (rect_width_px, rect_height_px), _ = cv2.minAreaRect(
        np.column_stack((xs, ys)).astype(np.float32)
    )
    observed = np.sort(
        np.asarray([rect_width_px, rect_height_px], dtype=np.float64)
        * median_depth_m
        / focal_px
    )
    expected = np.sort(np.asarray(mesh_extents_m, dtype=np.float64))
    smallest, middle, largest = expected
    mesh_diagonal = float(np.linalg.norm(expected))
    short_m, long_m = observed
    aspect = long_m / max(short_m, 1e-9)
    max_expected_aspect = largest / max(smallest, 1e-9)
    aspect_tolerance = 1.30 if max_expected_aspect >= 3.0 else 1.10
    touches_border = bool(
        xs.min() <= 1
        or ys.min() <= 1
        or xs.max() >= width - 2
        or ys.max() >= height - 2
    )
    checks = {
        "not_truncated": not touches_border,
        "long_lower": bool(long_m >= 0.65 * middle),
        "long_upper": bool(long_m <= 1.10 * mesh_diagonal),
        "short_lower": bool(short_m >= 0.50 * smallest),
        "short_upper": bool(short_m <= 1.60 * middle),
        "aspect": bool(aspect <= aspect_tolerance * max_expected_aspect),
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "median_depth_m": median_depth_m,
        "observed_min_rect_m": observed.tolist(),
        "mesh_extents_m": expected.tolist(),
        "mesh_diagonal_m": mesh_diagonal,
    }


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = np.logical_and(left, right).sum()
    union = np.logical_or(left, right).sum()
    return float(intersection / union) if union else 0.0
