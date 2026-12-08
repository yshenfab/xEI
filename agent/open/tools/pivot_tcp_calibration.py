#!/usr/bin/env python3
"""Solve a probe TCP offset from drag-taught pivot poses.

For every sample, the fixed world pivot satisfies ``R_i * tcp + t_i = pivot``.
The solver uses a robust iterative least-squares fit and reports rejected
samples rather than silently allowing one bad touch to bias the TCP.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def solve_pivot(
    rotations: np.ndarray,
    translations: np.ndarray,
    *,
    min_samples: int = 6,
    outlier_threshold_m: float = 0.003,
    mad_multiplier: float = 4.5,
    max_iterations: int = 5,
) -> dict[str, Any]:
    rotations = np.asarray(rotations, dtype=np.float64)
    translations = np.asarray(translations, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError("rotations must have shape (N, 3, 3)")
    if translations.shape != (rotations.shape[0], 3):
        raise ValueError("translations must have shape (N, 3)")
    if rotations.shape[0] < int(min_samples):
        raise ValueError(f"pivot calibration requires at least {min_samples} samples")
    if not np.isfinite(rotations).all() or not np.isfinite(translations).all():
        raise ValueError("pivot samples must contain only finite values")
    if outlier_threshold_m <= 0.0 or mad_multiplier <= 0.0:
        raise ValueError("outlier thresholds must be greater than zero")

    sample_count = rotations.shape[0]
    active = np.ones(sample_count, dtype=bool)
    solution = np.zeros(6, dtype=np.float64)
    rank = 0
    singular_values = np.asarray([], dtype=np.float64)
    residuals = np.zeros(sample_count, dtype=np.float64)

    for _ in range(max(1, int(max_iterations))):
        solution, rank, singular_values = _least_squares(
            rotations[active], translations[active]
        )
        if rank < 6:
            raise ValueError(
                "pivot sample orientations are degenerate; collect more varied wrist rotations"
            )
        residuals = _residual_norms(rotations, translations, solution)
        active_residuals = residuals[active]
        median = float(np.median(active_residuals))
        mad = float(np.median(np.abs(active_residuals - median)))
        robust_sigma = 1.4826 * mad
        threshold = max(
            float(outlier_threshold_m),
            median + float(mad_multiplier) * robust_sigma,
        )
        next_active = residuals <= threshold
        if int(np.count_nonzero(next_active)) < int(min_samples):
            raise ValueError(
                "too many pivot samples were rejected; recollect at least six clean, varied poses"
            )
        if np.array_equal(next_active, active):
            break
        active = next_active

    # Refit once on the final inlier set so the returned solution and metrics
    # describe exactly the reported inliers.
    solution, rank, singular_values = _least_squares(
        rotations[active], translations[active]
    )
    if rank < 6:
        raise ValueError(
            "pivot sample orientations are degenerate after outlier rejection"
        )
    residuals = _residual_norms(rotations, translations, solution)
    inlier_residuals = residuals[active]
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if len(singular_values) and singular_values[-1] > 0.0
        else math.inf
    )
    return {
        "tcp_translation_m": solution[:3].tolist(),
        "pivot_position_m": solution[3:].tolist(),
        "sample_count": int(sample_count),
        "inlier_count": int(np.count_nonzero(active)),
        "inlier_indices": np.flatnonzero(active).astype(int).tolist(),
        "outlier_indices": np.flatnonzero(~active).astype(int).tolist(),
        "residuals_m": residuals.tolist(),
        "rms_error_m": float(np.sqrt(np.mean(inlier_residuals**2))),
        "max_inlier_error_m": float(np.max(inlier_residuals)),
        "rank": int(rank),
        "condition_number": condition_number,
    }


def _least_squares(
    rotations: np.ndarray,
    translations: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray]:
    identity = np.eye(3, dtype=np.float64)
    matrix = np.concatenate(
        [
            np.concatenate([rotation, -identity], axis=1)
            for rotation in rotations
        ],
        axis=0,
    )
    vector = -translations.reshape(-1)
    solution, _residuals, rank, singular_values = np.linalg.lstsq(
        matrix,
        vector,
        rcond=None,
    )
    return solution, int(rank), singular_values


def _residual_norms(
    rotations: np.ndarray,
    translations: np.ndarray,
    solution: np.ndarray,
) -> np.ndarray:
    tcp = solution[:3]
    pivot = solution[3:]
    error = np.einsum("nij,j->ni", rotations, tcp) + translations - pivot
    return np.linalg.norm(error, axis=1)


def load_pivot_csv(path: Path, *, arm: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        raw_rows = list(csv.DictReader(stream))
    rows = [row for row in raw_rows if str(row.get("arm") or "").strip() == arm]
    if not rows:
        raise ValueError(f"pivot CSV contains no rows for arm={arm!r}")
    frames = {str(row.get("base_frame") or "").strip() for row in rows}
    frames.discard("")
    if len(frames) != 1:
        raise ValueError("all pivot samples must use one non-empty base_frame")

    rotations = []
    translations = []
    indices = []
    for row_number, row in enumerate(rows, start=2):
        try:
            quaternion = np.asarray(
                [float(row[key]) for key in ("qx", "qy", "qz", "qw")],
                dtype=np.float64,
            )
            translation = np.asarray(
                [float(row[key]) for key in ("x", "y", "z")],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid pose in pivot CSV row {row_number}") from exc
        rotations.append(_quaternion_matrix(quaternion, row_number=row_number))
        translations.append(translation)
        indices.append(int(row.get("index", len(indices))))
    return (
        np.asarray(rotations),
        np.asarray(translations),
        {"base_frame": next(iter(frames)), "waypoint_indices": indices},
    )


def _quaternion_matrix(quaternion: np.ndarray, *, row_number: int) -> np.ndarray:
    if not np.isfinite(quaternion).all():
        raise ValueError(f"non-finite quaternion in pivot CSV row {row_number}")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError(f"zero quaternion in pivot CSV row {row_number}")
    x, y, z, w = quaternion / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outlier-threshold-m", type=float, default=0.003)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    rotations, translations, metadata = load_pivot_csv(
        args.csv.expanduser().resolve(),
        arm=args.arm,
    )
    result = solve_pivot(
        rotations,
        translations,
        outlier_threshold_m=args.outlier_threshold_m,
    )
    result.update(
        {
            "arm": args.arm,
            "source_csv": str(args.csv.expanduser().resolve()),
            **metadata,
        }
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
