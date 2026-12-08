"""Project mat-aligned meshes into Object Capture views for masks and QA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from .mesh_utils import TriangleMesh


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Mesh reprojection requires OpenCV") from exc
    return cv2


def load_camera_predictions(path: Path) -> Tuple[list[str], np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        names = [str(value) for value in data["image_names"].tolist()]
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float64)
        poses = np.asarray(data["camera_poses"], dtype=np.float64)
    return names, intrinsics, poses


def camera_pose_in_mat(
    camera_to_reconstruction: np.ndarray,
    *,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64).dot(
        np.asarray(camera_to_reconstruction, dtype=np.float64)[:3, :3]
    )
    pose[:3, 3] = (
        float(scale)
        * np.asarray(rotation, dtype=np.float64).dot(
            np.asarray(camera_to_reconstruction, dtype=np.float64)[:3, 3]
        )
        + np.asarray(translation, dtype=np.float64)
    )
    return pose


def render_mesh_silhouette(
    mesh: TriangleMesh,
    camera_to_mat: np.ndarray,
    intrinsics: np.ndarray,
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """Rasterize a binary silhouette using RealityKit's -Z-forward camera convention."""

    cv2 = _require_cv2()
    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    if mesh.face_count == 0:
        return mask.astype(bool)
    pose = np.asarray(camera_to_mat, dtype=np.float64)
    camera_points = (mesh.vertices.astype(np.float64) - pose[:3, 3]).dot(pose[:3, :3])
    depth = -camera_points[:, 2]
    valid = depth > 1e-3
    pixels = np.zeros((mesh.vertex_count, 2), dtype=np.float64)
    pixels[valid, 0] = (
        intrinsics[0, 0] * camera_points[valid, 0] / depth[valid] + intrinsics[0, 2]
    )
    pixels[valid, 1] = (
        -intrinsics[1, 1] * camera_points[valid, 1] / depth[valid] + intrinsics[1, 2]
    )
    for face in mesh.faces:
        if not bool(valid[face].all()):
            continue
        polygon = np.rint(pixels[face]).astype(np.int32)
        if (
            polygon[:, 0].max() < 0
            or polygon[:, 0].min() >= width
            or polygon[:, 1].max() < 0
            or polygon[:, 1].min() >= height
        ):
            continue
        cv2.fillConvexPoly(mask, polygon, 255)
    return mask > 0


def _largest_component(mask: np.ndarray, cv2: Any) -> np.ndarray:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return mask.astype(bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def refine_mask_with_grabcut(image: np.ndarray, projected: np.ndarray) -> np.ndarray:
    """Use a projected mesh as a conservative GrabCut initialization."""

    cv2 = _require_cv2()
    projected = _largest_component(projected, cv2)
    if int(projected.sum()) < 100:
        return projected
    height, width = projected.shape
    radius = max(5, int(round(0.0125 * max(height, width))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    sure = cv2.erode(projected.astype(np.uint8), kernel, iterations=1) > 0
    possible = cv2.dilate(projected.astype(np.uint8), kernel, iterations=2) > 0
    labels = np.full(projected.shape, cv2.GC_BGD, dtype=np.uint8)
    labels[possible] = cv2.GC_PR_FGD
    labels[projected] = cv2.GC_PR_FGD
    labels[sure] = cv2.GC_FGD
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(
            image,
            labels,
            None,
            background_model,
            foreground_model,
            3,
            cv2.GC_INIT_WITH_MASK,
        )
        refined = np.logical_or(labels == cv2.GC_FGD, labels == cv2.GC_PR_FGD)
        refined &= possible
        refined = _largest_component(refined, cv2)
        if refined.sum() < 0.35 * projected.sum() or refined.sum() > 2.0 * projected.sum():
            return projected
        return refined
    except Exception:
        return projected


def _mask_metrics(image: np.ndarray, mask: np.ndarray, cv2: Any) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    pixels = laplacian[mask]
    height, width = mask.shape
    border = np.zeros(mask.shape, dtype=bool)
    border[:2] = True
    border[-2:] = True
    border[:, :2] = True
    border[:, -2:] = True
    return {
        "area_ratio": float(np.mean(mask)),
        "object_sharpness": float(np.var(pixels)) if len(pixels) else 0.0,
        "touches_image_border": bool(np.any(mask & border)),
    }


def build_object_masks_from_mesh(
    *,
    mesh: TriangleMesh,
    image_dir: Path,
    camera_predictions_path: Path,
    output_dir: Path,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    refine_with_grabcut: bool = True,
) -> dict:
    cv2 = _require_cv2()
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir.parent / "object_mask_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    names, intrinsics, poses = load_camera_predictions(camera_predictions_path)
    records = []
    for name, intrinsic, pose in zip(names, intrinsics, poses):
        image_path = image_dir / name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        camera_mat = camera_pose_in_mat(
            pose, scale=scale, rotation=rotation, translation=translation
        )
        projected = render_mesh_silhouette(
            mesh, camera_mat, intrinsic, image.shape[:2]
        )
        mask = (
            refine_mask_with_grabcut(image, projected)
            if refine_with_grabcut
            else projected
        )
        mask_path = output_dir / (Path(name).stem + ".png")
        cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
        overlay = image.copy()
        tint = image.copy()
        tint[mask] = (
            0.3 * tint[mask] + 0.7 * np.asarray([40, 220, 40], dtype=np.float64)
        ).astype(np.uint8)
        overlay = cv2.addWeighted(overlay, 0.45, tint, 0.55, 0.0)
        cv2.imwrite(str(overlay_dir / name), overlay)
        metrics = _mask_metrics(image, mask, cv2)
        intersection = int(np.logical_and(projected, mask).sum())
        union = int(np.logical_or(projected, mask).sum())
        records.append(
            {
                "image_name": name,
                "mask_name": mask_path.name,
                "projected_area_px": int(projected.sum()),
                "mask_area_px": int(mask.sum()),
                "seed_refined_iou": float(intersection / max(union, 1)),
                **metrics,
            }
        )
    if records:
        from .video_frames import make_contact_sheet

        make_contact_sheet(
            [overlay_dir / record["image_name"] for record in records[:50]],
            output_dir.parent / "object_mask_contact_sheet.jpg",
        )
    return {
        "status": "complete" if records else "no_masks",
        "mask_directory": str(output_dir),
        "frame_count": int(len(records)),
        "records": records,
    }


def evaluate_mesh_reprojection(
    *,
    mesh: TriangleMesh,
    image_dir: Path,
    mask_dir: Path,
    camera_predictions_path: Path,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    maximum_frames: int = 30,
) -> dict:
    cv2 = _require_cv2()
    names, intrinsics, poses = load_camera_predictions(camera_predictions_path)
    if maximum_frames > 0 and len(names) > maximum_frames:
        indices = np.linspace(0, len(names) - 1, maximum_frames).round().astype(int)
    else:
        indices = np.arange(len(names), dtype=int)
    records = []
    for index in indices:
        name = names[int(index)]
        image = cv2.imread(str(image_dir / name), cv2.IMREAD_COLOR)
        reference = cv2.imread(
            str(mask_dir / (Path(name).stem + ".png")), cv2.IMREAD_GRAYSCALE
        )
        if image is None or reference is None:
            continue
        reference_mask = reference > 127
        camera_mat = camera_pose_in_mat(
            poses[int(index)], scale=scale, rotation=rotation, translation=translation
        )
        rendered = render_mesh_silhouette(
            mesh, camera_mat, intrinsics[int(index)], image.shape[:2]
        )
        intersection = int(np.logical_and(rendered, reference_mask).sum())
        union = int(np.logical_or(rendered, reference_mask).sum())
        rendered_count = int(rendered.sum())
        reference_count = int(reference_mask.sum())
        records.append(
            {
                "image_name": name,
                "iou": float(intersection / max(union, 1)),
                "precision": float(intersection / max(rendered_count, 1)),
                "recall": float(intersection / max(reference_count, 1)),
            }
        )
    if not records:
        return {"status": "no_evaluable_frames", "frame_count": 0, "records": []}
    iou = np.asarray([record["iou"] for record in records], dtype=np.float64)
    precision = np.asarray([record["precision"] for record in records], dtype=np.float64)
    recall = np.asarray([record["recall"] for record in records], dtype=np.float64)
    return {
        "status": "complete",
        "frame_count": int(len(records)),
        "silhouette_iou_median": float(np.median(iou)),
        "silhouette_iou_p10": float(np.percentile(iou, 10)),
        "silhouette_precision_median": float(np.median(precision)),
        "silhouette_recall_median": float(np.median(recall)),
        "records": records,
    }


def mask_quality_by_image(report: dict) -> Dict[str, dict]:
    return {
        str(record["image_name"]): record
        for record in report.get("records", [])
        if isinstance(record, dict) and record.get("image_name")
    }


def select_mask_aware_views(
    *,
    camera_predictions_path: Path,
    mask_report: dict,
    maximum_images: int,
    minimum_images: int,
) -> Tuple[list[str], dict]:
    """Select pose-diverse views using object-only sharpness and mask validity."""

    names, _intrinsics, poses = load_camera_predictions(camera_predictions_path)
    metrics = mask_quality_by_image(mask_report)
    candidates = []
    for index, name in enumerate(names):
        record = metrics.get(name)
        if not record:
            continue
        area = float(record.get("area_ratio", 0.0))
        if area < 0.002 or area > 0.4 or bool(record.get("touches_image_border", False)):
            continue
        candidates.append((index, name, record))
    if len(candidates) < minimum_images:
        candidates = [
            (index, name, metrics[name])
            for index, name in enumerate(names)
            if name in metrics and float(metrics[name].get("area_ratio", 0.0)) >= 0.001
        ]
    if len(candidates) < minimum_images:
        raise RuntimeError(
            "Only %d mask-valid Object Capture views remain; need at least %d"
            % (len(candidates), minimum_images)
        )
    centers = np.asarray([poses[index, :3, 3] for index, _name, _record in candidates])
    radii = np.linalg.norm(centers, axis=1)
    directions = centers / np.maximum(radii[:, None], 1e-9)
    radius_scale = max(float(np.ptp(radii)), 1e-9)
    features = np.column_stack(
        [directions, 0.15 * ((radii - float(np.median(radii))) / radius_scale)]
    )
    sharpness = np.log1p(
        np.asarray([float(record.get("object_sharpness", 0.0)) for _i, _n, record in candidates])
    )
    sharpness_range = float(np.ptp(sharpness))
    sharpness_quality = (
        (sharpness - float(np.min(sharpness))) / sharpness_range
        if sharpness_range > 1e-9
        else np.ones(len(sharpness))
    )
    seed = int(np.argmax(sharpness_quality))
    selected = [seed]
    minimum_distances = np.full(len(candidates), np.inf, dtype=np.float64)
    target = min(maximum_images, len(candidates)) if maximum_images > 0 else len(candidates)
    while len(selected) < target:
        distances = np.linalg.norm(features - features[selected[-1]], axis=1)
        minimum_distances = np.minimum(minimum_distances, distances)
        score = minimum_distances * (0.7 + 0.3 * sharpness_quality)
        score[selected] = -1.0
        next_index = int(np.argmax(score))
        if score[next_index] < 0.0:
            break
        selected.append(next_index)
    selected_names = sorted(
        [candidates[index][1] for index in selected],
        key=lambda name: names.index(name),
    )
    return selected_names, {
        "status": "mask_aware_pose_diverse",
        "input_frame_count": int(len(names)),
        "mask_valid_candidate_count": int(len(candidates)),
        "selected_frame_count": int(len(selected_names)),
        "object_sharpness_min": float(np.expm1(np.min(sharpness))),
        "object_sharpness_median": float(np.expm1(np.median(sharpness))),
        "object_sharpness_max": float(np.expm1(np.max(sharpness))),
    }
