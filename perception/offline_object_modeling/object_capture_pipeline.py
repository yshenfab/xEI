"""macOS RealityKit Object Capture pipeline for photos plus phone video."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .mat_alignment import (
    MatAlignmentReport,
    align_cloud_to_mat_from_predictions,
    estimate_mat_camera_conditioning,
    load_mat_manifest,
    object_area_bounds,
)
from .mesh_utils import (
    TriangleMesh,
    compute_vertex_normals,
    crop_mesh_to_bounds,
    foundationpose_frame_from_mat,
    largest_connected_component,
    mesh_quality_summary,
    repair_mat_base_holes,
    sample_mesh_surface,
    transform_mesh,
    transform_mesh_matrix,
    write_mesh_ply,
    write_points_normals_ply,
)
from .ply_utils import read_ply, write_ply
from .mesh_reprojection import (
    build_object_masks_from_mesh,
    evaluate_mesh_reprojection,
    select_mask_aware_views,
)
from .video_frames import ExtractionReport, extract_keyframes, make_contact_sheet


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff"}


@dataclass
class PreparedInputs:
    image_dir: str
    video_reports: List[dict]
    copied_photos: List[str]
    total_images: int
    pose_selection_reports: List[dict]


@dataclass
class ObjectCaptureResult:
    input_images: PreparedInputs
    raw_model_directory: str
    raw_obj: str
    raw_point_cloud: str
    poses_json: str
    camera_predictions: str
    clean_point_cloud: str
    mesh_ply: str
    foundationpose_mesh_ply: str
    object_frame: str
    mesh_postprocess: str
    textured_obj: str
    mat_alignment: dict
    configuration: dict
    registration_point_cloud: Optional[str]
    quality: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _iter_images(directories: Sequence[Path]) -> Iterable[Path]:
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError("Photo directory does not exist: %s" % directory)
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                yield path


def _pose_diverse_frame_names(
    report: ExtractionReport,
    manifest_path: Path,
    max_frames: int,
    min_frames: int,
    max_reprojection_error_px: float,
) -> Tuple[List[str], dict]:
    """Choose sharp frames with broad AprilTag-derived viewpoint coverage."""

    records = list(report.frames)
    if max_frames <= 0 or len(records) <= max_frames:
        names = [record.output_name for record in records]
        return names, {
            "status": "not_needed",
            "candidate_frame_count": len(records),
            "selected_frame_count": len(names),
        }
    image_dir = Path(report.image_dir)
    image_paths = [image_dir / record.output_name for record in records]
    try:
        conditioning = estimate_mat_camera_conditioning(
            image_paths=image_paths,
            manifest_path=manifest_path,
            min_calibration_frames=max(4, min(12, min_frames)),
            min_pose_tags=2,
            max_pose_reprojection_error_px=max_reprojection_error_px,
        )
        frame_reports = {
            item["image_name"]: item for item in conditioning.report["frames"]
        }
        direct_records = [
            record
            for record in records
            if frame_reports.get(record.output_name, {}).get("pose_source")
            == "apriltag_pnp"
        ]
        pose_records = direct_records
        selection_pose_basis = "direct_apriltag_pnp"
        if len(direct_records) < min_frames:
            pose_records = [
                record
                for record in records
                if record.output_name in conditioning.camera_poses_by_image
            ]
            selection_pose_basis = "apriltag_pnp_with_orbit_interpolation"
        if len(pose_records) < min_frames:
            raise RuntimeError(
                "only %d AprilTag-conditioned poses passed keyframe filtering"
                % len(pose_records)
            )

        centers = np.asarray(
            [
                conditioning.camera_poses_by_image[record.output_name][:3, 3]
                for record in pose_records
            ],
            dtype=np.float64,
        )
        radii = np.linalg.norm(centers, axis=1)
        directions = centers / np.maximum(radii[:, None], 1e-9)
        radius_median = float(np.median(radii))
        radius_scale = max(
            float(np.percentile(radii, 75) - np.percentile(radii, 25)), 1e-6
        )
        radius_feature = ((radii - radius_median) / radius_scale)[:, None]
        features = np.column_stack([directions, 0.2 * radius_feature])

        sharpness = np.asarray(
            [np.log1p(max(record.sharpness, 0.0)) for record in pose_records]
        )
        sharpness_range = float(np.ptp(sharpness))
        quality = (
            (sharpness - float(np.min(sharpness))) / sharpness_range
            if sharpness_range > 1e-9
            else np.ones(len(sharpness), dtype=np.float64)
        )
        direct_pose_quality = np.asarray(
            [
                1.0
                if frame_reports.get(record.output_name, {}).get("pose_source")
                == "apriltag_pnp"
                else 0.85
                for record in pose_records
            ],
            dtype=np.float64,
        )
        quality *= direct_pose_quality
        selected_indices = [int(np.argmax(quality))]
        min_distances = np.full(len(features), np.inf, dtype=np.float64)
        while len(selected_indices) < min(max_frames, len(features)):
            last = features[selected_indices[-1]]
            distances = np.linalg.norm(features - last, axis=1)
            min_distances = np.minimum(min_distances, distances)
            score = min_distances * (0.75 + 0.25 * quality)
            score[selected_indices] = -1.0
            next_index = int(np.argmax(score))
            if score[next_index] < 0:
                break
            selected_indices.append(next_index)
        selected_records = sorted(
            (pose_records[index] for index in selected_indices),
            key=lambda record: record.source_index,
        )
        selected_names = [record.output_name for record in selected_records]
        selected_centers = centers[selected_indices]
        selected_azimuth = np.sort(
            np.mod(np.arctan2(selected_centers[:, 1], selected_centers[:, 0]), 2.0 * np.pi)
        )
        circular_gaps = np.diff(
            np.concatenate([selected_azimuth, selected_azimuth[:1] + 2.0 * np.pi])
        )
        covered_azimuth = 2.0 * np.pi - float(np.max(circular_gaps))
        return selected_names, {
            "status": "pose_diverse",
            "candidate_frame_count": len(records),
            "direct_pose_candidate_count": len(direct_records),
            "conditioned_pose_candidate_count": len(pose_records),
            "selection_pose_basis": selection_pose_basis,
            "selected_frame_count": len(selected_names),
            "max_reprojection_error_px": float(max_reprojection_error_px),
            "azimuth_coverage_degrees": float(np.degrees(covered_azimuth)),
            "conditioning": conditioning.report,
        }
    except Exception as exc:
        count = min(max_frames, len(records))
        indices = np.linspace(0, len(records) - 1, count).round().astype(int)
        selected_names = [records[int(index)].output_name for index in indices]
        if len(selected_names) < min_frames:
            raise RuntimeError(
                "Pose-aware and fallback keyframe selection produced too few frames"
            ) from exc
        return selected_names, {
            "status": "fallback_evenly_spaced",
            "reason": str(exc),
            "candidate_frame_count": len(records),
            "selected_frame_count": len(selected_names),
        }


def prepare_object_capture_inputs(
    *,
    videos: Sequence[Path],
    photo_directories: Sequence[Path],
    image_dir: Path,
    target_fps: float,
    max_frames_per_video: int,
    min_frames_per_video: int,
    min_sharpness: float,
    min_frame_difference: float,
    min_brightness: float,
    max_brightness: float,
    image_quality: int,
    min_total_images: int,
    mat_manifest: Path,
    pose_aware_keyframes: bool,
    keyframe_max_reprojection_error_px: float,
) -> PreparedInputs:
    if not videos and not photo_directories:
        raise ValueError("Pass at least one --video or --photos-dir input")
    image_dir.mkdir(parents=True, exist_ok=True)
    reports: List[dict] = []
    selection_reports: List[dict] = []
    copied_photos: List[str] = []

    for video_index, video_path in enumerate(videos):
        video_path = video_path.expanduser().resolve()
        temporary_dir = image_dir.parent / ("video_%02d_frames" % video_index)
        candidate_max_frames = (
            min(240, max(max_frames_per_video * 2, max_frames_per_video))
            if pose_aware_keyframes and max_frames_per_video > 0
            else max_frames_per_video
        )
        report: ExtractionReport = extract_keyframes(
            video_path=video_path,
            image_dir=temporary_dir,
            target_fps=target_fps,
            max_frames=candidate_max_frames,
            min_frames=min_frames_per_video,
            min_sharpness=min_sharpness,
            min_frame_difference=min_frame_difference,
            min_brightness=min_brightness,
            max_brightness=max_brightness,
            image_quality=image_quality,
        )
        if pose_aware_keyframes:
            selected_names, selection_report = _pose_diverse_frame_names(
                report=report,
                manifest_path=mat_manifest,
                max_frames=max_frames_per_video,
                min_frames=min_frames_per_video,
                max_reprojection_error_px=keyframe_max_reprojection_error_px,
            )
        else:
            selected_names = [record.output_name for record in report.frames]
            selection_report = {
                "status": "disabled",
                "candidate_frame_count": len(selected_names),
                "selected_frame_count": len(selected_names),
            }
        selected_name_set = set(selected_names)
        for frame_path in sorted(temporary_dir.glob("*.jpg")):
            if frame_path.name not in selected_name_set:
                continue
            destination = image_dir / ("video_%02d_%s" % (video_index, frame_path.name))
            shutil.copy2(frame_path, destination)
        report_dict = report.to_dict()
        report_dict["candidate_frame_count"] = int(report.written_frame_count)
        report_dict["written_frame_count"] = int(len(selected_names))
        report_dict["frames"] = [
            frame for frame in report_dict["frames"] if frame["output_name"] in selected_name_set
        ]
        report_dict["pose_selection"] = selection_report
        reports.append(report_dict)
        selection_reports.append(selection_report)

    for photo_index, source in enumerate(_iter_images(photo_directories)):
        destination = image_dir / ("photo_%05d%s" % (photo_index, source.suffix.lower()))
        shutil.copy2(source, destination)
        copied_photos.append(str(source))

    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if len(image_paths) < min_total_images:
        raise RuntimeError(
            "Only %d input images were prepared; need at least %d"
            % (len(image_paths), min_total_images)
        )
    make_contact_sheet(image_paths[: min(60, len(image_paths))], image_dir.parent / "input_contact_sheet.jpg")
    return PreparedInputs(
        image_dir=str(image_dir),
        video_reports=reports,
        copied_photos=copied_photos,
        total_images=len(image_paths),
        pose_selection_reports=selection_reports,
    )


def compile_object_capture_helper(source: Path, binary: Path) -> Path:
    xcode_select = subprocess.run(
        ["xcode-select", "-p"], capture_output=True, text=True, check=False
    )
    developer_dir = xcode_select.stdout.strip()
    if xcode_select.returncode != 0 or not developer_dir:
        raise RuntimeError("Xcode is required to build the Object Capture helper")
    if developer_dir.endswith("CommandLineTools"):
        raise RuntimeError(
            "Full Xcode is required for RealityKit Object Capture; Command Line Tools alone are installed. "
            "Install Xcode, then run `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`."
        )
    binary.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "xcrun",
        "swiftc",
        "-O",
        "-parse-as-library",
        "-framework",
        "RealityKit",
        str(source),
        "-o",
        str(binary),
    ]
    subprocess.run(command, check=True)
    return binary


def run_object_capture_helper(
    *,
    binary: Path,
    image_dir: Path,
    model_directory: Path,
    poses_json: Path,
    points_ply: Path,
    detail: str,
    sample_ordering: str,
    feature_sensitivity: str,
    object_masking: bool,
) -> None:
    model_directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(binary),
            str(image_dir),
            str(model_directory),
            str(poses_json),
            str(points_ply),
            detail,
            sample_ordering,
            feature_sensitivity,
            "on" if object_masking else "off",
        ],
        check=True,
    )


def poses_json_to_npz(poses_json: Path, output_path: Path) -> Path:
    payload = json.loads(poses_json.read_text(encoding="utf-8"))
    records = payload.get("poses", [])
    usable = [record for record in records if record.get("intrinsics") is not None]
    if len(usable) < 3:
        raise RuntimeError(
            "Object Capture returned fewer than three poses with camera intrinsics; "
            "automatic AprilTag metric alignment cannot continue"
        )
    image_names = np.array([str(record["image_name"]) for record in usable])
    intrinsics = np.asarray([record["intrinsics"] for record in usable], dtype=np.float64)
    camera_poses = np.asarray([record["camera_pose"] for record in usable], dtype=np.float64)
    if intrinsics.shape[1:] != (3, 3) or camera_poses.shape[1:] != (4, 4):
        raise ValueError("Unexpected Object Capture camera pose JSON shape")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        image_names=image_names,
        intrinsics=intrinsics,
        camera_poses=camera_poses,
    )
    return output_path


def _parse_face_vertex(token: str, vertex_count: int) -> int:
    raw = int(token.split("/", 1)[0])
    return raw - 1 if raw > 0 else vertex_count + raw


def _triangulate(indices: Sequence[int]) -> Iterable[Tuple[int, int, int]]:
    for index in range(1, len(indices) - 1):
        yield indices[0], indices[index], indices[index + 1]


def read_obj_mesh(path: Path) -> TriangleMesh:
    vertices: List[List[float]] = []
    polygon_indices: List[List[int]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("v "):
            parts = stripped.split()
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif stripped.startswith("f "):
            tokens = stripped.split()[1:]
            polygon_indices.append([_parse_face_vertex(token, len(vertices)) for token in tokens])
    faces = [triangle for polygon in polygon_indices for triangle in _triangulate(polygon)]
    return TriangleMesh(
        vertices=np.asarray(vertices, dtype=np.float32).reshape((-1, 3)),
        faces=np.asarray(faces, dtype=np.int32).reshape((-1, 3)),
    )


def _copy_texture_assets(source_directory: Path, destination_directory: Path, obj_path: Path) -> None:
    destination_directory.mkdir(parents=True, exist_ok=True)
    for path in source_directory.rglob("*"):
        if not path.is_file() or path == obj_path:
            continue
        relative = path.relative_to(source_directory)
        target = destination_directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def transform_and_crop_textured_obj(
    *,
    source_obj: Path,
    destination_directory: Path,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    bounds: Optional[Dict[str, float]],
    plane_exclusion_mm: float,
    z_abs_max_mm: Optional[float],
    max_face_area_mm2: Optional[float],
) -> Path:
    lines = source_obj.read_text(encoding="utf-8", errors="replace").splitlines()
    vertices: List[np.ndarray] = []
    normals: List[np.ndarray] = []
    face_records: List[Tuple[str, List[str], List[int], bool]] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("v "):
            parts = stripped.split()
            vertices.append(np.array([float(parts[1]), float(parts[2]), float(parts[3])]))
        elif stripped.startswith("vn "):
            parts = stripped.split()
            normals.append(np.array([float(parts[1]), float(parts[2]), float(parts[3])]))
        elif stripped.startswith("f "):
            tokens = stripped.split()[1:]
            indices = [_parse_face_vertex(token, len(vertices)) for token in tokens]
            face_records.append((line, tokens, indices, True))

    transformed_vertices = scale * np.asarray(vertices, dtype=np.float64).dot(rotation.T) + translation
    kept_faces: List[Tuple[List[str], List[int]]] = []
    for _line, tokens, indices, _keep in face_records:
        polygon_vertices = transformed_vertices[indices]
        keep = True
        if bounds is not None:
            keep &= bool(
                (
                    (polygon_vertices[:, 0] >= bounds["x_min_mm"])
                    & (polygon_vertices[:, 0] <= bounds["x_max_mm"])
                    & (polygon_vertices[:, 1] >= bounds["y_min_mm"])
                    & (polygon_vertices[:, 1] <= bounds["y_max_mm"])
                ).all()
            )
        if plane_exclusion_mm > 0:
            keep &= not bool(
                (np.abs(polygon_vertices[:, 2]) <= plane_exclusion_mm).all()
            )
        if z_abs_max_mm is not None and z_abs_max_mm > 0:
            keep &= bool((np.abs(polygon_vertices[:, 2]) <= z_abs_max_mm).all())
        if max_face_area_mm2 is not None and max_face_area_mm2 > 0 and len(indices) >= 3:
            triangle_areas = []
            for triangle in _triangulate(list(range(len(indices)))):
                a, b, c = polygon_vertices[list(triangle)]
                triangle_areas.append(0.5 * float(np.linalg.norm(np.cross(b - a, c - a))))
            keep &= bool(triangle_areas) and max(triangle_areas) <= max_face_area_mm2
        if keep:
            kept_faces.append((tokens, indices))

    if not kept_faces:
        raise RuntimeError("AprilTag crop removed every OBJ face; inspect the alignment report")
    used_vertices = sorted({index for _tokens, indices in kept_faces for index in indices})
    vertex_remap = {old: new + 1 for new, old in enumerate(used_vertices)}
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination_obj = destination_directory / "object_textured.obj"
    _copy_texture_assets(source_obj.parent, destination_directory, source_obj)

    output: List[str] = ["# Metric Object Capture mesh; coordinates are millimetres"]
    output.extend(line for line in lines if line.strip().startswith("mtllib "))
    for old_index in used_vertices:
        vertex = transformed_vertices[old_index]
        output.append("v %.9f %.9f %.9f" % tuple(vertex))
    output.extend(line for line in lines if line.strip().startswith("vt "))
    for normal in normals:
        transformed = rotation.dot(normal)
        norm = float(np.linalg.norm(transformed))
        if norm > 0:
            transformed /= norm
        output.append("vn %.9f %.9f %.9f" % tuple(transformed))

    face_cursor = 0
    kept_lookup = {tuple(indices): tokens for tokens, indices in kept_faces}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("o ", "g ", "usemtl ", "s ")):
            output.append(line)
        elif stripped.startswith("f "):
            _original, tokens, indices, _keep = face_records[face_cursor]
            face_cursor += 1
            if tuple(indices) not in kept_lookup:
                continue
            rewritten = []
            for token, vertex_index in zip(tokens, indices):
                pieces = token.split("/")
                pieces[0] = str(vertex_remap[vertex_index])
                rewritten.append("/".join(pieces))
            output.append("f " + " ".join(rewritten))
    destination_obj.write_text("\n".join(output) + "\n", encoding="utf-8")
    return destination_obj


def rewrite_textured_obj_to_match_mesh(
    source_obj: Path,
    mesh: TriangleMesh,
) -> dict:
    """Rewrite a cropped textured OBJ so its triangles exactly match ``mesh``."""

    lines = source_obj.read_text(encoding="utf-8", errors="replace").splitlines()
    old_vertices: List[np.ndarray] = []
    texture_lines = []
    material_libraries = []
    source_triangles = []
    current_material = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("mtllib "):
            material_libraries.append(stripped.split(maxsplit=1)[1])
        elif stripped.startswith("v "):
            parts = stripped.split()
            old_vertices.append(np.asarray([float(parts[1]), float(parts[2]), float(parts[3])]))
        elif stripped.startswith("vt "):
            texture_lines.append(stripped)
        elif stripped.startswith("usemtl "):
            current_material = stripped.split(maxsplit=1)[1]
        elif stripped.startswith("f "):
            tokens = stripped.split()[1:]
            indices = [_parse_face_vertex(token, len(old_vertices)) for token in tokens]
            for tri in _triangulate(list(range(len(tokens)))):
                source_triangles.append(
                    {
                        "tokens": [tokens[index] for index in tri],
                        "indices": [indices[index] for index in tri],
                        "material": current_material,
                    }
                )

    def coordinate_key(vertex: np.ndarray) -> Tuple[int, int, int]:
        # OBJ text is written from float64 while PLY vertices are float32; a
        # one-micron key keeps them identical without conflating real vertices.
        return tuple(np.rint(np.asarray(vertex) * 1000.0).astype(np.int64).tolist())

    repaired_lookup: Dict[Tuple[int, int, int], List[int]] = {}
    for index, vertex in enumerate(mesh.vertices):
        repaired_lookup.setdefault(coordinate_key(vertex), []).append(index)
    old_to_new: Dict[int, int] = {}
    for index, vertex in enumerate(old_vertices):
        matches = repaired_lookup.get(coordinate_key(vertex), [])
        if matches:
            old_to_new[index] = matches[0]

    textured_by_face: Dict[Tuple[int, int, int], dict] = {}
    for record in source_triangles:
        if not all(index in old_to_new for index in record["indices"]):
            continue
        mapped = [old_to_new[index] for index in record["indices"]]
        uv_by_vertex: Dict[int, Optional[str]] = {}
        for vertex_index, token in zip(mapped, record["tokens"]):
            pieces = token.split("/")
            uv_by_vertex[vertex_index] = pieces[1] if len(pieces) > 1 and pieces[1] else None
        textured_by_face[tuple(sorted(mapped))] = {
            "material": record["material"],
            "uv_by_vertex": uv_by_vertex,
        }

    cap_material = "__modeling_base_cap__"
    if not material_libraries:
        material_libraries = ["object_materials.mtl"]
    material_path = source_obj.parent / material_libraries[0]
    existing_material = material_path.read_text(encoding="utf-8", errors="replace") if material_path.exists() else ""
    if "newmtl %s" % cap_material not in existing_material:
        with material_path.open("a", encoding="utf-8") as handle:
            if existing_material and not existing_material.endswith("\n"):
                handle.write("\n")
            handle.write("\nnewmtl %s\nKd 0.18 0.18 0.18\nKa 0.02 0.02 0.02\nKs 0.0 0.0 0.0\n" % cap_material)

    normals = compute_vertex_normals(mesh)
    output = ["# Unified postprocessed Object Capture mesh; coordinates are millimetres"]
    output.extend("mtllib %s" % library for library in material_libraries)
    output.extend("v %.9f %.9f %.9f" % tuple(vertex) for vertex in mesh.vertices)
    output.extend(texture_lines)
    output.extend("vn %.9f %.9f %.9f" % tuple(normal) for normal in normals)
    matched = 0
    generated = 0
    active_material = None
    for face in mesh.faces:
        record = textured_by_face.get(tuple(sorted(int(value) for value in face)))
        material = record["material"] if record and record["material"] else cap_material
        if material != active_material:
            output.append("usemtl %s" % material)
            active_material = material
        face_tokens = []
        for vertex_index in face:
            vertex_int = int(vertex_index)
            texture_index = record["uv_by_vertex"].get(vertex_int) if record else None
            if texture_index:
                face_tokens.append("%d/%s/%d" % (vertex_int + 1, texture_index, vertex_int + 1))
            else:
                face_tokens.append("%d//%d" % (vertex_int + 1, vertex_int + 1))
        output.append("f " + " ".join(face_tokens))
        if record:
            matched += 1
        else:
            generated += 1
    source_obj.write_text("\n".join(output) + "\n", encoding="utf-8")
    return {
        "status": "complete",
        "vertices": int(mesh.vertex_count),
        "faces": int(mesh.face_count),
        "textured_faces": int(matched),
        "generated_untextured_faces": int(generated),
        "texture_coverage_face_ratio": float(matched / max(mesh.face_count, 1)),
        "cap_material": cap_material,
    }


def _find_obj(directory: Path) -> Path:
    candidates = sorted(directory.rglob("*.obj"))
    if not candidates:
        raise RuntimeError("Object Capture completed but no OBJ file was found under %s" % directory)
    return candidates[0]


@dataclass
class _ObjectCaptureCandidate:
    name: str
    image_dir: Path
    workspace: Path
    raw_model_directory: Path
    raw_obj: Path
    raw_points: Path
    poses_json: Path
    camera_predictions: Path
    clean_cloud: Path
    textured_obj: Path
    metric_mesh: TriangleMesh
    alignment: MatAlignmentReport
    effective_plane_exclusion_mm: float
    adaptive_face_area_limit: Optional[float]
    mesh_postprocess: dict
    reprojection: Optional[dict] = None
    selection_score: Optional[float] = None


def _process_object_capture_candidate(
    *,
    name: str,
    binary: Path,
    image_dir: Path,
    workspace: Path,
    mat_manifest: Path,
    detail: str,
    sample_ordering: str,
    feature_sensitivity: str,
    object_masking: bool,
    crop_margin_mm: float,
    plane_exclusion_mm: float,
    z_abs_max_mm: Optional[float],
    min_tagged_frames: int,
    min_tags_per_frame: int,
    max_pnp_reprojection_error_px: float,
    max_face_area_mm2: Optional[float],
) -> _ObjectCaptureCandidate:
    workspace.mkdir(parents=True, exist_ok=True)
    raw_model_directory = workspace / "raw_model"
    poses_json = workspace / "poses.json"
    raw_points = workspace / "sparse_raw.ply"
    run_object_capture_helper(
        binary=binary,
        image_dir=image_dir,
        model_directory=raw_model_directory,
        poses_json=poses_json,
        points_ply=raw_points,
        detail=detail,
        sample_ordering=sample_ordering,
        feature_sensitivity=feature_sensitivity,
        object_masking=object_masking,
    )
    raw_obj = _find_obj(raw_model_directory)
    camera_predictions = poses_json_to_npz(poses_json, workspace / "camera_predictions.npz")
    raw_cloud = read_ply(raw_points)
    aligned_cloud, alignment = align_cloud_to_mat_from_predictions(
        cloud=raw_cloud,
        image_dir=image_dir,
        camera_predictions_path=camera_predictions,
        manifest_path=mat_manifest,
        output_dir=workspace / "alignment",
        auto_crop=True,
        crop_margin_mm=crop_margin_mm,
        plane_exclusion_mm=plane_exclusion_mm,
        z_abs_max_mm=z_abs_max_mm,
        min_tagged_frames=min_tagged_frames,
        min_tags_per_frame=min_tags_per_frame,
        max_pnp_reprojection_error_px=max_pnp_reprojection_error_px,
    )
    if alignment.transform is None:
        raise RuntimeError("AprilTag alignment did not produce a similarity transform")
    clean_cloud = workspace / "object_clean.ply"
    write_ply(clean_cloud, aligned_cloud, comments=["Object Capture cloud in modeling-mat millimetres"])
    transform = alignment.transform
    rotation = np.asarray(transform.rotation, dtype=np.float64)
    translation = np.asarray(transform.translation, dtype=np.float64)
    manifest = load_mat_manifest(mat_manifest)
    bounds = object_area_bounds(manifest, margin_mm=crop_margin_mm)
    effective_plane_exclusion_mm = (
        alignment.effective_plane_exclusion_mm
        if alignment.effective_plane_exclusion_mm is not None
        else plane_exclusion_mm
    )
    metric_mesh = transform_mesh(
        read_obj_mesh(raw_obj),
        scale=float(transform.scale),
        rotation=rotation,
        translation=translation,
    )
    if metric_mesh.face_count:
        face_vertices = metric_mesh.vertices[metric_mesh.faces].astype(np.float64)
        face_areas = 0.5 * np.linalg.norm(
            np.cross(
                face_vertices[:, 1] - face_vertices[:, 0],
                face_vertices[:, 2] - face_vertices[:, 0],
            ),
            axis=1,
        )
        adaptive_face_area_limit = min(200.0, max(40.0, 20.0 * float(np.median(face_areas))))
        if max_face_area_mm2 is not None and max_face_area_mm2 > 0:
            adaptive_face_area_limit = min(adaptive_face_area_limit, float(max_face_area_mm2))
    else:
        adaptive_face_area_limit = max_face_area_mm2
    textured_obj = transform_and_crop_textured_obj(
        source_obj=raw_obj,
        destination_directory=workspace / "textured_model",
        scale=float(transform.scale),
        rotation=rotation,
        translation=translation,
        bounds=bounds,
        plane_exclusion_mm=effective_plane_exclusion_mm,
        z_abs_max_mm=z_abs_max_mm,
        max_face_area_mm2=adaptive_face_area_limit,
    )
    metric_mesh = crop_mesh_to_bounds(
        metric_mesh,
        bounds=bounds,
        plane_exclusion_mm=effective_plane_exclusion_mm,
        z_abs_max_mm=z_abs_max_mm,
        strict_vertices=True,
        max_face_area_mm2=adaptive_face_area_limit,
    )
    metric_mesh, mesh_postprocess = repair_mat_base_holes(
        metric_mesh,
        mat_plane_z_mm=0.0,
        plane_exclusion_mm=float(effective_plane_exclusion_mm),
    )
    write_mesh_ply(
        workspace / "object_mesh.ply",
        metric_mesh,
        comments=["Candidate Object Capture mesh in modeling-mat millimetres"],
    )
    return _ObjectCaptureCandidate(
        name=name,
        image_dir=image_dir,
        workspace=workspace,
        raw_model_directory=raw_model_directory,
        raw_obj=raw_obj,
        raw_points=raw_points,
        poses_json=poses_json,
        camera_predictions=camera_predictions,
        clean_cloud=clean_cloud,
        textured_obj=textured_obj,
        metric_mesh=metric_mesh,
        alignment=alignment,
        effective_plane_exclusion_mm=float(effective_plane_exclusion_mm),
        adaptive_face_area_limit=adaptive_face_area_limit,
        mesh_postprocess=mesh_postprocess,
    )


def _candidate_selection_score(candidate: _ObjectCaptureCandidate) -> float:
    quality = mesh_quality_summary(candidate.metric_mesh)
    transform = candidate.alignment.transform
    inlier_ratio = (
        float(transform.inlier_count) / max(float(transform.total_pair_count), 1.0)
        if transform is not None
        else 0.0
    )
    reprojection = candidate.reprojection or {}
    iou = float(reprojection.get("silhouette_iou_median", 0.0))
    iou_p10 = float(reprojection.get("silhouette_iou_p10", 0.0))
    component_penalty = max(int(quality["connected_components"]) - 1, 0)
    fragmentation = 1.0 - float(quality["largest_component_face_ratio"])
    return float(
        4.0 * iou
        + 2.0 * iou_p10
        + 1.5 * inlier_ratio
        - 1.5 * fragmentation
        - 0.15 * component_penalty
        - 0.0005 * int(quality["boundary_edges"])
        - 0.25 * int(quality["nonmanifold_edges"])
    )


def run_object_capture_pipeline(
    *,
    videos: Sequence[Path],
    photo_directories: Sequence[Path],
    output_dir: Path,
    mat_manifest: Path,
    helper_source: Path,
    helper_binary: Optional[Path],
    detail: str,
    target_fps: float,
    max_frames_per_video: int,
    min_frames_per_video: int,
    min_total_images: int,
    min_sharpness: float,
    min_frame_difference: float,
    min_brightness: float,
    max_brightness: float,
    image_quality: int,
    crop_margin_mm: float,
    plane_exclusion_mm: float,
    z_abs_max_mm: Optional[float],
    min_tagged_frames: int,
    max_face_area_mm2: Optional[float],
    pose_aware_keyframes: bool,
    keyframe_max_reprojection_error_px: float,
    sample_ordering: str,
    feature_sensitivity: str,
    object_masking: bool,
    min_tags_per_frame: int,
    max_pnp_reprojection_error_px: float,
    registration_point_count: int,
    prepare_only: bool = False,
) -> Optional[ObjectCaptureResult]:
    image_dir = output_dir / "object_capture_images"
    prepared = prepare_object_capture_inputs(
        videos=videos,
        photo_directories=photo_directories,
        image_dir=image_dir,
        target_fps=target_fps,
        max_frames_per_video=max_frames_per_video,
        min_frames_per_video=min_frames_per_video,
        min_sharpness=min_sharpness,
        min_frame_difference=min_frame_difference,
        min_brightness=min_brightness,
        max_brightness=max_brightness,
        image_quality=image_quality,
        min_total_images=min_total_images,
        mat_manifest=mat_manifest,
        pose_aware_keyframes=pose_aware_keyframes,
        keyframe_max_reprojection_error_px=keyframe_max_reprojection_error_px,
    )
    prepared_report_path = output_dir / "prepared_inputs.json"
    prepared_report_path.write_text(
        json.dumps(asdict(prepared), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if prepare_only:
        return None

    binary = helper_binary
    if binary is None:
        binary = compile_object_capture_helper(
            helper_source,
            output_dir / "bin" / "object_capture_helper",
        )
    elif not binary.exists():
        raise FileNotFoundError("Object Capture helper does not exist: %s" % binary)

    resolved_sample_ordering = sample_ordering
    if resolved_sample_ordering == "auto":
        resolved_sample_ordering = (
            "sequential"
            if len(videos) == 1 and not photo_directories
            else "unordered"
        )
    candidates_root = output_dir / "object_capture_candidates"
    unmasked = _process_object_capture_candidate(
        name="unmasked",
        binary=binary,
        image_dir=image_dir,
        workspace=candidates_root / "unmasked",
        mat_manifest=mat_manifest,
        detail=detail,
        sample_ordering=resolved_sample_ordering,
        feature_sensitivity=feature_sensitivity,
        object_masking=False,
        crop_margin_mm=crop_margin_mm,
        plane_exclusion_mm=plane_exclusion_mm,
        z_abs_max_mm=z_abs_max_mm,
        min_tagged_frames=min_tagged_frames,
        min_tags_per_frame=min_tags_per_frame,
        max_pnp_reprojection_error_px=max_pnp_reprojection_error_px,
        max_face_area_mm2=max_face_area_mm2,
    )
    candidates = [unmasked]
    unmasked_transform = unmasked.alignment.transform
    assert unmasked_transform is not None
    mask_dir = output_dir / "object_masks"
    mask_report = build_object_masks_from_mesh(
        mesh=unmasked.metric_mesh,
        image_dir=image_dir,
        camera_predictions_path=unmasked.camera_predictions,
        output_dir=mask_dir,
        scale=float(unmasked_transform.scale),
        rotation=np.asarray(unmasked_transform.rotation, dtype=np.float64),
        translation=np.asarray(unmasked_transform.translation, dtype=np.float64),
        refine_with_grabcut=True,
    )
    (output_dir / "object_mask_report.json").write_text(
        json.dumps(mask_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    apple_mask_error = None
    mask_selection_report = None
    if object_masking:
        try:
            selected_names, mask_selection_report = select_mask_aware_views(
                camera_predictions_path=unmasked.camera_predictions,
                mask_report=mask_report,
                maximum_images=min(60, prepared.total_images),
                minimum_images=min(30, prepared.total_images),
            )
            apple_image_dir = candidates_root / "apple_mask_inputs"
            apple_image_dir.mkdir(parents=True, exist_ok=True)
            for name in selected_names:
                shutil.copy2(image_dir / name, apple_image_dir / name)
            apple_masked = _process_object_capture_candidate(
                name="apple_masked",
                binary=binary,
                image_dir=apple_image_dir,
                workspace=candidates_root / "apple_masked",
                mat_manifest=mat_manifest,
                detail=detail,
                sample_ordering=(
                    "sequential"
                    if resolved_sample_ordering == "sequential"
                    else "unordered"
                ),
                feature_sensitivity=feature_sensitivity,
                object_masking=True,
                crop_margin_mm=crop_margin_mm,
                plane_exclusion_mm=plane_exclusion_mm,
                z_abs_max_mm=z_abs_max_mm,
                min_tagged_frames=min(
                    min_tagged_frames, max(6, len(selected_names) // 4)
                ),
                min_tags_per_frame=min_tags_per_frame,
                max_pnp_reprojection_error_px=max_pnp_reprojection_error_px,
                max_face_area_mm2=max_face_area_mm2,
            )
            candidates.append(apple_masked)
        except Exception as exc:
            apple_mask_error = str(exc)

    for candidate in candidates:
        candidate_transform = candidate.alignment.transform
        assert candidate_transform is not None
        candidate.reprojection = evaluate_mesh_reprojection(
            mesh=candidate.metric_mesh,
            image_dir=candidate.image_dir,
            mask_dir=mask_dir,
            camera_predictions_path=candidate.camera_predictions,
            scale=float(candidate_transform.scale),
            rotation=np.asarray(candidate_transform.rotation, dtype=np.float64),
            translation=np.asarray(candidate_transform.translation, dtype=np.float64),
        )
        candidate.selection_score = _candidate_selection_score(candidate)
    selected_candidate = max(candidates, key=lambda item: float(item.selection_score or -1e9))
    metric_mesh = selected_candidate.metric_mesh
    alignment = selected_candidate.alignment
    effective_plane_exclusion_mm = selected_candidate.effective_plane_exclusion_mm
    adaptive_face_area_limit = selected_candidate.adaptive_face_area_limit
    mesh_postprocess_report = selected_candidate.mesh_postprocess
    raw_model_directory = selected_candidate.raw_model_directory
    raw_obj = selected_candidate.raw_obj
    raw_points = selected_candidate.raw_points
    poses_json = selected_candidate.poses_json
    camera_predictions = selected_candidate.camera_predictions
    clean_cloud = output_dir / "object_clean.ply"
    shutil.copy2(selected_candidate.clean_cloud, clean_cloud)
    textured_directory = output_dir / "textured_model"
    shutil.copytree(selected_candidate.textured_obj.parent, textured_directory, dirs_exist_ok=True)
    textured_obj = textured_directory / selected_candidate.textured_obj.name
    textured_mesh_report = rewrite_textured_obj_to_match_mesh(textured_obj, metric_mesh)
    candidate_report = {
        "selected": selected_candidate.name,
        "apple_mask_error": apple_mask_error,
        "mask_aware_selection": mask_selection_report,
        "candidates": [
            {
                "name": candidate.name,
                "selection_score": candidate.selection_score,
                "mesh": mesh_quality_summary(candidate.metric_mesh),
                "mat_alignment": candidate.alignment.to_dict(),
                "mesh_postprocess": candidate.mesh_postprocess,
                "reprojection": candidate.reprojection,
            }
            for candidate in candidates
        ],
    }
    (output_dir / "object_capture_candidate_report.json").write_text(
        json.dumps(candidate_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    mesh_postprocess_path = output_dir / "mesh_postprocess.json"
    mesh_postprocess_path.write_text(
        json.dumps(mesh_postprocess_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    object_frame_report = foundationpose_frame_from_mat(
        metric_mesh,
        mesh_postprocess_report,
        mat_plane_z_mm=0.0,
    )
    object_frame_path = output_dir / "object_frame.json"
    object_frame_path.write_text(
        json.dumps(object_frame_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    mesh_ply = output_dir / "object_mesh.ply"
    write_mesh_ply(
        mesh_ply,
        metric_mesh,
        comments=[
            "Object Capture mesh in modeling-mat millimetres",
            "FoundationPose transform sidecar: object_frame.json",
        ],
    )
    foundationpose_mesh = transform_mesh_matrix(
        metric_mesh,
        np.asarray(object_frame_report["T_foundationpose_from_mesh"], dtype=np.float64),
    )
    foundationpose_mesh_ply = output_dir / "object_mesh_foundationpose_preview.ply"
    write_mesh_ply(
        foundationpose_mesh_ply,
        foundationpose_mesh,
        comments=["Preview of object_mesh.ply transformed into the FoundationPose object frame; millimetres"],
    )

    mesh_quality = mesh_quality_summary(metric_mesh)
    registration_mesh = largest_connected_component(metric_mesh)
    registration_ply: Optional[Path] = None
    registration_points = np.zeros((0, 3), dtype=np.float32)
    if mesh_quality["largest_component_face_ratio"] >= 0.85:
        registration_points, registration_normals = sample_mesh_surface(
            registration_mesh,
            count=registration_point_count,
            seed=0,
        )
        registration_ply = output_dir / "object_registration.ply"
        write_points_normals_ply(
            registration_ply,
            registration_points,
            registration_normals,
            comments=[
                "Area-weighted samples from the largest Object Capture mesh component",
                "Coordinates are modeling-mat millimetres",
            ],
        )
    issues = []
    severe_issues = []
    if mesh_quality["faces"] < 1000:
        issues.append("mesh_has_too_few_faces")
    if mesh_quality["largest_component_face_ratio"] < 0.85:
        severe_issues.append("mesh_is_fragmented")
    if mesh_quality["nonmanifold_edges"] > 0:
        issues.append("mesh_has_nonmanifold_edges")
    transform_report = alignment.transform
    inlier_ratio = float(transform_report.inlier_count) / max(
        float(transform_report.total_pair_count), 1.0
    )
    if transform_report.residual_mean_mm > 5.0:
        issues.append("mat_alignment_mean_residual_above_5mm")
    if transform_report.residual_max_mm > 12.0:
        issues.append("mat_alignment_max_residual_above_12mm")
    if inlier_ratio < 0.8:
        severe_issues.append("mat_alignment_inlier_ratio_below_0_8")
    selected_reprojection = selected_candidate.reprojection or {}
    if selected_reprojection.get("status") == "complete":
        if float(selected_reprojection.get("silhouette_iou_median", 0.0)) < 0.55:
            severe_issues.append("mesh_silhouette_iou_below_0_55")
        elif float(selected_reprojection.get("silhouette_iou_p10", 0.0)) < 0.5:
            issues.append("mesh_silhouette_iou_p10_below_0_5")
    else:
        issues.append("mesh_reprojection_quality_unavailable")
    if textured_mesh_report["texture_coverage_face_ratio"] < 0.8:
        issues.append("textured_face_coverage_below_0_8")
    quality_status = "fail" if severe_issues else ("warning" if issues else "pass")
    quality = {
        "status": quality_status,
        "issues": severe_issues + issues,
        "automatic_install_allowed": quality_status == "pass",
        "mesh": mesh_quality,
        "mesh_postprocess": mesh_postprocess_report,
        "foundationpose_frame": object_frame_report,
        "textured_mesh": textured_mesh_report,
        "reprojection": selected_reprojection,
        "object_capture_candidates": candidate_report,
        "registration_component": mesh_quality_summary(registration_mesh),
        "registration_point_count": int(len(registration_points)),
        "mat_alignment_inlier_ratio": inlier_ratio,
        "effective_plane_exclusion_mm": float(effective_plane_exclusion_mm),
        "effective_max_face_area_mm2": (
            float(adaptive_face_area_limit)
            if adaptive_face_area_limit is not None
            else None
        ),
    }

    return ObjectCaptureResult(
        input_images=prepared,
        raw_model_directory=str(raw_model_directory),
        raw_obj=str(raw_obj),
        raw_point_cloud=str(raw_points),
        poses_json=str(poses_json),
        camera_predictions=str(camera_predictions),
        clean_point_cloud=str(clean_cloud),
        mesh_ply=str(mesh_ply),
        foundationpose_mesh_ply=str(foundationpose_mesh_ply),
        object_frame=str(object_frame_path),
        mesh_postprocess=str(mesh_postprocess_path),
        textured_obj=str(textured_obj),
        mat_alignment=alignment.to_dict(),
        configuration={
            "detail": detail,
            "sample_ordering": resolved_sample_ordering,
            "feature_sensitivity": feature_sensitivity,
            "object_masking": (
                "baseline_plus_apple_candidate" if object_masking else "off"
            ),
            "selected_object_capture_candidate": selected_candidate.name,
            "pose_aware_keyframes": bool(pose_aware_keyframes),
        },
        registration_point_cloud=(str(registration_ply) if registration_ply else None),
        quality=quality,
    )
