from __future__ import annotations

import math
import json
import sys
import threading
from pathlib import Path
from typing import Any

from .confidence import combine_confidence, geometric_quality, temporal_quality
from .object_registry import ServiceObjectRegistry
from .object_registry import ServiceObjectTemplate
from .schemas import EstimateRequest, RGBDRequest, ServiceObject
from .yoloe_client import YoloeGroundingClient


class FoundationPoseUnavailable(RuntimeError):
    pass


class FoundationPoseRunner:
    """GPU-side adapter for NVlabs/FoundationPose.

    Keep this service process on the GPU machine. The agent should only call
    the service endpoint and should not import FoundationPose directly.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.foundationpose_config = config.get("foundationpose", {})
        self.repo_path = Path(self.foundationpose_config.get("repo_path", "third_party/FoundationPose"))
        self.weights_root = Path(self.foundationpose_config.get("weights_root", "/data/models/foundationpose/weights"))
        self.mesh_root = Path(self.foundationpose_config.get("object_mesh_root", "/data/models/foundationpose/object_meshes"))
        self.refine_iterations = int(self.foundationpose_config.get("refine_iterations", 5))
        self.enable_tracking = bool(self.foundationpose_config.get("enable_tracking", False))
        self.default_depth_scale_m_per_unit = float(
            self.foundationpose_config.get(
                "default_depth_scale_m_per_unit",
                self.foundationpose_config.get("default_depth_scale", 0.001),
            )
        )
        self.min_depth_m = float(
            self.foundationpose_config.get(
                "min_depth_m",
                0.001 * float(self.foundationpose_config.get("min_depth_mm", 50.0)),
            )
        )
        if "max_depth_m" in self.foundationpose_config:
            max_depth = self.foundationpose_config.get("max_depth_m")
            self.max_depth_m = float(max_depth) if max_depth is not None else None
        else:
            max_depth_mm = self.foundationpose_config.get("max_depth_mm", None)
            self.max_depth_m = float(max_depth_mm) * 0.001 if max_depth_mm is not None else None
        self.mask_strategy = str(self.foundationpose_config.get("mask_strategy", "depth_foreground"))
        self.require_masks = bool(self.foundationpose_config.get("require_masks", False))
        self.quality_config = dict(self.foundationpose_config.get("quality", {}))
        if "accept_threshold" not in self.quality_config:
            self.quality_config["accept_threshold"] = float(
                self.foundationpose_config.get("score_threshold", 0.7)
            )
        self.camera_to_output_pose = self.foundationpose_config.get("camera_to_output_pose")
        grounding_config = dict(config.get("grounding", {}))
        self.grounding_client = (
            YoloeGroundingClient(grounding_config)
            if grounding_config.get("enabled", False)
            else None
        )
        self.registry = ServiceObjectRegistry.from_config(config)
        self._runtime: dict[str, Any] | None = None
        self._estimators: dict[str, Any] = {}
        self._meshes: dict[str, Any] = {}
        self._tracking_scenes: dict[str, str] = {}
        self._quality_history: dict[tuple[str, str], Any] = {}
        self._lock = threading.Lock()

    def estimate(self, request: EstimateRequest) -> list[ServiceObject]:
        self._validate_runtime_assets()
        if request.rgbd is None:
            raise FoundationPoseUnavailable("FoundationPose requires an rgbd payload.")
        selected_templates = self.registry.select(request.target_queries)
        rgbd = request.rgbd
        detector_used = False
        if self.grounding_client is not None and not rgbd.masks:
            if not request.target_queries:
                raise FoundationPoseUnavailable(
                    "Planner target_queries are required when YOLOE must generate the mask"
                )
            try:
                rgbd = self.grounding_client.ground(
                    rgbd,
                    [template.name for template in selected_templates],
                )
                detector_used = True
            except Exception as exc:
                raise FoundationPoseUnavailable(str(exc)) from exc
        rgb = self._prepare_rgb(rgbd.rgb)
        depth = self._prepare_depth(rgbd)
        K = self._camera_matrix(rgbd)
        objects: list[ServiceObject] = []
        with self._lock:
            for template in selected_templates:
                if detector_used and template.name not in rgbd.masks:
                    continue
                mesh_path = template.resolved_mesh_path(self.mesh_root)
                if mesh_path is None or not mesh_path.exists():
                    raise FoundationPoseUnavailable(f"missing object mesh file for {template.name}: {mesh_path}")
                mask = self._mask_for_template(rgbd, template, depth.shape)
                mesh_transform, mesh_transform_path = self._mesh_transform(template, mesh_path)
                mesh_scale_to_meters = self._mesh_scale_to_meters(mesh_transform_path)
                pose_matrix, pose_mode, estimator, mesh, cache_key = self._estimate_pose(
                    template,
                    mesh_path,
                    mesh_transform,
                    mesh_transform_path,
                    mesh_scale_to_meters,
                    request.scene_id,
                    rgb,
                    depth,
                    mask,
                    K,
                )
                detection_metadata = self._detection_metadata(rgbd, template)
                quality = self._pose_quality(
                    template=template,
                    detection_metadata=detection_metadata,
                    scene_id=request.scene_id,
                    cache_key=cache_key,
                    pose_matrix=pose_matrix,
                    estimator=estimator,
                    mesh=mesh,
                    mask=mask,
                    depth=depth,
                    K=K,
                )
                pose_dict, frame_id, frame_metadata = self._output_pose(pose_matrix, request)
                metadata = {
                    "source": "foundationpose",
                    "mesh_path": str(mesh_path),
                    "camera_frame": rgbd.camera_info.frame_id,
                    "mask_strategy": self.mask_strategy if not rgbd.masks else "provided_mask",
                    "foundationpose_internal_units": "metres",
                    "mesh_scale_to_foundationpose": mesh_scale_to_meters,
                    "output_translation_units": "metres",
                    "mesh_transform_applied": mesh_transform_path is not None,
                    "mesh_transform_path": str(mesh_transform_path) if mesh_transform_path else None,
                    "pose_mode": pose_mode,
                    "foundationpose_candidate_score_used_as_confidence": False,
                    **quality["metadata"],
                    **frame_metadata,
                }
                objects.append(
                    ServiceObject(
                        name=template.name,
                        frame_id=frame_id,
                        confidence=quality["confidence"],
                        pose=pose_dict,
                        skills=list(template.skills),
                        roles=list(template.roles),
                        metadata=metadata,
                    )
                )
        return objects

    def objects(self) -> list[dict[str, Any]]:
        return self.registry.to_dicts()

    def models(self) -> dict[str, Any]:
        return {
            "foundationpose_repo_ready": self.repo_path.exists(),
            "weights_ready": self.weights_root.exists(),
            "mesh_root_ready": self.mesh_root.exists(),
            "repo_path": str(self.repo_path),
            "weights_root": str(self.weights_root),
            "object_mesh_root": str(self.mesh_root),
        }

    def _validate_runtime_assets(self) -> None:
        missing = []
        if not self.repo_path.exists():
            missing.append(f"repo_path={self.repo_path}")
        if not self.weights_root.exists():
            missing.append(f"weights_root={self.weights_root}")
        if not self.mesh_root.exists():
            missing.append(f"object_mesh_root={self.mesh_root}")
        repo_weights = self.repo_path / "weights"
        if self.weights_root.exists() and not repo_weights.exists():
            missing.append(f"repo_weights_symlink={repo_weights}")
        if missing:
            raise FoundationPoseUnavailable(
                "FoundationPose service is not ready. Missing: " + ", ".join(missing)
            )

    def _estimate_pose(
        self,
        template: ServiceObjectTemplate,
        mesh_path: Path,
        mesh_transform,
        mesh_transform_path: Path | None,
        mesh_scale_to_meters: float,
        scene_id: str | None,
        rgb,
        depth,
        mask,
        K,
    ):
        runtime = self._load_runtime()
        cache_key = "%s|%s|%.12g" % (
            mesh_path,
            mesh_transform_path or "identity",
            mesh_scale_to_meters,
        )
        estimator = self._estimators.get(cache_key)
        if estimator is None:
            mesh = runtime["trimesh"].load(mesh_path, force="mesh")
            if getattr(mesh, "is_empty", False):
                raise FoundationPoseUnavailable(f"object mesh is empty: {mesh_path}")
            if mesh_transform is not None:
                mesh.apply_transform(mesh_transform)
            mesh.apply_scale(mesh_scale_to_meters)
            estimator = runtime["FoundationPose"](
                model_pts=mesh.vertices,
                model_normals=mesh.vertex_normals,
                mesh=mesh,
                scorer=runtime["ScorePredictor"](),
                refiner=runtime["PoseRefinePredictor"](),
                glctx=runtime["dr"].RasterizeCudaContext(),
                debug=0,
            )
            estimator.diameter = float(estimator.diameter)
            self._estimators[cache_key] = estimator
            self._meshes[cache_key] = mesh
        mesh = self._meshes.get(cache_key)
        if (
            self.enable_tracking
            and scene_id
            and self._tracking_scenes.get(cache_key) == scene_id
            and getattr(estimator, "pose_last", None) is not None
        ):
            pose = estimator.track_one(
                K=K,
                rgb=rgb,
                depth=depth,
                iteration=self.refine_iterations,
            )
            return pose, "track", estimator, mesh, cache_key
        pose = estimator.register(
            K=K,
            rgb=rgb,
            depth=depth,
            ob_mask=mask,
            iteration=self.refine_iterations,
        )
        if self.enable_tracking and scene_id:
            self._tracking_scenes[cache_key] = scene_id
        else:
            self._tracking_scenes.pop(cache_key, None)
        return pose, "register", estimator, mesh, cache_key

    def _detection_metadata(
        self,
        rgbd: RGBDRequest,
        template: ServiceObjectTemplate,
    ) -> dict[str, Any]:
        metadata = {
            str(name).lower(): value for name, value in rgbd.detection_metadata.items()
        }.get(template.name.lower(), {})
        return dict(metadata) if isinstance(metadata, dict) else {}

    def _pose_quality(
        self,
        *,
        template: ServiceObjectTemplate,
        detection_metadata: dict[str, Any],
        scene_id: str | None,
        cache_key: str,
        pose_matrix,
        estimator,
        mesh,
        mask,
        depth,
        K,
    ) -> dict[str, Any]:
        np = self._load_runtime()["np"]
        diameter_m = float(getattr(estimator, "diameter", 0.0))
        if mesh is None:
            geometry = {
                "silhouette_iou": 0.0,
                "depth_score": None,
                "depth_median_abs_error_m": None,
                "depth_inlier_fraction": None,
                "visible_depth_fraction": 0.0,
                "rendered_pixels": 0,
                "intersection_pixels": 0,
            }
        else:
            geometry = geometric_quality(
                mesh.vertices,
                mesh.faces,
                pose_matrix,
                K,
                mask,
                depth,
                diameter_m,
                self.quality_config,
            )

        history_key = (cache_key, str(scene_id)) if scene_id else None
        previous_pose = self._quality_history.get(history_key) if history_key else None
        temporal = temporal_quality(
            previous_pose,
            pose_matrix,
            diameter_m,
            self.quality_config,
        )
        if history_key:
            self._quality_history[history_key] = np.asarray(pose_matrix, dtype=np.float64).copy()

        detection_confidence = detection_metadata.get(
            "confidence",
            detection_metadata.get(
                "detection_confidence",
                self.quality_config.get("unknown_detection_confidence", 0.5),
            ),
        )
        geometry_valid = detection_metadata.get("geometry_valid")
        if geometry_valid is None and isinstance(detection_metadata.get("geometry"), dict):
            geometry_valid = detection_metadata["geometry"].get("valid")
        if geometry_valid is not None:
            geometry_valid = bool(geometry_valid)
        depth_reliability = detection_metadata.get(
            "depth_reliability", template.metadata.get("depth_reliability", 1.0)
        )
        orientation_reliability = detection_metadata.get(
            "orientation_reliability", template.metadata.get("orientation_reliability", 1.0)
        )
        combined = combine_confidence(
            detection_confidence,
            geometry,
            temporal,
            self.quality_config,
            geometry_valid=geometry_valid,
            depth_reliability=depth_reliability,
            orientation_reliability=orientation_reliability,
        )
        metadata = {
            **combined,
            "pose_silhouette_iou": geometry["silhouette_iou"],
            "depth_consistency": geometry["depth_score"],
            "depth_median_abs_error_m": geometry["depth_median_abs_error_m"],
            "depth_inlier_fraction": geometry["depth_inlier_fraction"],
            "visible_depth_fraction": geometry["visible_depth_fraction"],
            "rendered_mask_pixels": geometry["rendered_pixels"],
            "pose_mask_intersection_pixels": geometry["intersection_pixels"],
            "temporal_consistency": temporal["score"],
            "temporal_translation_delta_m": temporal["translation_delta_m"],
            "temporal_rotation_delta_deg": temporal["rotation_delta_deg"],
            "detection_source": detection_metadata.get("source", "unspecified"),
        }
        for key in (
            "planner_text_prompt",
            "selected_mode",
            "selected_prompt",
            "raw_yoloe_score",
            "agreement_modes",
        ):
            if key in detection_metadata:
                metadata[key] = detection_metadata[key]
        return {"confidence": combined["confidence"], "metadata": metadata}

    def _mesh_transform(
        self,
        template: ServiceObjectTemplate,
        mesh_path: Path,
    ):
        transform_path = template.resolved_mesh_transform_path(self.mesh_root)
        if transform_path is None:
            return None, None
        if not transform_path.is_file():
            raise FoundationPoseUnavailable(
                f"missing mesh transform file for {template.name}: {transform_path}"
            )
        try:
            payload = json.loads(transform_path.read_text(encoding="utf-8"))
            matrix = payload.get("T_foundationpose_from_mesh", payload)
            np = self._load_runtime()["np"]
            transform = np.asarray(matrix, dtype=np.float64)
        except Exception as exc:
            raise FoundationPoseUnavailable(
                f"invalid mesh transform for {template.name}: {transform_path}: {exc}"
            ) from exc
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise FoundationPoseUnavailable(
                f"mesh transform for {template.name} must be a finite 4x4 matrix: {transform_path}"
            )
        rotation = transform[:3, :3]
        if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise FoundationPoseUnavailable(
                f"mesh transform for {template.name} has an invalid homogeneous row: {transform_path}"
            )
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=1e-5
        ):
            raise FoundationPoseUnavailable(
                f"mesh transform for {template.name} must be a right-handed rigid transform without scale: {transform_path}"
            )
        return transform, transform_path

    def _mesh_scale_to_meters(self, transform_path: Path | None) -> float:
        configured = self.foundationpose_config.get("default_mesh_scale_to_meters", 1.0)
        if transform_path is None:
            return float(configured)
        try:
            payload = json.loads(transform_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FoundationPoseUnavailable(
                f"invalid mesh unit metadata: {transform_path}: {exc}"
            ) from exc
        explicit = payload.get("mesh_scale_to_foundationpose")
        if explicit is not None:
            scale = float(explicit)
        else:
            units = str(payload.get("mesh_units", "")).strip().lower()
            scales = {
                "metre": 1.0,
                "metres": 1.0,
                "meter": 1.0,
                "meters": 1.0,
                "millimetre": 0.001,
                "millimetres": 0.001,
                "millimeter": 0.001,
                "millimeters": 0.001,
                "centimetre": 0.01,
                "centimetres": 0.01,
                "centimeter": 0.01,
                "centimeters": 0.01,
            }
            if units not in scales:
                raise FoundationPoseUnavailable(
                    f"unsupported or missing mesh_units in {transform_path}: {units!r}"
                )
            scale = scales[units]
        if not math.isfinite(scale) or scale <= 0.0:
            raise FoundationPoseUnavailable(
                f"mesh scale must be finite and positive: {transform_path}: {scale}"
            )
        return scale

    def _load_runtime(self) -> dict[str, Any]:
        if self._runtime is not None:
            return self._runtime
        sys.path.insert(0, str(self.repo_path))
        try:
            import numpy as np
            import nvdiffrast.torch as dr
            import trimesh
            from estimater import FoundationPose
            from learning.training.predict_pose_refine import PoseRefinePredictor
            from learning.training.predict_score import ScorePredictor
        except Exception as exc:  # pragma: no cover - depends on GPU runtime
            raise FoundationPoseUnavailable(f"failed to import FoundationPose runtime: {exc}") from exc
        self._runtime = {
            "np": np,
            "trimesh": trimesh,
            "dr": dr,
            "FoundationPose": FoundationPose,
            "PoseRefinePredictor": PoseRefinePredictor,
            "ScorePredictor": ScorePredictor,
        }
        return self._runtime

    def _prepare_rgb(self, rgb):
        np = self._load_runtime()["np"]
        array = np.asarray(rgb)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        if array.ndim != 3 or array.shape[2] not in {3, 4}:
            raise FoundationPoseUnavailable(f"RGB image must have shape HxWx3 or HxWx4, got {array.shape}")
        if array.shape[2] == 4:
            array = array[..., :3]
        if array.dtype != np.uint8:
            if array.max(initial=0) <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(array)

    def _prepare_depth(self, rgbd: RGBDRequest):
        np = self._load_runtime()["np"]
        depth = np.asarray(rgbd.depth)
        if depth.ndim != 2:
            raise FoundationPoseUnavailable(f"depth image must have shape HxW, got {depth.shape}")
        if np.issubdtype(depth.dtype, np.integer):
            scale = rgbd.camera_info.depth_scale
            if scale == 1.0:
                scale = self.default_depth_scale_m_per_unit
            depth = depth.astype(np.float32) * float(scale)
        else:
            depth = depth.astype(np.float32)
            depth = depth * float(rgbd.camera_info.depth_scale)
        return np.ascontiguousarray(depth)

    def _camera_matrix(self, rgbd: RGBDRequest):
        np = self._load_runtime()["np"]
        info = rgbd.camera_info
        return np.array(
            [[info.fx, 0.0, info.cx], [0.0, info.fy, info.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

    def _mask_for_template(self, rgbd: RGBDRequest, template: ServiceObjectTemplate, depth_shape):
        np = self._load_runtime()["np"]
        mask = self._provided_mask(rgbd, template)
        if mask is None:
            if self.require_masks or self.mask_strategy in {"provided", "provided_mask"}:
                raise FoundationPoseUnavailable(f"no mask provided for {template.name}")
            if self.mask_strategy != "depth_foreground":
                raise FoundationPoseUnavailable(f"unsupported mask strategy: {self.mask_strategy}")
            depth = self._prepare_depth(rgbd)
            mask = depth > self.min_depth_m
            if self.max_depth_m is not None:
                mask = mask & (depth < self.max_depth_m)
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = np.squeeze(mask)
        if mask.shape != tuple(depth_shape):
            raise FoundationPoseUnavailable(
                f"mask shape for {template.name} must match depth image: mask={mask.shape} depth={tuple(depth_shape)}"
            )
        return np.ascontiguousarray(mask.astype(bool))

    def _provided_mask(self, rgbd: RGBDRequest, template: ServiceObjectTemplate):
        keys = [template.name]
        masks = {str(key).lower(): value for key, value in rgbd.masks.items()}
        for key in keys:
            mask = masks.get(str(key).lower())
            if mask is not None:
                return mask
        return None

    def _output_pose(self, pose_matrix, request: EstimateRequest) -> tuple[dict[str, float], str, dict[str, Any]]:
        camera_frame = request.rgbd.camera_info.frame_id if request.rgbd else "camera_color_optical_frame"
        output_frame = request.output_frame or camera_frame
        np = self._load_runtime()["np"]
        matrix = np.asarray(pose_matrix, dtype=np.float64).copy()
        metadata: dict[str, Any] = {
            "foundationpose_pose_translation_units": "metres",
            "service_pose_translation_units": "metres",
        }
        if output_frame != camera_frame:
            if self.camera_to_output_pose:
                matrix = _pose_dict_to_matrix(self.camera_to_output_pose) @ matrix
                frame_id = output_frame
                metadata["transform_applied"] = "camera_to_output_pose"
            else:
                frame_id = camera_frame
                metadata["transform_warning"] = (
                    f"requested output_frame={output_frame}, but no camera_to_output_pose is configured"
                )
        else:
            frame_id = camera_frame
        return _matrix_to_pose_dict(matrix), frame_id, metadata


def _pose_dict_to_matrix(pose: dict[str, Any]):
    import numpy as np

    roll = float(pose.get("roll", 0.0))
    pitch = float(pose.get("pitch", 0.0))
    yaw = float(pose.get("yaw", 0.0))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rotation = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = [float(pose.get("x", 0.0)), float(pose.get("y", 0.0)), float(pose.get("z", 0.0))]
    return matrix


def _matrix_to_pose_dict(matrix) -> dict[str, float]:
    import numpy as np

    mat = np.asarray(matrix, dtype=np.float64)
    roll, pitch, yaw = _matrix_to_rpy(mat[:3, :3])
    return {
        "x": float(mat[0, 3]),
        "y": float(mat[1, 3]),
        "z": float(mat[2, 3]),
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
    }


def _matrix_to_rpy(rotation) -> tuple[float, float, float]:
    sy = math.sqrt(rotation[0, 0] * rotation[0, 0] + rotation[1, 0] * rotation[1, 0])
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = math.atan2(-rotation[1, 2], rotation[1, 1])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = 0.0
    return float(roll), float(pitch), float(yaw)


class MockFoundationPoseRunner:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.registry = ServiceObjectRegistry.from_config(config)

    def estimate(self, request: EstimateRequest) -> list[ServiceObject]:
        objects = self.config.get("mock_objects", [])
        queries = {query.lower() for query in request.target_queries}
        selected = []
        for item in objects:
            names = {str(item.get("name", "")).lower()}
            if queries and not (queries & names):
                continue
            metadata = dict(item.get("metadata", {}))
            metadata.setdefault("source", "foundationpose_mock")
            if request.rgbd is not None:
                metadata.setdefault("rgb_shape", list(getattr(request.rgbd.rgb, "shape", [])))
                metadata.setdefault("depth_shape", list(getattr(request.rgbd.depth, "shape", [])))
                metadata.setdefault("camera_frame", request.rgbd.camera_info.frame_id)
            selected.append(
                ServiceObject(
                    name=str(item.get("name", "object")),
                    frame_id=str(item.get("frame_id", request.output_frame)),
                    confidence=float(item.get("confidence", 1.0)),
                    pose=dict(item.get("pose", {})),
                    skills=[str(skill) for skill in item.get("skills", [])],
                    roles=[str(role) for role in item.get("roles", [])],
                    metadata=metadata,
                )
            )
        return selected

    def objects(self) -> list[dict[str, Any]]:
        return self.registry.to_dicts()

    def models(self) -> dict[str, Any]:
        return {
            "mock": True,
            "foundationpose_repo_ready": False,
            "weights_ready": False,
            "mesh_root_ready": False,
        }
