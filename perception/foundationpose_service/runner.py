from __future__ import annotations

import math
import sys
import threading
from pathlib import Path
from typing import Any

from .object_registry import ServiceObjectRegistry
from .object_registry import ServiceObjectTemplate
from .schemas import EstimateRequest, RGBDRequest, ServiceObject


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
        self.default_depth_scale = float(self.foundationpose_config.get("default_depth_scale", 0.001))
        self.min_depth_m = float(self.foundationpose_config.get("min_depth_m", 0.05))
        max_depth = self.foundationpose_config.get("max_depth_m", None)
        self.max_depth_m = float(max_depth) if max_depth is not None else None
        self.mask_strategy = str(self.foundationpose_config.get("mask_strategy", "depth_foreground"))
        self.require_masks = bool(self.foundationpose_config.get("require_masks", False))
        self.default_confidence = float(self.foundationpose_config.get("default_confidence", 1.0))
        self.camera_to_output_pose = self.foundationpose_config.get("camera_to_output_pose")
        self.registry = ServiceObjectRegistry.from_config(config)
        self._runtime: dict[str, Any] | None = None
        self._estimators: dict[str, Any] = {}
        self._lock = threading.Lock()

    def estimate(self, request: EstimateRequest) -> list[ServiceObject]:
        self._validate_runtime_assets()
        if request.rgbd is None:
            raise FoundationPoseUnavailable("FoundationPose requires an rgbd payload.")
        rgb = self._prepare_rgb(request.rgbd.rgb)
        depth = self._prepare_depth(request.rgbd)
        K = self._camera_matrix(request.rgbd)
        objects: list[ServiceObject] = []
        with self._lock:
            for template in self.registry.select(request.target_queries):
                mesh_path = template.resolved_mesh_path(self.mesh_root)
                if mesh_path is None or not mesh_path.exists():
                    raise FoundationPoseUnavailable(f"missing object mesh file for {template.name}: {mesh_path}")
                mask = self._mask_for_template(request.rgbd, template, depth.shape)
                pose_matrix = self._estimate_pose(template, mesh_path, rgb, depth, mask, K)
                pose_dict, frame_id, frame_metadata = self._output_pose(pose_matrix, request)
                metadata = {
                    "source": "foundationpose",
                    "mesh_path": str(mesh_path),
                    "camera_frame": request.rgbd.camera_info.frame_id,
                    "mask_strategy": self.mask_strategy if not request.rgbd.masks else "provided_mask",
                    **frame_metadata,
                }
                objects.append(
                    ServiceObject(
                        name=template.name,
                        frame_id=frame_id,
                        confidence=self.default_confidence,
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

    def _estimate_pose(self, template: ServiceObjectTemplate, mesh_path: Path, rgb, depth, mask, K):
        runtime = self._load_runtime()
        estimator = self._estimators.get(str(mesh_path))
        if estimator is None:
            mesh = runtime["trimesh"].load(mesh_path, force="mesh")
            if getattr(mesh, "is_empty", False):
                raise FoundationPoseUnavailable(f"object mesh is empty: {mesh_path}")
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
            self._estimators[str(mesh_path)] = estimator
        return estimator.register(
            K=K,
            rgb=rgb,
            depth=depth,
            ob_mask=mask,
            iteration=self.refine_iterations,
        )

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
                scale = self.default_depth_scale
            depth = depth.astype(np.float32) * float(scale)
        else:
            depth = depth.astype(np.float32)
            if rgbd.camera_info.depth_scale != 1.0:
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
        matrix = pose_matrix
        metadata: dict[str, Any] = {}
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
