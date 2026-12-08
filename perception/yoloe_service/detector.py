from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .geometry import geometry_check, mask_iou
from .registry import PromptObjectRegistry, RegisteredPromptObject


class YoloeUnavailable(RuntimeError):
    pass


class YoloePromptDetector:
    """Fuse Planner text prompts with registered modeling-frame prompts."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.model_path = str(config.get("model_path", "yoloe-26l-seg.pt"))
        self.imgsz = int(config.get("imgsz", 640))
        self.raw_confidence = float(config.get("raw_confidence", 0.001))
        self.device = config.get("device", 0)
        self.require_geometry = bool(config.get("require_geometry", True))
        self.agreement_iou = float(config.get("agreement_iou", 0.6))
        registry_path = Path(str(config["object_registry_config"])).expanduser()
        self.registry = PromptObjectRegistry.from_file(registry_path)
        self._model = None
        self._mesh_geometry: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def detect(
        self,
        *,
        rgb: np.ndarray,
        depth: np.ndarray,
        camera_info: dict[str, Any],
        target_queries: list[str],
    ) -> dict[str, dict[str, Any]]:
        rgb = self._prepare_rgb(rgb)
        model_image = np.ascontiguousarray(rgb[:, :, ::-1])
        depth_m = np.asarray(depth, dtype=np.float32) * float(camera_info.get("depth_scale", 1.0))
        focal_px = float(np.sqrt(float(camera_info["fx"]) * float(camera_info["fy"])))
        outputs: dict[str, dict[str, Any]] = {}
        with self._lock:
            model = self._load_model()
            for planner_prompt, item in self.registry.select(target_queries):
                candidates = self._text_candidates(model, model_image, planner_prompt)
                candidates.extend(self._visual_candidates(model, model_image, item))
                extents = self._mesh_extents_m(item)
                for candidate in candidates:
                    candidate["geometry"] = geometry_check(
                        candidate["mask"], depth_m, focal_px, extents
                    )
                selected = self._select_candidate(candidates)
                outputs[item.name] = self._output(item, planner_prompt, candidates, selected)
        return outputs

    def models(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "model_ready": Path(self.model_path).is_file(),
            "registered_objects": len(self.registry.objects),
            "loaded": self._model is not None,
        }

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLOE
        except ImportError as exc:
            raise YoloeUnavailable("ultralytics with YOLOE support is not installed") from exc
        self._model = YOLOE(self.model_path)
        return self._model

    def _text_candidates(self, model, rgb: np.ndarray, planner_prompt: str) -> list[dict[str, Any]]:
        text_prompt = planner_prompt.strip().replace("_", " ")
        model.predictor = None
        model.set_classes([text_prompt])
        result = model.predict(
            source=rgb,
            imgsz=self.imgsz,
            conf=self.raw_confidence,
            device=self.device,
            verbose=False,
        )[0]
        return self._result_candidates(result, mode="text", prompt=text_prompt)

    def _visual_candidates(self, model, rgb: np.ndarray, item: RegisteredPromptObject) -> list[dict[str, Any]]:
        manifest_path = item.reference_manifest_path
        if manifest_path is None or not manifest_path.is_file():
            return []
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        candidates: list[dict[str, Any]] = []
        for reference in manifest.get("references", []):
            image_path = manifest_path.parent / str(reference["path"])
            prompt = {
                "bboxes": np.asarray(
                    [reference["visual_prompt_bbox_xyxy"]], dtype=np.float32
                ),
                "cls": np.asarray([0], dtype=np.int64),
            }
            model.predictor = None
            result = model.predict(
                source=rgb,
                refer_image=str(image_path),
                visual_prompts=prompt,
                predictor=YOLOEVPSegPredictor,
                imgsz=self.imgsz,
                conf=self.raw_confidence,
                device=self.device,
                verbose=False,
            )[0]
            candidates.extend(
                self._result_candidates(
                    result,
                    mode="visual",
                    prompt=str(reference.get("view_id", image_path.name)),
                )
            )
        return candidates

    @staticmethod
    def _result_candidates(result, *, mode: str, prompt: str) -> list[dict[str, Any]]:
        if result.boxes is None or result.masks is None:
            return []
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        masks = result.masks.data.detach().cpu().numpy()
        candidates = []
        for box, score, raw_mask in zip(boxes, scores, masks):
            mask = cv2.resize(
                raw_mask.astype(np.float32),
                (result.orig_shape[1], result.orig_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 0.5
            candidates.append(
                {
                    "mode": mode,
                    "prompt": prompt,
                    "raw_score": float(score),
                    "bbox_xyxy": [float(value) for value in box],
                    "mask": mask,
                }
            )
        return candidates

    def _select_candidate(self, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        for candidate in candidates:
            modes = {candidate["mode"]}
            for other in candidates:
                if other is candidate or other["mode"] == candidate["mode"]:
                    continue
                if mask_iou(candidate["mask"], other["mask"]) >= self.agreement_iou:
                    modes.add(other["mode"])
            candidate["agreement_modes"] = sorted(modes)
        eligible = [
            candidate
            for candidate in candidates
            if not self.require_geometry or candidate["geometry"].get("valid", False)
        ]
        if not eligible:
            return None
        return max(
            eligible,
            key=lambda candidate: (
                len(candidate["agreement_modes"]),
                candidate["mode"] == "visual",
                candidate["raw_score"],
            ),
        )

    @staticmethod
    def _output(
        item: RegisteredPromptObject,
        planner_prompt: str,
        candidates: list[dict[str, Any]],
        selected: dict[str, Any] | None,
    ) -> dict[str, Any]:
        summaries = [
            {key: value for key, value in candidate.items() if key != "mask"}
            for candidate in candidates
        ]
        if selected is None:
            return {
                "accepted": False,
                "planner_text_prompt": planner_prompt,
                "source": "yoloe_text_visual_rgbd",
                "candidates": summaries,
            }
        agreement = len(selected["agreement_modes"])
        return {
            "accepted": True,
            "mask": selected["mask"],
            "confidence": 0.95 if agreement >= 2 else 0.80,
            "confidence_kind": "geometry_gated_prompt_agreement_not_probability",
            "geometry_valid": bool(selected["geometry"].get("valid")),
            "source": "yoloe_text_visual_rgbd",
            "planner_text_prompt": planner_prompt,
            "selected_mode": selected["mode"],
            "selected_prompt": selected["prompt"],
            "raw_yoloe_score": selected["raw_score"],
            "bbox_xyxy": selected["bbox_xyxy"],
            "geometry": selected["geometry"],
            "agreement_modes": selected["agreement_modes"],
            "candidates": summaries,
            "mesh_path": str(item.mesh_path),
        }

    def _mesh_extents_m(self, item: RegisteredPromptObject) -> np.ndarray:
        cached = self._mesh_geometry.get(item.name)
        if cached is not None:
            return cached
        try:
            import trimesh
        except ImportError as exc:
            raise YoloeUnavailable("trimesh is required for RGB-D geometry checks") from exc
        mesh = trimesh.load_mesh(item.mesh_path, process=False)
        scale = 1.0
        if item.mesh_transform_path and item.mesh_transform_path.is_file():
            transform = json.loads(item.mesh_transform_path.read_text(encoding="utf-8"))
            scale = float(transform.get("mesh_scale_to_foundationpose", 1.0))
        extents = np.asarray(mesh.extents, dtype=np.float64) * scale
        self._mesh_geometry[item.name] = extents
        return extents

    @staticmethod
    def _prepare_rgb(rgb: np.ndarray) -> np.ndarray:
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError("YOLOE requires an HxWx3 RGB image")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image[:, :, :3]
