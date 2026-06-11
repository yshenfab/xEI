"""Main world grounding pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import List, Optional, Sequence
from uuid import uuid4

from .detectors import ObjectDetector
from .pose_estimators import PoseEstimator
from .relations import RelationInferer
from .safety import SafetyChecker
from .schemas import (
    ObjectInstance,
    ObjectTemplate,
    RGBDFrame,
    WorldState,
    find_template,
    normalize_queries,
)
from .tf_utils import FrameTransformer


@dataclass
class WorldGroundingConfig:
    output_frame: str = "base_link"
    scene_id_prefix: str = "scene"
    max_detections: int = 20
    min_detection_confidence: float = 0.25
    include_relations: bool = True


@dataclass
class WorldGrounding:
    """Convert RGB-D observations into a structured WorldState."""

    detector: ObjectDetector
    pose_estimator: PoseEstimator
    frame_transformer: FrameTransformer
    safety_checker: SafetyChecker
    templates: List[ObjectTemplate] = field(default_factory=list)
    relation_inferer: RelationInferer = field(default_factory=RelationInferer)
    config: WorldGroundingConfig = field(default_factory=WorldGroundingConfig)

    def ground(
        self,
        frame: RGBDFrame,
        target_queries: Optional[Sequence[str]] = None,
        scene_id: Optional[str] = None,
    ) -> WorldState:
        """Run detection, pose estimation, frame transform, and validation."""

        queries = normalize_queries(target_queries)
        detections = self.detector.detect(frame, queries)
        detections = [
            detection
            for detection in detections
            if detection.confidence >= self.config.min_detection_confidence
        ][: self.config.max_detections]

        objects: List[ObjectInstance] = []
        for index, detection in enumerate(detections, start=1):
            template = find_template(self.templates, detection.label)
            estimate = self.pose_estimator.estimate(frame, detection, template)
            transformed_pose = self.frame_transformer.transform_pose(
                estimate.pose,
                self.config.output_frame,
            )

            label = template.label if template else detection.label
            skills = list(template.skills if template else [])
            roles = list(template.roles if template else [])
            instance = ObjectInstance(
                id=self._make_object_id(label, index),
                label=label,
                skills=skills,
                roles=roles,
                confidence=min(detection.confidence, estimate.confidence),
                pose=transformed_pose,
                bbox_2d=detection.bbox_2d,
                bbox_3d=estimate.bbox_3d,
                graspable=bool({"pick_up_object", "move_object"} & set(skills)),
                reachable=False,
                metadata={
                    "pose_point_count": estimate.point_count,
                    "source_frame": estimate.pose.frame_id,
                },
            )
            objects.append(self.safety_checker.update_object_flags(instance))

        relations = self.relation_inferer.infer(objects) if self.config.include_relations else []
        safety = self.safety_checker.evaluate_scene(objects)

        return WorldState(
            scene_id=scene_id or self._make_scene_id(),
            timestamp=frame.timestamp or time(),
            frame_id=self.config.output_frame,
            objects=objects,
            relations=relations,
            safety=safety,
            metadata={
                "queries": queries,
                "detected_count": len(detections),
                "grounded_count": len(objects),
            },
        )

    def _make_scene_id(self) -> str:
        return f"{self.config.scene_id_prefix}_{uuid4().hex[:10]}"

    @staticmethod
    def _make_object_id(label: str, index: int) -> str:
        safe_label = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
        return f"obj_{safe_label or 'object'}_{index:03d}"
