"""Object detection interfaces and lightweight implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .schemas import BoundingBox2D, Detection, RGBDFrame, normalize_queries


class ObjectDetector(ABC):
    """Abstract detector used by WorldGrounding.

    Concrete implementations can wrap YOLO, GroundingDINO, OWL-ViT, ROS
    perception services, or a deterministic mock for early integration tests.
    """

    @abstractmethod
    def detect(
        self,
        frame: RGBDFrame,
        queries: Optional[Sequence[str]] = None,
    ) -> List[Detection]:
        raise NotImplementedError


@dataclass(frozen=True)
class MockDetectionSpec:
    label: str
    bbox_2d: BoundingBox2D
    confidence: float = 0.95

    def to_detection(self) -> Detection:
        return Detection(
            label=self.label,
            confidence=self.confidence,
            bbox_2d=self.bbox_2d,
        )


class MockObjectDetector(ObjectDetector):
    """Deterministic detector for running the whole stack before models exist."""

    def __init__(self, detections: Sequence[MockDetectionSpec]):
        self._detections = list(detections)

    def detect(
        self,
        frame: RGBDFrame,
        queries: Optional[Sequence[str]] = None,
    ) -> List[Detection]:
        normalized = [q.lower() for q in normalize_queries(queries)]
        detections = [spec.to_detection() for spec in self._detections]
        if not normalized:
            return detections

        filtered: List[Detection] = []
        for detection in detections:
            if detection.label.lower() in normalized:
                filtered.append(detection)
        return filtered


class ColorPatchDetector(ObjectDetector):
    """Tiny RGB detector useful for synthetic demos.

    It finds pixels whose dominant channel matches a color query. This is not a
    production perception algorithm; it gives the module a dependency-light way
    to turn simple RGB-D images into detections.
    """

    COLOR_TO_CHANNEL: Dict[str, int] = {
        "red": 0,
        "green": 1,
        "blue": 2,
    }

    def __init__(self, min_pixels: int = 30, margin: int = 6):
        self.min_pixels = min_pixels
        self.margin = margin

    def detect(
        self,
        frame: RGBDFrame,
        queries: Optional[Sequence[str]] = None,
    ) -> List[Detection]:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("ColorPatchDetector requires numpy") from exc

        rgb = np.asarray(frame.rgb)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError("RGB image must have shape HxWx3")

        query_list = normalize_queries(queries) or list(self.COLOR_TO_CHANNEL.keys())
        detections: List[Detection] = []

        for query in query_list:
            color_name = query.lower().split()[0]
            if color_name not in self.COLOR_TO_CHANNEL:
                continue
            channel = self.COLOR_TO_CHANNEL[color_name]
            other_channels = [i for i in range(3) if i != channel]
            mask = (rgb[:, :, channel] > 120) & (
                rgb[:, :, channel] > rgb[:, :, other_channels].max(axis=2) + 40
            )
            ys, xs = np.where(mask)
            if len(xs) < self.min_pixels:
                continue

            x_min = max(0, int(xs.min()) - self.margin)
            y_min = max(0, int(ys.min()) - self.margin)
            x_max = min(rgb.shape[1], int(xs.max()) + self.margin + 1)
            y_max = min(rgb.shape[0], int(ys.max()) + self.margin + 1)
            detections.append(
                Detection(
                    label=query,
                    confidence=0.75,
                    bbox_2d=BoundingBox2D(x_min, y_min, x_max, y_max),
                    mask=mask,
                )
            )

        return detections


class ExternalObjectDetector(ObjectDetector):
    """Adapter placeholder for real detector backends.

    Pass a callable with signature ``fn(frame, queries) -> List[Detection]`` to
    bridge model-specific code without coupling this package to one framework.
    """

    def __init__(self, detect_fn):
        self._detect_fn = detect_fn

    def detect(
        self,
        frame: RGBDFrame,
        queries: Optional[Sequence[str]] = None,
    ) -> List[Detection]:
        return list(self._detect_fn(frame, queries))
