"""Spatial relation inference for grounded scenes."""

from __future__ import annotations

from itertools import combinations
from math import sqrt
from typing import Iterable, List

from .schemas import ObjectInstance, SpatialRelation


class RelationInferer:
    """Infer simple symbolic relations from object poses."""

    def __init__(
        self,
        near_threshold_m: float = 0.20,
        on_z_threshold_m: float = 0.08,
        lateral_threshold_m: float = 0.04,
    ):
        self.near_threshold_m = near_threshold_m
        self.on_z_threshold_m = on_z_threshold_m
        self.lateral_threshold_m = lateral_threshold_m

    def infer(self, objects: Iterable[ObjectInstance]) -> List[SpatialRelation]:
        objs = list(objects)
        relations: List[SpatialRelation] = []
        for a, b in combinations(objs, 2):
            relations.extend(self._pairwise(a, b))
            relations.extend(self._pairwise(b, a))
        return relations

    def _pairwise(self, subject: ObjectInstance, other: ObjectInstance) -> List[SpatialRelation]:
        relations: List[SpatialRelation] = []
        dx = subject.pose.position.x - other.pose.position.x
        dy = subject.pose.position.y - other.pose.position.y
        dz = subject.pose.position.z - other.pose.position.z
        distance = sqrt(dx * dx + dy * dy + dz * dz)

        if distance <= self.near_threshold_m:
            relations.append(
                SpatialRelation(
                    subject=subject.id,
                    relation="near",
                    object=other.id,
                    confidence=max(0.1, 1.0 - distance / self.near_threshold_m),
                )
            )

        if abs(dx) > self.lateral_threshold_m:
            relations.append(
                SpatialRelation(
                    subject=subject.id,
                    relation="right_of" if dx > 0 else "left_of",
                    object=other.id,
                    confidence=0.8,
                )
            )

        if dz > 0 and dz <= self.on_z_threshold_m and distance <= self.near_threshold_m:
            relations.append(
                SpatialRelation(
                    subject=subject.id,
                    relation="on",
                    object=other.id,
                    confidence=0.6,
                )
            )

        return relations
