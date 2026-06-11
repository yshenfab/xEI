from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from robot_agent.config import AgentConfig


class CalibrationRuntimeProbe(Protocol):
    def topics(self) -> set[str]:
        ...

    def frames(self) -> set[str]:
        ...

    def observed_tag_ids(self) -> set[int]:
        ...

    def measurements(self) -> dict[str, float]:
        ...


@dataclass
class StaticCalibrationProbe:
    topic_names: set[str] = field(default_factory=set)
    frame_names: set[str] = field(default_factory=set)
    tag_ids: set[int] = field(default_factory=set)
    measurement_values: dict[str, float] = field(default_factory=dict)

    def topics(self) -> set[str]:
        return set(self.topic_names)

    def frames(self) -> set[str]:
        return set(self.frame_names)

    def observed_tag_ids(self) -> set[int]:
        return set(self.tag_ids)

    def measurements(self) -> dict[str, float]:
        return dict(self.measurement_values)


@dataclass(frozen=True)
class CalibrationCheck:
    name: str
    status: str
    message: str
    user_action: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in {"ok", "skipped"}

    def to_dict(self) -> dict[str, Any]:
        data = {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }
        if self.user_action:
            data["user_action"] = self.user_action
        return data


@dataclass
class CalibrationReport:
    checks: list[CalibrationCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def add(
        self,
        name: str,
        status: str,
        message: str,
        *,
        user_action: str | None = None,
        **details: Any,
    ) -> None:
        self.checks.append(
            CalibrationCheck(
                name=name,
                status=status,
                message=message,
                user_action=user_action,
                details=details,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
        }


class CalibrationVerifier:
    """Post-assembly calibration validation.

    This verifier is intentionally conservative: it does not try to re-calibrate
    hardware. It checks whether the stored calibration profile still looks usable
    and whether runtime observations agree with it when a probe is available.
    """

    def __init__(
        self,
        config: AgentConfig,
        *,
        runtime_probe: CalibrationRuntimeProbe | None = None,
    ):
        self.config = config
        self.profile = config.calibration or {}
        self.runtime_probe = runtime_probe

    def run(self) -> CalibrationReport:
        report = CalibrationReport()
        self._check_profile_metadata(report)
        self._check_required_topics(report)
        self._check_required_frames(report)
        self._check_static_transforms(report)
        self._check_camera(report)
        self._check_table(report)
        self._check_slide(report)
        self._check_workspace(report)
        self._check_scene_origin(report)
        return report

    def _check_profile_metadata(self, report: CalibrationReport) -> None:
        if not self.profile:
            report.add(
                "calibration_profile",
                "fail",
                "calibration profile is missing",
                user_action="Run first-time calibration and write calibration_profile.yaml.",
            )
            return
        if not _bool_from_config(self.profile.get("enabled", True)):
            report.add(
                "calibration_profile",
                "fail",
                "calibration profile is disabled",
                user_action="Enable the calibration profile before running the robot.",
            )
            return
        metadata = self.profile.get("metadata", {})
        calibrated_at = metadata.get("calibrated_at") if isinstance(metadata, dict) else None
        if not calibrated_at:
            report.add(
                "calibration_profile",
                "fail",
                "first-time calibration timestamp is not recorded",
                user_action="Complete first-time calibration, then set metadata.calibrated_at.",
            )
            return
        report.add(
            "calibration_profile",
            "ok",
            "calibration profile is enabled and has a recorded calibration timestamp",
            calibrated_at=calibrated_at,
        )

    def _check_required_topics(self, report: CalibrationReport) -> None:
        expected = _string_set(self.profile.get("verification", {}).get("required_topics"))
        if not expected:
            report.add("required_topics", "skipped", "no required runtime topics are configured")
            return
        if self.runtime_probe is None:
            report.add(
                "required_topics",
                "skipped",
                "no runtime probe was provided; topic availability was not checked",
                expected=sorted(expected),
            )
            return
        available = self.runtime_probe.topics()
        missing = sorted(expected - available)
        if missing:
            report.add(
                "required_topics",
                "fail",
                "some calibration-critical ROS topics are missing",
                user_action="Start the camera, joint state, and robot bringup nodes, then run calibration check again.",
                missing=missing,
                available=sorted(available),
            )
            return
        report.add("required_topics", "ok", "calibration-critical ROS topics are available", expected=sorted(expected))

    def _check_required_frames(self, report: CalibrationReport) -> None:
        expected = _string_set(self.profile.get("verification", {}).get("required_frames"))
        if not expected:
            report.add("required_frames", "skipped", "no required TF frames are configured")
            return
        if self.runtime_probe is None:
            report.add(
                "required_frames",
                "skipped",
                "no runtime probe was provided; TF frame availability was not checked",
                expected=sorted(expected),
            )
            return
        available = self.runtime_probe.frames()
        missing = sorted(expected - available)
        if missing:
            report.add(
                "required_frames",
                "fail",
                "some calibration-critical TF frames are missing",
                user_action="Check static TF publishers and robot_state_publisher before operating.",
                missing=missing,
                available=sorted(available),
            )
            return
        report.add("required_frames", "ok", "calibration-critical TF frames are available", expected=sorted(expected))

    def _check_static_transforms(self, report: CalibrationReport) -> None:
        transforms = self.profile.get("static_transforms", [])
        if not isinstance(transforms, list) or not transforms:
            report.add(
                "static_transforms",
                "fail",
                "no calibrated static transforms are configured",
                user_action="Record camera, lidar, slide, and other mounted-module transforms.",
            )
            return
        invalid: list[str] = []
        zero_like: list[str] = []
        for item in transforms:
            if not isinstance(item, dict):
                invalid.append(str(item))
                continue
            name = str(item.get("name") or f"{item.get('parent_frame')}->{item.get('child_frame')}")
            if not item.get("parent_frame") or not item.get("child_frame"):
                invalid.append(name)
                continue
            try:
                xyz = _float_list(item.get("xyz"), 3)
                _float_list(item.get("rpy", [0.0, 0.0, 0.0]), 3)
            except (TypeError, ValueError):
                invalid.append(name)
                continue
            if all(abs(value) < 1e-9 for value in xyz):
                zero_like.append(name)
        if invalid:
            report.add(
                "static_transforms",
                "fail",
                "some static transform entries are invalid",
                user_action="Fix parent_frame, child_frame, xyz, and rpy values in calibration_profile.yaml.",
                invalid=invalid,
            )
            return
        if zero_like:
            report.add(
                "static_transforms",
                "fail",
                "some static transforms still look like placeholder zero values",
                user_action="Replace placeholder zero transforms with measured first-time calibration results.",
                zero_like=zero_like,
            )
            return
        report.add("static_transforms", "ok", "static transform entries are present and numeric", count=len(transforms))

    def _check_camera(self, report: CalibrationReport) -> None:
        d435 = self.profile.get("camera", {}).get("d435", {})
        if not isinstance(d435, dict):
            report.add("camera_mount", "fail", "D435 calibration section is missing")
            return
        depth_scale = d435.get("depth_scale")
        try:
            depth_scale_value = float(depth_scale)
        except (TypeError, ValueError):
            report.add(
                "camera_mount",
                "fail",
                "D435 depth scale is not numeric",
                user_action="Set camera.d435.depth_scale to the RealSense depth scale, usually 0.001.",
            )
            return
        if depth_scale_value <= 0.0:
            report.add(
                "camera_mount",
                "fail",
                "D435 depth scale must be positive",
                user_action="Set camera.d435.depth_scale to a positive value.",
                depth_scale=depth_scale,
            )
            return
        report.add(
            "camera_mount",
            "ok",
            "camera calibration section is present",
            parent_frame=d435.get("parent_frame"),
            child_frame=d435.get("child_frame"),
            optical_frame=d435.get("optical_frame"),
            depth_scale=depth_scale_value,
        )

    def _check_table(self, report: CalibrationReport) -> None:
        table = self.profile.get("table", {}).get("primary_table", {})
        if not isinstance(table, dict) or not table:
            report.add(
                "table_calibration",
                "fail",
                "primary table calibration is missing",
                user_action="Add table.primary_table with tag, plane, and bounds calibration.",
            )
            return
        tag = table.get("tag", {})
        if not isinstance(tag, dict) or tag.get("id") is None:
            report.add(
                "table_tag",
                "fail",
                "table tag id is missing",
                user_action="Set table.primary_table.tag.id to the AprilTag id on the table.",
            )
            return
        try:
            tag_id = int(tag["id"])
            tag_size = float(tag.get("size_m"))
        except (TypeError, ValueError):
            report.add(
                "table_tag",
                "fail",
                "table tag id or size is invalid",
                user_action="Set a numeric tag id and size_m in meters.",
            )
            return
        if tag_size <= 0.0:
            report.add("table_tag", "fail", "table tag size must be positive", user_action="Measure tag side length.")
            return
        if self.runtime_probe is not None:
            observed = self.runtime_probe.observed_tag_ids()
            if not observed:
                report.add(
                    "table_tag",
                    "fail",
                    "no table tags were observed during calibration check",
                    user_action="Make sure the table tag is visible to the camera and apriltag_ros is publishing detections.",
                    expected_tag_id=tag_id,
                )
                return
            if tag_id not in observed:
                report.add(
                    "table_tag",
                    "fail",
                    "configured table tag was not observed",
                    user_action="Make sure the table tag is visible to the camera and apriltag_ros is running.",
                    expected_tag_id=tag_id,
                    observed_tag_ids=sorted(observed),
                )
                return
        plane = table.get("plane", {})
        try:
            height = float(plane.get("height_m"))
            _float_list(plane.get("normal", [0.0, 0.0, 1.0]), 3)
        except (TypeError, ValueError):
            report.add(
                "table_calibration",
                "fail",
                "table plane height or normal is invalid",
                user_action="Set table plane height_m and normal after first-time table calibration.",
            )
            return
        if height <= 0.0:
            report.add(
                "table_calibration",
                "fail",
                "table height still looks uncalibrated",
                user_action="Run table calibration or enter the measured table height.",
                height_m=height,
            )
            return
        if not self._check_table_height_measurement(report, height):
            return
        if not _valid_bounds(table.get("bounds")):
            report.add(
                "table_bounds",
                "fail",
                "table bounds are missing or invalid",
                user_action="Set table bounds x/y/z as [min, max] numeric ranges.",
                bounds=table.get("bounds"),
            )
            return
        report.add(
            "table_calibration",
            "ok",
            "table tag, plane, and bounds calibration are configured",
            tag_id=tag_id,
            tag_size_m=tag_size,
            height_m=height,
        )

    def _check_table_height_measurement(self, report: CalibrationReport, expected_height: float) -> bool:
        if self.runtime_probe is None:
            return True
        measured = self.runtime_probe.measurements().get("table_height_m")
        if measured is None:
            return True
        tolerance = _tolerance(self.profile, "table_height_m", 0.02)
        error = abs(float(measured) - expected_height)
        if error > tolerance:
            report.add(
                "table_height_measurement",
                "fail",
                "observed table height differs from calibration profile",
                user_action="Verify the table tag and depth camera; re-run table calibration if the error persists.",
                expected_height_m=expected_height,
                measured_height_m=float(measured),
                error_m=error,
                tolerance_m=tolerance,
            )
            return False
        report.add(
            "table_height_measurement",
            "ok",
            "observed table height agrees with calibration profile",
            expected_height_m=expected_height,
            measured_height_m=float(measured),
            error_m=error,
            tolerance_m=tolerance,
        )
        return True

    def _check_slide(self, report: CalibrationReport) -> None:
        slide = self.profile.get("linear_slide", {})
        if not isinstance(slide, dict) or not slide:
            report.add("linear_slide", "skipped", "linear slide calibration is not configured")
            return
        try:
            home = float(slide.get("home_position_mm", 0.0))
            min_pos = float(slide["min_position_mm"])
            max_pos = float(slide["max_position_mm"])
            _float_list(slide.get("axis", [0.0, 0.0, 1.0]), 3)
        except (KeyError, TypeError, ValueError):
            report.add(
                "linear_slide",
                "fail",
                "linear slide calibration values are invalid",
                user_action="Set home position, min/max travel, and axis in calibration_profile.yaml.",
            )
            return
        if min_pos >= max_pos:
            report.add(
                "linear_slide",
                "fail",
                "linear slide min_position_mm must be less than max_position_mm",
                user_action="Fix linear slide travel limits.",
                min_position_mm=min_pos,
                max_position_mm=max_pos,
            )
            return
        if self.runtime_probe is not None:
            measured = self.runtime_probe.measurements().get("slide_home_position_mm")
            if measured is not None:
                tolerance = _tolerance(self.profile, "slide_home_mm", 2.0)
                error = abs(float(measured) - home)
                if error > tolerance:
                    report.add(
                        "linear_slide",
                        "fail",
                        "linear slide home position differs from calibration profile",
                        user_action="Re-home the slide; if this repeats, re-calibrate slide zero.",
                        expected_home_mm=home,
                        measured_home_mm=float(measured),
                        error_mm=error,
                        tolerance_mm=tolerance,
                    )
                    return
        report.add(
            "linear_slide",
            "ok",
            "linear slide calibration is configured",
            home_position_mm=home,
            min_position_mm=min_pos,
            max_position_mm=max_pos,
        )

    def _check_workspace(self, report: CalibrationReport) -> None:
        workspace = self.profile.get("workspace")
        if not _valid_bounds(workspace):
            report.add(
                "workspace",
                "fail",
                "workspace bounds are missing or invalid",
                user_action="Set workspace x/y/z as numeric [min, max] ranges.",
                workspace=workspace,
            )
            return
        report.add("workspace", "ok", "workspace bounds are configured", workspace=workspace)

    def _check_scene_origin(self, report: CalibrationReport) -> None:
        scene_origin = self.profile.get("scene_origin", {})
        if not _bool_from_config(scene_origin.get("enabled", False)):
            report.add("scene_origin", "skipped", "scene origin calibration is disabled")
            return
        pose = scene_origin.get("pose", {})
        if not scene_origin.get("frame_id") or not isinstance(pose, dict):
            report.add(
                "scene_origin",
                "fail",
                "scene origin frame or pose is missing",
                user_action="Set scene_origin.frame_id and pose in calibration_profile.yaml.",
            )
            return
        try:
            parsed = {axis: float(pose.get(axis, 0.0)) for axis in ["x", "y", "z", "roll", "pitch", "yaw"]}
        except (TypeError, ValueError):
            report.add(
                "scene_origin",
                "fail",
                "scene origin pose contains non-numeric values",
                user_action="Fix scene_origin pose values.",
                pose=pose,
            )
            return
        report.add("scene_origin", "ok", "scene origin calibration is configured", frame_id=scene_origin["frame_id"], pose=parsed)


def _bool_from_config(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _string_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {str(item) for item in value if item}


def _float_list(value: Any, length: int) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"expected list of length {length}")
    return [float(item) for item in value]


def _valid_bounds(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for axis in ["x", "y", "z"]:
        try:
            low, high = _float_list(value.get(axis), 2)
        except (TypeError, ValueError):
            return False
        if low >= high:
            return False
    return True


def _tolerance(profile: dict[str, Any], name: str, default: float) -> float:
    tolerances = profile.get("verification", {}).get("tolerances", {})
    try:
        return float(tolerances.get(name, default))
    except (TypeError, ValueError):
        return default
