from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from open.config import AgentConfig
from core.execution.config_values import config_bool


class RosRuntimeProbe(Protocol):
    def topics(self) -> set[str]:
        ...

    def frames(self) -> set[str]:
        ...

    def moveit_groups(self) -> set[str]:
        ...


@dataclass
class StaticRuntimeProbe:
    topic_names: set[str] = field(default_factory=set)
    frame_names: set[str] = field(default_factory=set)
    group_names: set[str] = field(default_factory=set)

    def topics(self) -> set[str]:
        return set(self.topic_names)

    def frames(self) -> set[str]:
        return set(self.frame_names)

    def moveit_groups(self) -> set[str]:
        return set(self.group_names)


class Ros2NodeProbe:
    """ROS2-backed probe for live deployment checks.

    MoveIt groups and TF frames can be supplied explicitly when the local ROS
    APIs do not expose an easy enumeration method.
    """

    def __init__(
        self,
        node,
        *,
        tf_buffer=None,
        moveit_groups: set[str] | None = None,
        known_frames: set[str] | None = None,
    ):
        self.node = node
        self.tf_buffer = tf_buffer
        self._moveit_groups = set(moveit_groups or set())
        self._known_frames = set(known_frames or set())

    def topics(self) -> set[str]:
        if not hasattr(self.node, "get_topic_names_and_types"):
            return set()
        return {name for name, _types in self.node.get_topic_names_and_types()}

    def frames(self) -> set[str]:
        frames = set(self._known_frames)
        if self.tf_buffer is not None and hasattr(self.tf_buffer, "all_frames_as_string"):
            text = self.tf_buffer.all_frames_as_string()
            frames.update(_frames_from_tf_text(text))
        return frames

    def moveit_groups(self) -> set[str]:
        return set(self._moveit_groups)


@dataclass(frozen=True)
class DiagnosticCheck:
    name: str
    status: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in {"ok", "skipped"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class DiagnosticReport:
    checks: list[DiagnosticCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def add(self, name: str, status: str, message: str, **details: Any) -> None:
        self.checks.append(DiagnosticCheck(name, status, message, details))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
        }


class PreflightChecker:
    """Startup checks for OpenEI agent deployment."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        ros_probe: RosRuntimeProbe | None = None,
        http_get_json=None,
    ):
        self.config = config
        self.ros_probe = ros_probe
        self.http_get_json = http_get_json or _http_get_json

    def run(self) -> DiagnosticReport:
        report = DiagnosticReport()
        self._check_config_shape(report)
        self._check_camera_config(report)
        self._check_scene_origin(report)
        self._check_foundationpose(report)
        self._check_ros_topics(report)
        self._check_tf_frames(report)
        self._check_moveit_groups(report)
        return report

    def _check_config_shape(self, report: DiagnosticReport) -> None:
        required = {
            "ros2_config.node.instruction_topic": self.config.ros2_config.get("node", {}).get("instruction_topic"),
            "ros2_config.node.result_topic": self.config.ros2_config.get("node", {}).get("result_topic"),
            "ros2_config.node.debug_command_topic": self.config.ros2_config.get("node", {}).get("debug_command_topic"),
            "ros2_config.node.debug_result_topic": self.config.ros2_config.get("node", {}).get("debug_result_topic"),
            "ros2_config.frames.robot_base_frame": self.config.ros2_config.get("frames", {}).get("robot_base_frame"),
            "ros2_config.frames.tool_frame": self.config.ros2_config.get("frames", {}).get("tool_frame"),
            "ros2_config.camera.rgb_topic": self.config.ros2_config.get("camera", {}).get("rgb_topic"),
            "ros2_config.camera.depth_topic": self.config.ros2_config.get("camera", {}).get("depth_topic"),
            "ros2_config.camera.depth_scale": self.config.ros2_config.get("camera", {}).get("depth_scale"),
            "ros2_config.moveit.left_group_name": self.config.ros2_config.get("moveit", {}).get("left_group_name"),
            "ros2_config.moveit.left_gripper_action": self.config.ros2_config.get("moveit", {}).get("left_gripper_action"),
            "ros2_config.moveit.right_gripper_action": self.config.ros2_config.get("moveit", {}).get("right_gripper_action"),
            "ros2_config.navigation.action_name": self.config.ros2_config.get("navigation", {}).get("action_name"),
            "ros2_config.navigation.drive_on_heading_action_name": self.config.ros2_config.get("navigation", {}).get("drive_on_heading_action_name"),
            "ros2_config.navigation.spin_action_name": self.config.ros2_config.get("navigation", {}).get("spin_action_name"),
            "safety_limits.workspace": self.config.safety_limits.get("workspace"),
        }
        missing = [name for name, value in required.items() if _is_missing(value)]
        if missing:
            report.add("config_shape", "fail", "required deployment config is missing", missing=missing)
            return
        report.add("config_shape", "ok", "required deployment config keys are present")

    def _check_camera_config(self, report: DiagnosticReport) -> None:
        camera = self.config.ros2_config.get("camera", {})
        if not _bool_from_config(camera.get("enabled", True)):
            report.add("camera_config", "skipped", "camera is disabled in ros2_config")
            return
        depth_scale = camera.get("depth_scale")
        sync_slop_s = camera.get("sync_slop_s", 0.05)
        try:
            depth_scale_value = float(depth_scale)
            sync_slop_value = float(sync_slop_s)
        except (TypeError, ValueError):
            report.add("camera_config", "fail", "camera depth scale and sync slop must be numeric")
            return
        if depth_scale_value <= 0:
            report.add("camera_config", "fail", "camera depth_scale must be greater than zero", depth_scale=depth_scale)
            return
        if sync_slop_value <= 0:
            report.add("camera_config", "fail", "camera sync_slop_s must be greater than zero", sync_slop_s=sync_slop_s)
            return
        report.add(
            "camera_config",
            "ok",
            "camera depth scale and RGB-D sync tolerance are configured",
            depth_scale=depth_scale_value,
            sync_slop_s=sync_slop_value,
            depth_topic=camera.get("depth_topic"),
        )

    def _check_scene_origin(self, report: DiagnosticReport) -> None:
        scene_origin = self.config.ros2_config.get("scene_origin", {})
        if not _bool_from_config(scene_origin.get("enabled", False)):
            report.add("scene_origin", "skipped", "scene origin pre-positioning is disabled")
            return
        frame_id = scene_origin.get("frame_id")
        pose = scene_origin.get("pose", {})
        if not frame_id:
            report.add("scene_origin", "fail", "scene origin is enabled but frame_id is empty")
            return
        if not isinstance(pose, dict):
            report.add("scene_origin", "fail", "scene origin pose must be an object")
            return
        try:
            parsed_pose = {
                axis: float(pose.get(axis, 0.0))
                for axis in ["x", "y", "z", "roll", "pitch", "yaw"]
            }
        except (TypeError, ValueError):
            report.add("scene_origin", "fail", "scene origin pose values must be numeric", pose=pose)
            return
        report.add(
            "scene_origin",
            "ok",
            "scene origin pre-positioning is configured",
            frame_id=str(frame_id),
            pose=parsed_pose,
        )

    def _check_foundationpose(self, report: DiagnosticReport) -> None:
        foundationpose = self.config.foundationpose.get("foundationpose", {})
        if not _bool_from_config(foundationpose.get("enabled", False)):
            report.add("foundationpose_health", "skipped", "FoundationPose is disabled in config")
            report.add("foundationpose_meshes", "skipped", "FoundationPose is disabled in config")
            return
        service = foundationpose.get("service", {})
        base_url = str(service.get("base_url", "")).rstrip("/")
        if not base_url:
            report.add("foundationpose_health", "fail", "FoundationPose is enabled but service.base_url is empty")
            return
        try:
            health = self.http_get_json(f"{base_url}/health", float(service.get("timeout_s", 3.0)))
            report.add("foundationpose_health", "ok", "FoundationPose service health endpoint responded", response=health)
        except Exception as exc:
            report.add("foundationpose_health", "fail", f"FoundationPose health check failed: {exc}", base_url=base_url)
            return
        try:
            objects = self.http_get_json(f"{base_url}/objects", float(service.get("timeout_s", 3.0)))
        except Exception as exc:
            report.add("foundationpose_meshes", "fail", f"FoundationPose object registry check failed: {exc}", base_url=base_url)
            return
        missing_meshes = [
            item.get("name")
            for item in objects.get("objects", [])
            if item.get("mesh_path") and item.get("mesh_ready") is False
        ]
        if missing_meshes:
            report.add("foundationpose_meshes", "fail", "some registered object meshes are missing", missing=missing_meshes)
            return
        report.add("foundationpose_meshes", "ok", "registered FoundationPose meshes are ready")

    def _check_ros_topics(self, report: DiagnosticReport) -> None:
        camera = self.config.ros2_config.get("camera", {})
        expected = {
            self.config.ros2_config.get("state", {}).get("joint_states_topic"),
            self.config.ros2_config.get("state", {}).get("gripper_state_topic"),
        }
        if _bool_from_config(camera.get("enabled", True)):
            expected.update(
                {
                    camera.get("rgb_topic"),
                    camera.get("depth_topic"),
                    camera.get("camera_info_topic"),
                }
            )
        expected = {str(item) for item in expected if item}
        if self.ros_probe is None:
            report.add("ros_topics", "skipped", "no ROS runtime probe was provided", expected=sorted(expected))
            return
        available = self.ros_probe.topics()
        missing = sorted(expected - available)
        if missing:
            report.add("ros_topics", "fail", "configured ROS topics are not available", missing=missing, available=sorted(available))
            return
        report.add("ros_topics", "ok", "configured ROS topics are available", expected=sorted(expected))

    def _check_tf_frames(self, report: DiagnosticReport) -> None:
        camera = self.config.ros2_config.get("camera", {})
        expected = {
            self.config.ros2_config.get("frames", {}).get("robot_base_frame"),
            self.config.ros2_config.get("frames", {}).get("tool_frame"),
        }
        if _bool_from_config(camera.get("enabled", True)):
            expected.add(self.config.ros2_config.get("frames", {}).get("camera_frame"))
        expected = {str(item) for item in expected if item}
        if self.ros_probe is None:
            report.add("tf_frames", "skipped", "no ROS runtime probe was provided", expected=sorted(expected))
            return
        available = self.ros_probe.frames()
        missing = sorted(expected - available)
        if missing:
            report.add("tf_frames", "fail", "configured TF frames are not available", missing=missing, available=sorted(available))
            return
        report.add("tf_frames", "ok", "configured TF frames are available", expected=sorted(expected))

    def _check_moveit_groups(self, report: DiagnosticReport) -> None:
        expected = {
            self.config.ros2_config.get("moveit", {}).get("left_group_name"),
            self.config.ros2_config.get("moveit", {}).get("right_group_name"),
        }
        expected = {str(item) for item in expected if item}
        if self.ros_probe is None:
            report.add("moveit_groups", "skipped", "no ROS runtime probe was provided", expected=sorted(expected))
            return
        available = self.ros_probe.moveit_groups()
        missing = sorted(expected - available)
        if missing:
            report.add("moveit_groups", "fail", "configured MoveIt groups are not available", missing=missing, available=sorted(available))
            return
        report.add("moveit_groups", "ok", "configured MoveIt groups are available", expected=sorted(expected))


def _http_get_json(url: str, timeout_s: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:  # nosec B310 - configured local deployment URL
        return json.loads(response.read().decode("utf-8"))


def _is_missing(value: Any) -> bool:
    return value is None or value == "" or value == {}


def _bool_from_config(value: Any) -> bool:
    return config_bool(value, "preflight boolean setting")


def _frames_from_tf_text(text: str) -> set[str]:
    frames: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Frame "):
            parts = stripped.split()
            if len(parts) >= 2:
                frames.add(parts[1].strip(":"))
    return frames
