from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from open.config import AgentConfig, config_path, load_config_file
from core.calibration import CalibrationRuntimeProbe, CalibrationVerifier
from core.preflight import PreflightChecker, RosRuntimeProbe
from open.profile_checks import combined_profile_report


@dataclass(frozen=True)
class StartupCheck:
    group: str
    name: str
    status: str
    message: str
    user_action: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def fail(self) -> bool:
        return self.status == "fail"

    @property
    def attention(self) -> bool:
        return self.status in {"warn", "skipped"}

    def to_dict(self) -> dict[str, Any]:
        data = {
            "group": self.group,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }
        if self.user_action:
            data["user_action"] = self.user_action
        return data


@dataclass
class StartupReport:
    checks: list[StartupCheck] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not any(check.fail for check in self.checks)

    @property
    def level(self) -> str:
        if not self.ready:
            return "not_ready"
        if any(check.attention for check in self.checks):
            return "needs_attention"
        return "ready"

    def add(
        self,
        group: str,
        name: str,
        status: str,
        message: str,
        *,
        user_action: str | None = None,
        **details: Any,
    ) -> None:
        self.checks.append(
            StartupCheck(
                group=group,
                name=name,
                status=status,
                message=message,
                user_action=user_action,
                details=details,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "level": self.level,
            "summary": self.summary(),
            "checks": [check.to_dict() for check in self.checks],
        }

    def summary(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        by_group: dict[str, dict[str, int]] = {}
        for check in self.checks:
            by_status[check.status] = by_status.get(check.status, 0) + 1
            group_counts = by_group.setdefault(check.group, {})
            group_counts[check.status] = group_counts.get(check.status, 0) + 1
        return {
            "checks": len(self.checks),
            "by_status": dict(sorted(by_status.items())),
            "by_group": {
                group: dict(sorted(counts.items()))
                for group, counts in sorted(by_group.items())
            },
        }


class StartupChecker:
    """Top-level startup readiness check for CLI and future UI use."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        ros_probe: RosRuntimeProbe | None = None,
        calibration_probe: CalibrationRuntimeProbe | None = None,
        http_get_json=None,
    ):
        self.config = config
        self.ros_probe = ros_probe
        self.calibration_probe = calibration_probe
        self.http_get_json = http_get_json

    def run(self) -> StartupReport:
        report = StartupReport()
        self._check_config_files(report)
        self._check_execution_mode(report)
        self._check_runtime_targets(report)
        self._add_preflight_checks(report)
        self._add_profile_checks(report)
        return report

    def _check_config_files(self, report: StartupReport) -> None:
        for label, path, required in _startup_config_files(self.config.project_root):
            if path is None:
                report.add(
                    "config_files",
                    label,
                    "skipped",
                    "optional profile is disabled by an empty path",
                )
                continue
            if not path.exists():
                report.add(
                    "config_files",
                    label,
                    "fail" if required else "warn",
                    "configured file does not exist",
                    user_action=f"Create or point {label} to an existing config file.",
                    path=str(path),
                )
                continue
            try:
                data = load_config_file(path)
            except Exception as exc:
                report.add(
                    "config_files",
                    label,
                    "fail",
                    f"configured file could not be parsed: {exc}",
                    user_action="Fix the file syntax before starting the robot.",
                    path=str(path),
                )
                continue
            if required and not data:
                report.add(
                    "config_files",
                    label,
                    "fail",
                    "required config file is empty",
                    user_action="Fill in the required startup configuration.",
                    path=str(path),
                )
                continue
            report.add(
                "config_files",
                label,
                "ok",
                "config file is present and parseable",
                path=str(path),
            )

    def _check_execution_mode(self, report: StartupReport) -> None:
        if self.config.dry_run:
            report.add(
                "execution",
                "agent_mode",
                "warn",
                "agent is in dry-run mode and will not command real robot motion",
                user_action="Use --real only after startup checks pass and the work area is safe.",
            )
        else:
            report.add("execution", "agent_mode", "ok", "agent is configured for real robot execution")

        dry_run_subsystems = sorted(
            name
            for name in ["slide", "mobile_base", "navigation"]
            if _bool_from_config(self.config.ros2_config.get(name, {}).get("dry_run", False))
        )
        if dry_run_subsystems:
            report.add(
                "execution",
                "subsystem_modes",
                "warn",
                "some ROS subsystems are still configured as dry-run",
                user_action="Set subsystem dry_run fields to false before expecting physical movement.",
                subsystems=dry_run_subsystems,
            )
            return
        report.add("execution", "subsystem_modes", "ok", "ROS subsystems are configured for live execution")

    def _check_runtime_targets(self, report: StartupReport) -> None:
        targets = _runtime_targets(self.config)
        missing = {
            kind: names
            for kind, names in targets.items()
            if not names
        }
        if missing:
            report.add(
                "runtime_targets",
                "configured_endpoints",
                "fail",
                "some runtime endpoint groups are empty",
                user_action="Fill in ROS topics, actions, and services in ros2_config.yaml and hardware_io.yaml.",
                missing_groups=sorted(missing),
            )
            return
        report.add(
            "runtime_targets",
            "configured_endpoints",
            "ok",
            "runtime topics, actions, and services are configured",
            targets=targets,
        )

    def _add_preflight_checks(self, report: StartupReport) -> None:
        kwargs = {"ros_probe": self.ros_probe}
        if self.http_get_json is not None:
            kwargs["http_get_json"] = self.http_get_json
        preflight = PreflightChecker(self.config, **kwargs).run()
        for check in preflight.checks:
            report.add(
                "preflight",
                check.name,
                check.status,
                check.message,
                **check.details,
            )

    def _add_profile_checks(self, report: StartupReport) -> None:
        calibration = CalibrationVerifier(
            self.config,
            runtime_probe=self.calibration_probe,
        ).run()
        for check in calibration.checks:
            report.add(
                "calibration",
                check.name,
                check.status,
                check.message,
                user_action=check.user_action,
                **check.details,
            )

        profile_report = combined_profile_report(self.config, "usage")
        for usage_report in profile_report.reports:
            for check in usage_report.checks:
                report.add(
                    usage_report.profile,
                    check.name,
                    check.status,
                    check.message,
                    user_action=check.user_action,
                    **check.details,
                )

        profile_report = combined_profile_report(self.config, "development")
        for development_report in profile_report.reports:
            for check in development_report.checks:
                report.add(
                    development_report.profile,
                    check.name,
                    check.status,
                    check.message,
                    user_action=check.user_action,
                    **check.details,
                )


def _startup_config_files(project_root: Path) -> list[tuple[str, Path | None, bool]]:
    local_env = _load_local_env(project_root)
    return [
        ("ros2_config", config_path(project_root, "ros2_config.yaml"), True),
        ("hardware_io", config_path(project_root, "hardware_io.yaml"), True),
        ("safety_limits", config_path(project_root, "safety_limits.yaml"), True),
        ("foundationpose", config_path(project_root, "foundationpose.yaml"), True),
        ("data_logging", config_path(project_root, "data_logging.yaml"), True),
        (
            "calibration_profile",
            _optional_config_path(project_root, "ROBOT_AGENT_CALIBRATION_PROFILE", "calibration_profile.yaml", local_env),
            True,
        ),
        (
            "usage_profile",
            _optional_config_path(project_root, "ROBOT_AGENT_USAGE_PROFILE", "usage_profile.yaml", local_env),
            False,
        ),
        (
            "development_profile",
            _optional_config_path(
                project_root,
                "ROBOT_AGENT_DEVELOPMENT_PROFILE",
                "development_profile.yaml",
                local_env,
            ),
            False,
        ),
    ]


def _runtime_targets(config: AgentConfig) -> dict[str, list[str]]:
    ros = config.ros2_config
    hardware = config.hardware_io
    camera = ros.get("camera", {})
    lidar = ros.get("lidar", {})
    state = ros.get("state", {})
    slide = ros.get("slide", {})
    mobile_base = ros.get("mobile_base", {})
    navigation = ros.get("navigation", {})
    gripper = ros.get("moveit", {})
    digital_io = hardware.get("digital_io", {})
    digital_io_backend = str(digital_io.get("backend", "ros_topic")).strip().lower()
    camera_topics = []
    if _bool_from_config(camera.get("enabled", True)):
        camera_topics = [
            camera.get("rgb_topic"),
            camera.get("depth_topic"),
            camera.get("camera_info_topic"),
        ]
    lidar_topics = []
    if _bool_from_config(lidar.get("enabled", False)):
        lidar_topics = [
            lidar.get("scan_topic"),
            lidar.get("point_cloud_topic"),
        ]
    return {
        "topics": _compact_strings(
            camera_topics
            + lidar_topics
            + [
                state.get("joint_states_topic"),
                mobile_base.get("cmd_vel_topic"),
                mobile_base.get("odom_topic"),
                digital_io.get("topic_name")
                if digital_io_backend == "ros_topic"
                else None,
            ]
        ),
        "actions": _compact_strings(
            [
                ros.get("moveit", {}).get("action_name"),
                slide.get("action_name"),
                navigation.get("action_name"),
                navigation.get("drive_on_heading_action_name"),
                navigation.get("spin_action_name"),
                gripper.get("left_gripper_action"),
                gripper.get("right_gripper_action"),
            ]
        ),
        "services": _compact_strings(
            [
                slide.get("stop_service"),
                state.get("controller_state_topic"),
                digital_io.get("service_name")
                if digital_io_backend == "ros_service"
                else None,
            ]
        ),
    }


def _optional_config_path(
    project_root: Path,
    env_name: str,
    default_name: str,
    local_env: dict[str, str],
) -> Path | None:
    raw_path = os.getenv(env_name, local_env.get(env_name, default_name))
    if raw_path is None or not str(raw_path).strip():
        return None
    path = Path(str(raw_path)).expanduser()
    if not path.is_absolute():
        path = config_path(project_root, str(path))
    return path


def _load_local_env(project_root: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for name in [".env", "deepseek.env"]:
        path = project_root / name
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key:
                values[key] = value.strip().strip('"').strip("'")
    return values


def _compact_strings(values: list[Any]) -> list[str]:
    return [str(value) for value in values if value]


def _bool_from_config(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)
