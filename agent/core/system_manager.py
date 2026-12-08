from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from math import cos, isfinite, sin
from pathlib import Path
from typing import Any, Callable, Sequence

from core.system_components import (
    AUXILIARY_DRIVER_COMPONENTS,
    COMPONENT_CAN_INTERFACES,
    DRIVER_COMPONENTS,
    MODE_COMPONENTS,
    MODE_OPTIONAL_START_COMPONENTS,
    MODE_START_COMPONENTS,
    NAVIGATION_COMPONENTS,
    ComponentSpec,
    base_component_specs,
)
from core.process_supervisor import (
    ProcessSupervisor,
    matching_processes as _matching_processes,
)
from core.execution.control_authority_executor import (
    authority_intent_capability_ready,
)
from core.system_manager_http import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    create_server,
    payload_bool,
    payload_float,
    request_manager,
)


VALID_MODES = {"autonomous"}

# Kept for callers that imported the validation helpers from this module.
_payload_bool = payload_bool
_payload_float = payload_float


def default_component_specs(
    repo_root: Path | None = None,
    *,
    ros2_config: dict[str, Any] | None = None,
) -> dict[str, ComponentSpec]:
    resolved_config = ros2_config
    if resolved_config is None:
        resolved_config = (
            _runtime_ros2_config(Path(repo_root))
            if repo_root is not None
            else {}
        )
    specs = base_component_specs(resolved_config)
    if repo_root is not None:
        camera_mount = _camera_mount_component_spec(
            Path(repo_root) / "agent" / "open" / "profiles" / "calibration_profile.yaml"
        )
        if camera_mount is not None:
            specs[camera_mount.name] = camera_mount
    return specs


class RobotSystemManager:
    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        specs: dict[str, ComponentSpec] | None = None,
        require_can: bool = True,
        process_snapshot: Callable[[], list[dict[str, Any]]] | None = None,
        autonomous_ready_timeout_s: float = 60.0,
    ):
        self.repo_root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
        self.log_dir = self.repo_root / "outputs" / "robot_system"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ros2_config = _runtime_ros2_config(self.repo_root)
        self.hardware_io_config = _load_json_yaml(
            self.repo_root / "agent" / "open" / "profiles" / "hardware_io.yaml"
        )
        self.specs = specs or default_component_specs(
            self.repo_root, ros2_config=self.ros2_config
        )
        self.require_can = require_can
        self.autonomous_ready_timeout_s = _non_negative_finite(
            autonomous_ready_timeout_s, "autonomous_ready_timeout_s"
        )
        self._supervisor = ProcessSupervisor(
            specs=self.specs,
            workdir=self.repo_root,
            log_dir=self.log_dir,
            snapshot=process_snapshot,
        )
        # Compatibility aliases for status reporting and older diagnostics.
        self._snapshot = self._supervisor.snapshot
        self._managed = self._supervisor.managed
        self._lock = threading.RLock()
        self._auto_stop = threading.Event()
        self._auto_thread: threading.Thread | None = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_optional_components()
            self._reap()
            components = self._component_status(self._snapshot())
            mode = _mode_from_components(components)
            ros_runtime = self._ros_runtime_status(components)
            readiness = self._readiness(components, mode, ros_runtime)
            capabilities = self._capability_status(components, ros_runtime, readiness)
            camera_calibrated, calibration_reason = _camera_extrinsics_ready(
                self.repo_root / "agent" / "open" / "profiles" / "calibration_profile.yaml"
            )
            camera_tf_ready = bool(components.get("camera_mount_tf", {}).get("running"))
            foundationpose = _foundationpose_status(
                self.repo_root / "agent" / "open" / "profiles" / "runtime_live_profile.yaml"
            )
            missing_auxiliary = [
                name
                for name in AUXILIARY_DRIVER_COMPONENTS
                if name in self.specs
                and self._component_enabled(name)
                and not components.get(name, {}).get("running")
            ]
            warnings = self._status_warnings(
                components=components,
                mode=mode,
                ros_runtime=ros_runtime,
                readiness=readiness,
                camera_calibrated=camera_calibrated,
                camera_tf_ready=camera_tf_ready,
                calibration_reason=calibration_reason,
                missing_auxiliary=missing_auxiliary,
            )
            return {
                "ok": True,
                "mode": mode,
                "stage": (
                    "enabled"
                    if readiness["enabled"]
                    else "drivers_ready"
                    if readiness["drivers_ready"]
                    else "offline"
                ),
                "enabled": readiness["enabled"],
                "drivers_ready": readiness["drivers_ready"],
                "auxiliary_drivers_ready": not missing_auxiliary,
                "runtime_ready": readiness["runtime_ready"],
                "autonomous_ready": (
                    mode == "autonomous" and readiness["runtime_ready"]
                ),
                "navigation_ready": (
                    mode == "autonomous"
                    and readiness["navigation_process_ready"]
                    and readiness["navigation_interfaces_ready"]
                ),
                "teach_ready": False,
                "grasp_ready": (
                    mode == "autonomous"
                    and readiness["runtime_ready"]
                    and bool(ros_runtime.get("camera_rgbd_ready"))
                    and camera_calibrated
                    and camera_tf_ready
                ),
                "camera_extrinsics_calibrated": camera_calibrated,
                "camera_tf_ready": camera_tf_ready,
                "calibration_reason": calibration_reason,
                "foundationpose": foundationpose,
                "ros_runtime": ros_runtime,
                "capabilities": capabilities,
                "components": components,
                "warnings": warnings,
            }

    def _component_status(
        self, snapshot: list[dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        components: dict[str, dict[str, Any]] = {}
        for name, spec in self.specs.items():
            matches = _matching_processes(snapshot, spec)
            managed = self._managed.get(name)
            managed_pid = managed.process.pid if managed is not None else None
            components[name] = {
                "running": bool(matches),
                "managed": bool(
                    managed_pid
                    and any(
                        item["pid"] == managed_pid
                        or item.get("ppid") == managed_pid
                        or item.get("sid") == managed_pid
                        for item in matches
                    )
                ),
                "pids": [item["pid"] for item in matches],
            }
            if name == "base":
                driver_topic = str(
                    self.ros2_config.get("mobile_base", {}).get(
                        "driver_cmd_vel_topic", "/robot_driver/cmd_vel"
                    )
                )
                components[name]["command_gated"] = any(
                    driver_topic in str(item.get("args", ""))
                    for item in matches
                )
        return components

    def _readiness(
        self,
        components: dict[str, Any],
        mode: str,
        ros_runtime: dict[str, bool],
    ) -> dict[str, bool]:
        base_running = bool(components.get("base", {}).get("running"))
        base_gate_running = bool(components.get("base_gate", {}).get("running"))
        base_command_gated = bool(components.get("base", {}).get("command_gated"))
        arm_driver_ready = bool(
            components.get("control_authority", {}).get("running")
        )
        drivers_ready = arm_driver_ready
        enabled = mode != "disabled"
        required = MODE_COMPONENTS.get(mode, ())
        process_ready = (
            bool(required)
            and all(components.get(name, {}).get("running") for name in required)
        )
        autonomous_interfaces_ready = all(
            ros_runtime.get(name, False)
            for name in (
                "arm_hardware_active",
                "joint_states_ready",
                "gripper_state_ready",
                "control_authority_intent_ready",
                "agent_ready",
                "agent_debug_ready",
            )
        )
        return {
            "base_command_gated": base_command_gated,
            "base_ready": base_running and base_gate_running and base_command_gated,
            "drivers_ready": drivers_ready,
            "enabled": enabled,
            "runtime_ready": process_ready
            and autonomous_interfaces_ready
            if mode == "autonomous"
            else False,
            "navigation_process_ready": base_command_gated
            and all(
                components.get(name, {}).get("running")
                for name in NAVIGATION_COMPONENTS
            ),
            "navigation_interfaces_ready": all(
                ros_runtime.get(name, False)
                for name in (
                    "nav2_action_ready",
                    "nav2_behavior_actions_ready",
                    "nav2_active",
                )
            ),
            "autonomous_interfaces_ready": autonomous_interfaces_ready,
        }

    @staticmethod
    def _capability_status(
        components: dict[str, Any],
        ros_runtime: dict[str, bool],
        readiness: dict[str, bool],
    ) -> dict[str, dict[str, bool]]:
        arm_process = bool(components.get("control_authority", {}).get("running"))
        return {
            "arm": {
                "process_ready": bool(arm_process),
                "interface_ready": bool(
                    ros_runtime.get("arm_hardware_active")
                    or ros_runtime.get("arm_hardware_inactive")
                ),
            },
            "base": {
                "process_ready": bool(readiness.get("base_ready")),
                "interface_ready": bool(ros_runtime.get("base_odometry_ready")),
            },
            "slide": {
                "process_ready": bool(components.get("slide", {}).get("running")),
                "interface_ready": bool(
                    ros_runtime.get("slide_action_ready")
                    and ros_runtime.get("slide_stop_service_ready")
                    and ros_runtime.get("slide_status_service_ready")
                ),
            },
            "camera": {
                "process_ready": bool(components.get("camera", {}).get("running")),
                "interface_ready": bool(ros_runtime.get("camera_rgbd_ready")),
            },
            "lidar": {
                "process_ready": bool(
                    components.get("lidar", {}).get("running")
                    and components.get("scan", {}).get("running")
                ),
                "interface_ready": bool(ros_runtime.get("lidar_ready")),
            },
            "navigation": {
                "process_ready": bool(readiness.get("navigation_process_ready")),
                "interface_ready": bool(readiness.get("navigation_interfaces_ready")),
            },
            "digital_io": {
                "process_ready": bool(ros_runtime.get("digital_io_command_ready")),
                "interface_ready": bool(ros_runtime.get("digital_io_command_ready")),
            },
        }

    def _status_warnings(
        self,
        *,
        components: dict[str, Any],
        mode: str,
        ros_runtime: dict[str, bool],
        readiness: dict[str, bool],
        camera_calibrated: bool,
        camera_tf_ready: bool,
        calibration_reason: str,
        missing_auxiliary: list[str],
    ) -> list[str]:
        return [
            *_camera_status_warnings(
                calibrated=camera_calibrated,
                tf_ready=camera_tf_ready,
                calibration_reason=calibration_reason,
            ),
            *_driver_status_warnings(
                components=components,
                mode=mode,
                ros_runtime=ros_runtime,
                readiness=readiness,
                missing_auxiliary=missing_auxiliary,
            ),
            *_mode_status_warnings(
                components=components,
                mode=mode,
                ros_runtime=ros_runtime,
                readiness=readiness,
            ),
            *_hardware_capability_warnings(
                components=components,
                ros_runtime=ros_runtime,
                readiness=readiness,
            ),
            *_external_process_warnings(components),
        ]

    def _ros_runtime_status(self, components: dict[str, Any]) -> dict[str, bool]:
        arm_stack_running = bool(
            components.get("control_authority", {}).get("running")
        )
        nav2_running = bool(components.get("nav2", {}).get("running"))
        agent_running = bool(components.get("agent", {}).get("running"))
        result = {
            "moveit_ready": False,
            "nav2_action_ready": False,
            "nav2_behavior_actions_ready": False,
            "nav2_active": False,
            "agent_ready": False,
            "agent_debug_ready": False,
            # This remains false until the authority exposes the dedicated
            # Robot Agent intent contract. Direct MoveIt/controller access is
            # deliberately no longer accepted as readiness.
            "control_authority_intent_ready": False,
            "arm_hardware_inactive": False,
            "arm_hardware_active": False,
            "gripper_actions_ready": False,
            "joint_states_ready": False,
            "gripper_state_ready": False,
            "base_odometry_ready": False,
            "camera_rgbd_ready": False,
            "lidar_points_ready": False,
            "laser_scan_ready": False,
            "lidar_ready": False,
            "slide_action_ready": False,
            "slide_stop_service_ready": False,
            "slide_status_service_ready": False,
            "digital_io_command_ready": False,
        }
        if arm_stack_running:
            arm_control = self.ros2_config.get("arm_control", {})
            result["control_authority_intent_ready"] = (
                authority_intent_capability_ready(
                    base_url=str(
                        arm_control.get(
                            "authority_api_base", "http://127.0.0.1:8766/api/v1"
                        )
                    ),
                    token_file=str(
                        arm_control.get(
                            "authority_token_file",
                            "/home/openarm/.config/creo-studio/robot-api.token",
                        )
                    ),
                )
            )
        running = any(item.get("running") for item in components.values())
        topic_names = set(
            self._ros_cli(["topic", "list"], timeout_s=4.0).splitlines()
        ) if running else set()
        action_names = set(
            self._ros_cli(["action", "list"], timeout_s=4.0).splitlines()
        ) if running else set()
        service_names = set(
            self._ros_cli(["service", "list"], timeout_s=4.0).splitlines()
        ) if running else set()

        state_config = self.ros2_config.get("state", {})
        moveit_config = self.ros2_config.get("moveit", {})
        mobile_config = self.ros2_config.get("mobile_base", {})
        navigation_config = self.ros2_config.get("navigation", {})
        node_config = self.ros2_config.get("node", {})
        camera_config = self.ros2_config.get("camera", {})
        lidar_config = self.ros2_config.get("lidar", {})
        slide_config = self.ros2_config.get("slide", {})
        joint_states_topic = str(state_config.get("joint_states_topic", "/joint_states"))
        result["joint_states_ready"] = joint_states_topic in topic_names
        gripper_state_topic = state_config.get("gripper_state_topic")
        result["gripper_state_ready"] = bool(
            result["joint_states_ready"]
            if not gripper_state_topic
            else str(gripper_state_topic) in topic_names
        )
        result["base_odometry_ready"] = str(
            mobile_config.get("odom_topic", "/odom")
        ) in topic_names
        camera_topics = {
            str(camera_config.get("rgb_topic", "/camera/camera/color/image_raw")),
            str(
                camera_config.get(
                    "depth_topic",
                    "/camera/camera/aligned_depth_to_color/image_raw",
                )
            ),
            str(
                camera_config.get(
                    "camera_info_topic", "/camera/camera/color/camera_info"
                )
            ),
        }
        result["camera_rgbd_ready"] = camera_topics.issubset(topic_names)
        result["lidar_points_ready"] = str(
            lidar_config.get("point_cloud_topic", "/livox/lidar")
        ) in topic_names
        result["laser_scan_ready"] = str(
            lidar_config.get("scan_topic", "/scan")
        ) in topic_names
        result["lidar_ready"] = bool(
            result["lidar_points_ready"] and result["laser_scan_ready"]
        )
        result["slide_action_ready"] = str(
            slide_config.get("action_name", "/linear_slide/move")
        ) in action_names
        result["slide_stop_service_ready"] = str(
            slide_config.get("stop_service", "/linear_slide/stop")
        ) in service_names
        result["slide_status_service_ready"] = str(
            slide_config.get("status_service", "/linear_slide/status")
        ) in service_names

        digital_io = self.hardware_io_config.get("digital_io", {})
        if isinstance(digital_io, dict) and str(
            digital_io.get("backend", "ros_topic")
        ).strip().lower() == "ros_topic":
            command_topic = str(
                digital_io.get("topic_name", "/openarm/digital_outputs")
            )
            if command_topic in topic_names:
                info = self._ros_cli(
                    ["topic", "info", command_topic], timeout_s=4.0
                )
                result["digital_io_command_ready"] = (
                    _ros_graph_count(info, "Subscription count") > 0
                )
        elif isinstance(digital_io, dict):
            result["digital_io_command_ready"] = str(
                digital_io.get("service_name", "/openarm/set_digital_output")
            ) in service_names
        if arm_stack_running:
            hardware = _strip_ansi(
                self._ros_cli(["control", "list_hardware_components"], timeout_s=4.0)
            )
            states = _hardware_component_states(hardware)
            arm_states = {
                states.get("openarm_left_hardware_interface"),
                states.get("openarm_right_hardware_interface"),
            }
            result["arm_hardware_inactive"] = arm_states == {"inactive"}
            result["arm_hardware_active"] = arm_states == {"active"}
        if arm_stack_running or nav2_running:
            result["moveit_ready"] = str(
                moveit_config.get("action_name", "/move_action")
            ) in action_names
            result["nav2_action_ready"] = str(
                navigation_config.get("action_name", "/navigate_to_pose")
            ) in action_names
            result["nav2_behavior_actions_ready"] = {
                str(
                    navigation_config.get(
                        "drive_on_heading_action_name", "/drive_on_heading"
                    )
                ),
                str(navigation_config.get("spin_action_name", "/spin")),
            }.issubset(action_names)
            result["gripper_actions_ready"] = {
                str(
                    moveit_config.get(
                        "left_gripper_action",
                        "/left_gripper_controller/gripper_cmd",
                    )
                ),
                str(
                    moveit_config.get(
                        "right_gripper_action",
                        "/right_gripper_controller/gripper_cmd",
                    )
                ),
            }.issubset(action_names)
        if nav2_running:
            lifecycle = self._ros_cli(["lifecycle", "get", "/bt_navigator"], timeout_s=4.0)
            result["nav2_active"] = lifecycle.strip().startswith("active")
        if agent_running:
            nodes = self._ros_cli(["node", "list"], timeout_s=4.0)
            configured_node = "/" + str(
                node_config.get("name", "robot_agent_node")
            ).strip("/")
            node_ready = any(
                name in set(nodes.splitlines())
                for name in (configured_node, "/robot_agent")
            )
            task_topics = {
                str(node_config.get("instruction_topic", "/robot_agent/instruction")),
                str(node_config.get("result_topic", "/robot_agent/result")),
            }
            debug_topics = {
                str(
                    node_config.get(
                        "debug_command_topic", "/robot_agent/debug_command"
                    )
                ),
                str(
                    node_config.get(
                        "debug_result_topic", "/robot_agent/debug_result"
                    )
                ),
            }
            result["agent_ready"] = node_ready and task_topics.issubset(topic_names)
            result["agent_debug_ready"] = node_ready and debug_topics.issubset(
                topic_names
            )
        return result

    def _ros_cli(self, args: list[str], *, timeout_s: float) -> str:
        env = os.environ.copy()
        env["ROS2CLI_NO_DAEMON"] = "1"
        try:
            completed = subprocess.run(
                ["/opt/ros/humble/bin/ros2", *args],
                cwd=self.repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return completed.stdout if completed.returncode == 0 else ""

    def start_auto_driver_monitor(self, *, interval_s: float = 10.0) -> None:
        if self._auto_thread and self._auto_thread.is_alive():
            return
        interval_s = _positive_finite(interval_s, "driver monitor interval_s")
        self._auto_stop.clear()

        def monitor() -> None:
            while not self._auto_stop.is_set():
                try:
                    self.ensure_drivers_ready()
                except Exception as exc:
                    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 驱动层自动启动失败：{exc}")
                self._auto_stop.wait(interval_s)

        self._auto_thread = threading.Thread(
            target=monitor,
            name="robot-driver-autostart",
            daemon=True,
        )
        self._auto_thread.start()

    def stop_auto_driver_monitor(self) -> None:
        self._auto_stop.set()
        if self._auto_thread and self._auto_thread.is_alive():
            self._auto_thread.join(timeout=2.0)

    def ensure_drivers_ready(self) -> dict[str, Any]:
        """Start Agent-owned auxiliaries and observe the external arm authority."""
        with self._lock:
            self._refresh_optional_components()
            current = self.status()["mode"]
            if current == "fault":
                raise RuntimeError("检测到控制模式冲突，不能自动整理驱动层。")
            required = DRIVER_COMPONENTS
            self._check_can_interfaces(required)
            auxiliary = tuple(
                name
                for name in AUXILIARY_DRIVER_COMPONENTS
                if name in self.specs and self._component_enabled(name)
            )
            started: list[str] = []
            external_missing: list[str] = []
            for name in required:
                if self._is_running(name):
                    continue
                if self.specs[name].externally_managed:
                    external_missing.append(name)
                    continue
                self._start_component(name)
                started.append(name)
            auxiliary_failures: dict[str, str] = {}
            for name in auxiliary:
                if self._is_running(name):
                    continue
                try:
                    self._check_can_interfaces((name,))
                    self._start_component(name)
                    started.append(name)
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    auxiliary_failures[name] = str(exc)
            result = self.status()
            result.update(
                {
                    "command": "drivers-start",
                    "started": started,
                    "external_authority_missing": external_missing,
                    "auxiliary_start_failures": auxiliary_failures,
                    "message": (
                        "OpenArm控制权威未运行；Robot Agent保持机械臂动作失效关闭。"
                        if external_missing
                        else "辅助组件已启动；部分非机械臂能力不可用。"
                        if auxiliary_failures
                        else "Agent辅助驱动启动命令已发出；机械臂仍由OpenArm控制权威管理。"
                        if started
                        else "OpenArm控制权威与Agent辅助驱动已经就绪。"
                    ),
                }
            )
            return result

    def _refresh_optional_components(self) -> None:
        camera_mount = _camera_mount_component_spec(
            self.repo_root / "agent" / "open" / "profiles" / "calibration_profile.yaml"
        )
        if camera_mount is not None:
            self.specs[camera_mount.name] = camera_mount

    def _component_enabled(self, name: str) -> bool:
        section_name = {
            "base": "mobile_base",
            "base_gate": "mobile_base",
            "base_to_body_tf": "mobile_base",
            "slide": "slide",
            "lidar": "lidar",
            "lidar_tf": "lidar",
            "scan": "lidar",
            "camera": "camera",
            "camera_mount_tf": "camera",
        }.get(name)
        if section_name is None:
            return True
        section = self.ros2_config.get(section_name, {})
        if not isinstance(section, dict):
            return False
        value = section.get("enabled", True)
        return _strict_bool(value, f"ros2_config.{section_name}.enabled")

    def enable(self, mode: str, *, confirmed: bool, operator_ready: bool) -> dict[str, Any]:
        if str(mode or "").strip().lower() == "teach":
            raise RuntimeError(
                "示教控制已归口到Creo Robot Service；Robot System Manager不再提供teach模式。"
            )
        mode = _validate_mode(mode)
        _require_operator_confirmation(confirmed, operator_ready)
        with self._lock:
            self._check_can_interfaces(MODE_START_COMPONENTS[mode])
            current = self.status()["mode"]
            self._prepare_enable(mode, current)
            started, optional_failures = self._start_mode(mode)
            result = self.status()
            result.update(
                {
                    "command": "enable",
                    "requested_mode": mode,
                    "started": started,
                    "optional_start_failures": optional_failures,
                    "message": (
                        "机器人已使能；部分辅助能力启动失败，请查看告警。"
                        if optional_failures
                        else "机器人使能命令已发出；请继续执行运行前检查。"
                        if started
                        else "机器人已经处于所选使能模式。"
                    ),
                }
            )
            return result

    def _prepare_enable(self, mode: str, current: str) -> None:
        if current == "fault":
            raise RuntimeError("检测到控制模式冲突，请先停止整机。")
        if current in VALID_MODES and current != mode:
            raise RuntimeError(
                f"当前为 {current} 模式；请使用安全模式切换，"
                f"不能直接叠加启动 {mode}。"
            )
        if current in VALID_MODES:
            return
        self.ensure_drivers_ready()
        if not self._is_running("control_authority"):
            raise RuntimeError(
                "OpenArm机器级控制权威未运行；禁止启动自主Agent。"
            )

    def _start_mode(self, mode: str) -> tuple[list[str], dict[str, str]]:
        required_started: list[str] = []
        optional_started: list[str] = []
        optional_failures: dict[str, str] = {}
        try:
            for name in MODE_START_COMPONENTS[mode]:
                if not self._is_running(name):
                    self._start_component(name)
                    required_started.append(name)
            for name in MODE_OPTIONAL_START_COMPONENTS[mode]:
                if self._is_running(name):
                    continue
                try:
                    self._start_component(name)
                    optional_started.append(name)
                except (
                    OSError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as exc:
                    optional_failures[name] = str(exc)
            self._require_mode_ready(mode)
        except Exception:
            self._rollback_mode_start(mode, optional_started)
            raise
        return required_started + optional_started, optional_failures

    def _require_mode_ready(self, mode: str) -> None:
        ready = self._wait_for_mode_ready(mode)
        ready_key = "autonomous_ready"
        if ready.get(ready_key):
            return
        default_reason = "OpenArm受控意图或Agent接口未就绪"
        reason = "; ".join(ready.get("warnings") or []) or default_reason
        raise RuntimeError(f"自主控制模式启动失败：{reason}")

    def _rollback_mode_start(
        self, mode: str, optional_started: list[str]
    ) -> None:
        # Return the whole requested mode to the motion-safe driver-ready layer.
        rollback = MODE_START_COMPONENTS[mode] + tuple(optional_started)
        for name in reversed(rollback):
            self._stop_component(name, include_external=True)
        self.ensure_drivers_ready()

    def _wait_for_mode_ready(self, mode: str) -> dict[str, Any]:
        _validate_mode(mode)
        ready_key = "autonomous_ready"
        deadline = time.monotonic() + self.autonomous_ready_timeout_s
        result = self.status()
        while not result.get(ready_key) and time.monotonic() < deadline:
            time.sleep(0.25)
            result = self.status()
        return result

    def start(self, mode: str, *, confirmed: bool, operator_ready: bool) -> dict[str, Any]:
        """Backward-compatible alias for enable()."""
        return self.enable(mode, confirmed=confirmed, operator_ready=operator_ready)

    def disable(self, *, confirmed: bool, operator_ready: bool, include_external: bool = True) -> dict[str, Any]:
        _require_operator_confirmation(confirmed, operator_ready)
        with self._lock:
            self._best_effort_base_stop()
            stopped: list[str] = []
            for name in ("agent", "nav2"):
                if self._stop_component(name, include_external=include_external):
                    stopped.append(name)
            time.sleep(0.5)
            result = self.ensure_drivers_ready()
            result.update(
                {
                    "command": "disable",
                    "stopped": stopped,
                    "message": "Robot Agent已停止；OpenArm控制权威保持独立运行并负责机械臂安全状态。",
                }
            )
            return result

    def stop(self, *, confirmed: bool, operator_ready: bool, include_external: bool = True) -> dict[str, Any]:
        """Backward-compatible alias for disable()."""
        return self.disable(
            confirmed=confirmed,
            operator_ready=operator_ready,
            include_external=include_external,
        )

    def switch_mode(self, mode: str, *, confirmed: bool, operator_ready: bool) -> dict[str, Any]:
        mode = _validate_mode(mode)
        _require_operator_confirmation(confirmed, operator_ready)
        with self._lock:
            current = self.status()["mode"]
            if current == mode:
                result = self.enable(mode, confirmed=True, operator_ready=True)
                result["command"] = "switch"
                result["message"] = f"已经处于 {mode} 模式。"
                return result
            if current in VALID_MODES:
                self.disable(confirmed=True, operator_ready=True, include_external=True)
            result = self.enable(mode, confirmed=True, operator_ready=True)
            result["command"] = "switch"
            result["previous_mode"] = current
            result["message"] = f"已从 {current} 切换到 {mode}；请重新执行运行前检查。"
            return result

    def initialize_navigation(
        self,
        *,
        x: float,
        y: float,
        yaw: float,
        confirmed: bool,
        operator_ready: bool,
    ) -> dict[str, Any]:
        _require_operator_confirmation(confirmed, operator_ready)
        x = _finite_number(x, "navigation initial x")
        y = _finite_number(y, "navigation initial y")
        yaw = _finite_number(yaw, "navigation initial yaw")
        with self._lock:
            if not self._is_running("nav2"):
                raise RuntimeError("Nav2 尚未启动；请先启动或切换到自主模式。")
            quaternion_z = sin(yaw * 0.5)
            quaternion_w = cos(yaw * 0.5)
            covariance = [0.0] * 36
            covariance[0] = 0.25
            covariance[7] = 0.25
            covariance[35] = 0.0685
            message = {
                "header": {"frame_id": "map"},
                "pose": {
                    "pose": {
                        "position": {"x": x, "y": y, "z": 0.0},
                        "orientation": {"x": 0.0, "y": 0.0, "z": quaternion_z, "w": quaternion_w},
                    },
                    "covariance": covariance,
                },
            }
            completed = subprocess.run(
                [
                    "/opt/ros/humble/bin/ros2",
                    "topic",
                    "pub",
                    "--once",
                    "--qos-durability",
                    "transient_local",
                    "/initialpose",
                    "geometry_msgs/msg/PoseWithCovarianceStamped",
                    json.dumps(message),
                ],
                cwd=self.repo_root,
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(f"设置导航初始位姿失败：{completed.stderr.strip() or completed.stdout.strip()}")
            active = False
            for _attempt in range(20):
                lifecycle = self._ros_cli(["lifecycle", "get", "/bt_navigator"], timeout_s=2.0)
                if lifecycle.strip().startswith("active"):
                    active = True
                    break
                time.sleep(0.25)
            result = self.status()
            result.update(
                {
                    "command": "nav-initialize",
                    "initial_pose": {"x": float(x), "y": float(y), "yaw": float(yaw)},
                    "message": "导航初始位姿已设置，Nav2 已激活。" if active else "初始位姿已发送，但 Nav2 尚未激活；请检查 TF、地图和 AMCL。",
                }
            )
            if not active:
                result["ok"] = False
            return result

    def _is_running(self, name: str) -> bool:
        return self._supervisor.is_running(name)

    def _start_component(self, name: str) -> None:
        self._supervisor.start(name)

    def _stop_component(self, name: str, *, include_external: bool) -> bool:
        return self._supervisor.stop(name, include_external=include_external)

    def _best_effort_base_stop(self) -> None:
        if not self._is_running("base"):
            return
        mobile_base = self.ros2_config.get("mobile_base", {})
        topics = {
            str(mobile_base.get("cmd_vel_topic", "/cmd_vel")),
            str(
                mobile_base.get(
                    "driver_cmd_vel_topic", "/robot_driver/cmd_vel"
                )
            ),
        }
        for topic in sorted(topics):
            try:
                subprocess.run(
                    [
                        "/opt/ros/humble/bin/ros2",
                        "topic",
                        "pub",
                        "--once",
                        topic,
                        "geometry_msgs/msg/Twist",
                        "{linear: {x: 0.0}, angular: {z: 0.0}}",
                    ],
                    cwd=self.repo_root,
                    env=os.environ.copy(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _check_can_interfaces(self, component_names: Sequence[str]) -> None:
        if not self.require_can:
            return
        interface_names = sorted(
            {
                interface_name
                for component_name in component_names
                for interface_name in COMPONENT_CAN_INTERFACES.get(
                    component_name, ()
                )
            }
        )
        missing: list[str] = []
        down: list[str] = []
        for name in interface_names:
            state_path = Path("/sys/class/net") / name / "operstate"
            if not state_path.exists():
                missing.append(name)
                continue
            if state_path.read_text(encoding="utf-8").strip() not in {"up", "unknown"}:
                down.append(name)
        if missing or down:
            details = []
            if missing:
                details.append("缺失 " + ", ".join(missing))
            if down:
                details.append("未启用 " + ", ".join(down))
            raise RuntimeError("CAN 预检失败：" + "；".join(details))

    def _reap(self) -> None:
        self._supervisor.reap()


def _validate_mode(mode: str) -> str:
    value = str(mode or "").strip().lower()
    if value == "teach":
        raise ValueError("示教模式已归口到Creo Robot Service")
    if value not in VALID_MODES:
        raise ValueError("mode 必须是 autonomous")
    return value


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是有限数值") from None
    if not isfinite(result):
        raise ValueError(f"{name} 必须是有限数值")
    return result


def _non_negative_finite(value: Any, name: str) -> float:
    result = _finite_number(value, name)
    if result < 0.0:
        raise ValueError(f"{name} 必须是非负有限值")
    return result


def _positive_finite(value: Any, name: str) -> float:
    result = _finite_number(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} 必须是正的有限值")
    return result


def _require_operator_confirmation(confirmed: bool, operator_ready: bool) -> None:
    if confirmed is not True:
        raise ValueError("必须先确认现场安全。")
    if operator_ready is not True:
        raise ValueError("切换机械臂增益会短暂重启控制栈；必须先确认人员已扶稳双臂。")


def _mode_from_components(components: dict[str, Any]) -> str:
    if components.get("agent", {}).get("running"):
        return "autonomous"
    return "disabled"


def _camera_status_warnings(
    *, calibrated: bool, tf_ready: bool, calibration_reason: str
) -> list[str]:
    if not calibrated:
        return [calibration_reason]
    if not tf_ready:
        return ["D435 外参已记录但安装 TF 尚未运行；禁止自动抓取和示教位姿采集。"]
    return []


def _driver_status_warnings(
    *,
    components: dict[str, Any],
    mode: str,
    ros_runtime: dict[str, bool],
    readiness: dict[str, bool],
    missing_auxiliary: list[str],
) -> list[str]:
    warnings: list[str] = []
    if not components.get("control_authority", {}).get("running"):
        warnings.append(
            "OpenArm机器级控制权威未运行；Robot Agent禁止任何机械臂动作。"
        )
    if (
        components.get("base", {}).get("running")
        and not readiness["base_command_gated"]
    ):
        warnings.append(
            "底盘仍使用旧的直连 /cmd_vel 驱动；需重启底盘驱动后才能进入受控两层结构。"
        )
    if not readiness["drivers_ready"] and mode not in VALID_MODES:
        missing = [
            name
            for name in DRIVER_COMPONENTS
            if not components.get(name, {}).get("running")
        ]
        warnings.append("驱动层尚未就绪：" + ", ".join(missing))
    if missing_auxiliary:
        warnings.append(
            "辅助组件未运行（不影响机械臂示教或重力补偿）："
            + ", ".join(missing_auxiliary)
        )
    return warnings


def _mode_status_warnings(
    *,
    components: dict[str, Any],
    mode: str,
    ros_runtime: dict[str, bool],
    readiness: dict[str, bool],
) -> list[str]:
    warnings: list[str] = []
    if (
        components.get("nav2", {}).get("running")
        and not ros_runtime.get("nav2_active")
    ):
        warnings.append(
            "Nav2 已启动但尚未激活；需先在地图中设置机器人初始位姿，不能发送导航目标。"
        )
    if mode == "autonomous" and not components.get("nav2", {}).get("running"):
        warnings.append("Nav2 未运行；机械臂自主控制仍可使用，底盘导航不可用。")
    if mode == "autonomous" and not readiness["autonomous_interfaces_ready"]:
        warnings.append("自主Agent进程存在，但OpenArm受控意图接口或Agent接口尚未就绪。")
    return warnings


def _hardware_capability_warnings(
    *,
    components: dict[str, Any],
    ros_runtime: dict[str, bool],
    readiness: dict[str, bool],
) -> list[str]:
    warnings: list[str] = []
    if components.get("base", {}).get("running") and not readiness.get("base_ready"):
        warnings.append("底盘驱动已运行，但受控 /cmd_vel 命令门未就绪。")
    if readiness.get("base_ready") and not ros_runtime.get("base_odometry_ready"):
        warnings.append("底盘驱动与命令门已运行，但 /odom 尚未出现。")
    if components.get("nav2", {}).get("running") and not ros_runtime.get(
        "nav2_behavior_actions_ready"
    ):
        warnings.append("Nav2 已运行，但前后相对移动或旋转 Action 尚未就绪。")
    if components.get("slide", {}).get("running") and not (
        ros_runtime.get("slide_action_ready")
        and ros_runtime.get("slide_stop_service_ready")
        and ros_runtime.get("slide_status_service_ready")
    ):
        warnings.append("升降轴进程已运行，但移动、停止或状态接口尚未就绪。")
    if components.get("camera", {}).get("running") and not ros_runtime.get(
        "camera_rgbd_ready"
    ):
        warnings.append("相机进程已运行，但同步 RGB、深度或内参话题不完整。")
    if components.get("lidar", {}).get("running") and not ros_runtime.get(
        "lidar_ready"
    ):
        warnings.append("雷达进程已运行，但点云或 /scan 话题尚未就绪。")
    if components.get("agent", {}).get("running") and not ros_runtime.get(
        "digital_io_command_ready"
    ):
        warnings.append("数字 IO 没有可用的 ROS 接收端；泵和阀命令将被拒绝。")
    if components.get("agent", {}).get("running") and not ros_runtime.get(
        "agent_debug_ready"
    ):
        warnings.append("Agent 调试命令/结果话题不完整；GUI 点位和点动功能不可用。")
    return warnings


def _external_process_warnings(components: dict[str, Any]) -> list[str]:
    has_external_process = any(
        item["running"] and not item["managed"]
        for item in components.values()
    )
    if not has_external_process:
        return []
    return ["检测到管理器启动前已运行的外部 ROS 进程；状态可见，切换或停止时需现场确认。"]


def _strip_ansi(value: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", value)


def _hardware_component_states(output: str) -> dict[str, str]:
    states: dict[str, str] = {}
    current_name = ""
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("name:"):
            current_name = stripped.split(":", 1)[1].strip()
        elif current_name and stripped.startswith("state:"):
            match = re.search(r"label=([a-z_]+)", stripped)
            if match:
                states[current_name] = match.group(1)
                current_name = ""
    return states


def _ros_graph_count(output: str, label: str) -> int:
    pattern = re.compile(rf"^{re.escape(label)}:\s*(\d+)\s*$", re.MULTILINE)
    match = pattern.search(_strip_ansi(output))
    return int(match.group(1)) if match else 0


def _load_json_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError:
            return {}
        value = yaml.safe_load(text)
    return value if isinstance(value, dict) else {}


def _runtime_ros2_config(repo_root: Path) -> dict[str, Any]:
    base = _load_json_yaml(
        repo_root / "agent" / "open" / "profiles" / "ros2_config.yaml"
    )
    profile_path = os.getenv("ROBOT_AGENT_RUNTIME_PROFILE", "").strip()
    if not profile_path:
        return base
    profile = _load_json_yaml(Path(profile_path).expanduser())
    if profile.get("enabled") is not True:
        return base
    overlay = profile.get("ros2_config", {})
    if not isinstance(overlay, dict):
        raise ValueError("runtime profile ros2_config must be an object")
    return _deep_merge(base, overlay)


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _camera_extrinsics_ready(path: Path) -> tuple[bool, str]:
    data = _load_json_yaml(path)
    metadata = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
    transform = next(
        (
            item
            for item in data.get("static_transforms", [])
            if isinstance(item, dict) and item.get("name") == "d435_mount"
        ),
        None,
    )
    if not isinstance(transform, dict):
        return False, "未找到 D435 安装外参。"
    xyz = transform.get("xyz", [])
    rpy = transform.get("rpy", [])
    if not isinstance(xyz, (list, tuple)) or not isinstance(rpy, (list, tuple)):
        return False, "D435 安装外参必须是 6 个有限数值。"
    values = list(xyz) + list(rpy)
    if len(values) != 6 or any(isinstance(value, bool) for value in values):
        return False, "D435 安装外参必须是 6 个有限数值。"
    try:
        numeric_values = [float(value) for value in values]
    except (TypeError, ValueError):
        return False, "D435 安装外参必须是 6 个有限数值。"
    if not all(isfinite(value) for value in numeric_values):
        return False, "D435 安装外参必须是 6 个有限数值。"
    nonzero = any(abs(value) > 1e-9 for value in numeric_values)
    calibrated_at = metadata.get("calibrated_at")
    if not isinstance(calibrated_at, str) or not calibrated_at.strip() or not nonzero:
        return False, "D435 到机器人基座的外参尚未标定；允许识别测试，禁止据此自动抓取。"
    return True, "D435 安装外参已记录。"


def _camera_mount_component_spec(path: Path) -> ComponentSpec | None:
    ready, _reason = _camera_extrinsics_ready(path)
    if not ready:
        return None
    data = _load_json_yaml(path)
    transform = next(
        (
            item
            for item in data.get("static_transforms", [])
            if isinstance(item, dict) and item.get("name") == "d435_mount"
        ),
        None,
    )
    if not isinstance(transform, dict):
        return None
    xyz = [float(value) for value in transform.get("xyz", [])]
    rpy = [float(value) for value in transform.get("rpy", [])]
    if len(xyz) != 3 or len(rpy) != 3:
        return None
    parent_frame = str(transform.get("parent_frame") or "openarm_body_link0")
    child_frame = str(transform.get("child_frame") or "camera_link")
    ros2 = "/opt/ros/humble/bin/ros2"
    return ComponentSpec(
        "camera_mount_tf",
        (
            ros2,
            "run",
            "tf2_ros",
            "static_transform_publisher",
            "--x",
            str(xyz[0]),
            "--y",
            str(xyz[1]),
            "--z",
            str(xyz[2]),
            "--yaw",
            str(rpy[2]),
            "--pitch",
            str(rpy[1]),
            "--roll",
            str(rpy[0]),
            "--frame-id",
            parent_frame,
            "--child-frame-id",
            child_frame,
            "--ros-args",
            "-r",
            "__node:=tf_openarm_body_to_d435",
        ),
        ("ros2 run tf2_ros static_transform_publisher", "tf_openarm_body_to_d435"),
    )


def _foundationpose_status(path: Path) -> dict[str, Any]:
    data = _load_json_yaml(path)
    config = data.get("foundationpose", {}) if isinstance(data.get("foundationpose"), dict) else {}
    if isinstance(config.get("foundationpose"), dict):
        config = config["foundationpose"]
    service = config.get("service", {}) if isinstance(config.get("service"), dict) else {}
    enabled = _strict_bool(config.get("enabled", False), "foundationpose.enabled")
    return {
        "enabled": enabled,
        "base_url": str(service.get("base_url") or ""),
        "configured": enabled and bool(service.get("base_url")),
    }


def _strict_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="robotctl",
        description="JLI Eureka D1 两层启动管理：驱动就绪与机器人使能",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("serve")
    subparsers.add_parser("status")
    subparsers.add_parser("drivers-start", help="启动第一层硬件驱动，不使能执行器")
    for command in ("enable", "start", "switch"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--mode", choices=sorted(VALID_MODES), required=True)
        subparser.add_argument("--confirmed", "--confirm-safe", action="store_true")
        subparser.add_argument("--operator-ready", "--arms-supported", action="store_true")
    for command in ("disable", "stop"):
        stop_parser = subparsers.add_parser(command)
        stop_parser.add_argument("--confirmed", "--confirm-safe", action="store_true")
        stop_parser.add_argument("--operator-ready", "--arms-supported", action="store_true")
        stop_parser.add_argument("--managed-only", action="store_true")
    nav_parser = subparsers.add_parser("nav-initialize")
    nav_parser.add_argument("--x", type=float, required=True)
    nav_parser.add_argument("--y", type=float, required=True)
    nav_parser.add_argument("--yaw", type=float, required=True)
    nav_parser.add_argument("--confirmed", action="store_true")
    nav_parser.add_argument("--operator-ready", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "serve":
        manager = RobotSystemManager()
        manager.start_auto_driver_monitor()
        server = create_server(args.host, args.port, manager)
        print(f"robot system manager: http://{args.host}:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            manager.stop_auto_driver_monitor()
            server.server_close()
        return 0

    payload: dict[str, Any] = {}
    if args.command in {"enable", "start", "switch"}:
        payload.update(mode=args.mode, confirmed=args.confirmed, operator_ready=args.operator_ready)
    elif args.command in {"disable", "stop"}:
        payload.update(
            confirmed=args.confirmed,
            operator_ready=args.operator_ready,
            include_external=not args.managed_only,
        )
    elif args.command == "nav-initialize":
        payload.update(
            x=args.x,
            y=args.y,
            yaw=args.yaw,
            confirmed=args.confirmed,
            operator_ready=args.operator_ready,
        )
    timeout_s = 90.0 if args.command in {"enable", "start", "switch"} else 30.0
    result = request_manager(
        args.command,
        payload,
        host=args.host,
        port=args.port,
        timeout_s=timeout_s,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
