from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import os
from typing import Any


ROS2_EXECUTABLE = "/opt/ros/humble/bin/ros2"
MOBILE_BASE_CAN_INTERFACE = "can1"
EUREKA_ROOT = os.environ.get("EUREKA_ROOT", "/home/openarm/eureka")


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    argv: tuple[str, ...]
    signature: tuple[str, ...]
    externally_managed: bool = False


def base_component_specs(
    ros2_config: dict[str, Any] | None = None,
) -> dict[str, ComponentSpec]:
    """Return static process specs; calibration-derived TF stays dynamic."""

    config = ros2_config or {}
    frames = config.get("frames", {})
    lidar = config.get("lidar", {})
    mobile_base = config.get("mobile_base", {})
    navigation = config.get("navigation", {})
    lidar_mount = lidar.get("mount", {})
    body_mount = frames.get("base_to_body", {})
    driver_cmd_vel = str(
        mobile_base.get("driver_cmd_vel_topic", "/robot_driver/cmd_vel")
    )
    cmd_vel = str(mobile_base.get("cmd_vel_topic", "/cmd_vel"))
    point_cloud = str(lidar.get("point_cloud_topic", "/livox/lidar"))
    scan_topic = str(lidar.get("scan_topic", "/scan"))
    lidar_parent = str(lidar_mount.get("parent_frame", "base_link"))
    lidar_frame = str(lidar_mount.get("child_frame", "livox_frame"))
    lidar_xyz = _triple(lidar_mount.get("xyz"), (0.300, 0.028, 0.320))
    lidar_rpy = _triple(lidar_mount.get("rpy"), (0.0, 0.0, 0.050))
    body_parent = str(body_mount.get("parent_frame", "base_link"))
    body_frame = str(body_mount.get("child_frame", "openarm_body_link0"))
    body_xyz = _triple(body_mount.get("xyz"), (0.0, 0.0, 0.585))
    body_rpy = _triple(body_mount.get("rpy"), (0.0, 0.0, 0.0))
    ros2 = ROS2_EXECUTABLE
    return {
        "base": ComponentSpec(
            "base",
            (
                ros2,
                "run",
                "ranger_base",
                "ranger_base_node",
                "--ros-args",
                "-p",
                f"port_name:={MOBILE_BASE_CAN_INTERFACE}",
                "-p",
                "publish_odom_tf:=true",
                "-p",
                "simulated_robot:=false",
                "-p",
                "robot_model:=ranger_mini_v3",
                "-r",
                f"/cmd_vel:={driver_cmd_vel}",
            ),
            ("/ranger_base/ranger_base_node",),
        ),
        "lidar": ComponentSpec(
            "lidar",
            (
                ros2,
                "launch",
                "livox_ros_driver2",
                "msg_MID360_launch.py",
                "xfer_format:=0",
            ),
            ("ros2 launch livox_ros_driver2 msg_MID360_launch.py",),
        ),
        "lidar_tf": ComponentSpec(
            "lidar_tf",
            (
                ros2,
                "run",
                "tf2_ros",
                "static_transform_publisher",
                "--x",
                str(lidar_xyz[0]),
                "--y",
                str(lidar_xyz[1]),
                "--z",
                str(lidar_xyz[2]),
                "--yaw",
                str(lidar_rpy[2]),
                "--pitch",
                str(lidar_rpy[1]),
                "--roll",
                str(lidar_rpy[0]),
                "--frame-id",
                lidar_parent,
                "--child-frame-id",
                lidar_frame,
                "--ros-args",
                "-r",
                "__node:=tf_base_to_livox",
            ),
            ("ros2 run tf2_ros static_transform_publisher", "tf_base_to_livox"),
        ),
        "base_to_body_tf": ComponentSpec(
            "base_to_body_tf",
            (
                ros2,
                "run",
                "tf2_ros",
                "static_transform_publisher",
                "--x",
                str(body_xyz[0]),
                "--y",
                str(body_xyz[1]),
                "--z",
                str(body_xyz[2]),
                "--yaw",
                str(body_rpy[2]),
                "--pitch",
                str(body_rpy[1]),
                "--roll",
                str(body_rpy[0]),
                "--frame-id",
                body_parent,
                "--child-frame-id",
                body_frame,
                "--ros-args",
                "-r",
                "__node:=tf_base_to_openarm_body",
            ),
            (
                "ros2 run tf2_ros static_transform_publisher",
                "tf_base_to_openarm_body",
            ),
        ),
        "scan": ComponentSpec(
            "scan",
            (
                ros2,
                "run",
                "pointcloud_to_laserscan",
                "pointcloud_to_laserscan_node",
                "--ros-args",
                "-r",
                f"cloud_in:={point_cloud}",
                "-r",
                f"scan:={scan_topic}",
                "-p",
                "target_frame:=base_link",
                "-p",
                "transform_tolerance:=0.05",
                "-p",
                "min_height:=0.1",
                "-p",
                "max_height:=1.0",
                "-p",
                "angle_min:=-3.14159",
                "-p",
                "angle_max:=3.14159",
                "-p",
                "angle_increment:=0.0087",
                "-p",
                "scan_time:=0.1",
                "-p",
                "range_min:=0.2",
                "-p",
                "range_max:=30.0",
                "-p",
                "use_inf:=true",
            ),
            ("ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node",),
        ),
        "camera": ComponentSpec(
            "camera",
            (
                ros2,
                "launch",
                "realsense2_camera",
                "rs_launch.py",
                "enable_color:=true",
                "enable_depth:=true",
                "align_depth.enable:=true",
                "pointcloud.enable:=false",
                "rgb_camera.color_profile:=640x480x30",
                "depth_module.depth_profile:=640x480x30",
                "initial_reset:=true",
                "publish_tf:=true",
            ),
            ("ros2 launch realsense2_camera rs_launch.py",),
        ),
        "slide": ComponentSpec(
            "slide",
            (
                ros2,
                "launch",
                "openei_slide_driver",
                "sv630n_slide.launch.py",
            ),
            ("ros2 launch openei_slide_driver sv630n_slide.launch.py",),
        ),
        # Architecture A: the OpenArm launch service is the machine-wide sole
        # owner of ros2_control and arm CAN.  RobotSystemManager may observe it
        # for readiness, but ProcessSupervisor must never start or stop it.
        "control_authority": ComponentSpec(
            "control_authority",
            (),
            ("ros2 launch openarm_control policy.launch.py",),
            externally_managed=True,
        ),
        "nav2": ComponentSpec(
            "nav2",
            (
                ros2,
                "launch",
                "nav2_bringup",
                "bringup_launch.py",
                "use_sim_time:=False",
                "map:=/home/openarm/ws_livox/src/agv_bringup/maps/nav2_map.yaml",
                (
                    f"params_file:={EUREKA_ROOT}/agent/open/profiles/nav2_params.yaml"
                ),
            ),
            ("ros2 launch nav2_bringup bringup_launch.py",),
        ),
        "agent": ComponentSpec(
            "agent",
            ("/usr/bin/python3", "-m", "core.execution.ros2_agent_node"),
            ("python3 -m core.execution.ros2_agent_node",),
        ),
        "base_gate": ComponentSpec(
            "base_gate",
            (
                "/usr/bin/python3",
                "-m",
                "core.execution.base_command_gate",
                "--ros-args",
                "-p",
                f"input_topic:={cmd_vel}",
                "-p",
                f"output_topic:={driver_cmd_vel}",
                "-p",
                "max_linear_speed_m_s:="
                + str(navigation.get("max_linear_speed_m_s", 0.26)),
                "-p",
                "max_angular_speed_rad_s:="
                + str(navigation.get("max_angular_speed_rad_s", 1.0)),
            ),
            ("python3 -m core.execution.base_command_gate",),
        ),
    }


def _triple(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if value is None:
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("transform xyz/rpy must contain three finite numbers")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        raise ValueError("transform xyz/rpy must contain three finite numbers") from None
    if not all(isfinite(item) for item in result):
        raise ValueError("transform xyz/rpy must contain three finite numbers")
    return result  # type: ignore[return-value]


# The arm control authority is mandatory but external to Robot Agent. Every
# other device remains an independently managed ROS capability.
DRIVER_COMPONENTS = ("control_authority",)
AUXILIARY_DRIVER_COMPONENTS = (
    "base",
    "base_gate",
    "slide",
    "lidar",
    "lidar_tf",
    "scan",
    "camera",
    "base_to_body_tf",
    "camera_mount_tf",
)
MODE_COMPONENTS = {
    "autonomous": ("agent",),
}
MODE_START_COMPONENTS = {
    "autonomous": ("agent",),
}
MODE_OPTIONAL_START_COMPONENTS = {
    "autonomous": ("nav2",),
}
NAVIGATION_COMPONENTS = (
    "base",
    "base_gate",
    "lidar",
    "lidar_tf",
    "scan",
    "base_to_body_tf",
    "nav2",
)


COMPONENT_CAN_INTERFACES = {
    "base": (MOBILE_BASE_CAN_INTERFACE,),
}
