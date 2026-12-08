from __future__ import annotations

from typing import Any


DEBUG_DATA_PROTOCOL: dict[str, dict[str, Any]] = {
    "perception_visual": {
        "purpose": "RGB/深度/Scan/点云可视化和元信息。",
        "fields": {
            "item": "camera_rgb | camera_depth | lidar_scan | lidar_points",
            "type": "rgb_image | depth_image | laser_scan | point_cloud",
            "topic": "ROS topic name",
            "frame_id": "message frame_id",
            "timestamp": "capture or receive time",
            "frequency_hz": "topic frequency, nullable",
            "latency_ms": "receive latency, nullable",
            "preview": "optional lightweight preview payload or URL",
        },
    },
    "tf_tree": {
        "purpose": "TF 树、连通性和 source/target 查询。",
        "fields": {
            "frames": "list[str]",
            "edges": "list[{parent, child, source, static?, rate_hz?, last_seen?}]",
            "probe": "runtime query status",
            "disconnected": "optional list[str]",
        },
    },
    "joint_state": {
        "purpose": "运动调试实时状态。",
        "fields": {
            "arm": "left | right",
            "joint_names": "list[str]",
            "positions": "list[float]",
            "endpoint_pose": "{frame, xyz, rpy or quaternion}",
            "limits": "limit status",
            "alarms": "controller alarms",
        },
    },
    "io_state": {
        "purpose": "DI/DO 实时电平、绑定对象和动作。",
        "fields": {
            "id": "logical channel id",
            "label": "human label",
            "channel": "physical channel number",
            "direction": "DI | DO",
            "level": "0 | 1 | unknown",
            "actions": "available actions",
            "updated_at": "last update time",
        },
    },
    "task_trace": {
        "purpose": "自然语言任务从 planning 到 execution 的链路日志。",
        "fields": {
            "instruction": "user instruction",
            "stages": "list[{stage, input, output, provider, status, message}]",
            "failure_category": "optional classified failure category",
        },
    },
}


ISSUE_CATEGORY_LABELS: dict[str, str] = {
    "perception": "感知异常",
    "tf": "TF / Frame 异常",
    "io": "I/O 异常",
    "motion": "运动异常",
    "safety": "安全异常",
    "skill": "Skill 异常",
    "interface": "接口异常",
    "system": "系统异常",
}


def protocol_payload() -> dict[str, Any]:
    return {
        "protocols": DEBUG_DATA_PROTOCOL,
        "categories": ISSUE_CATEGORY_LABELS,
        "version": "debug-protocol-v1",
    }


def classify_debug_issue(entry: dict[str, Any]) -> dict[str, str]:
    command = str(entry.get("command") or "")
    text = " ".join(
        str(entry.get(key) or "")
        for key in ("message", "stdout", "stderr", "latest_message", "latest_stderr")
    ).lower()
    category = "system"
    if "perception" in command or "camera" in text or "lidar" in text or "foundationpose" in text:
        category = "perception"
    elif "tf" in command or "frame" in text or "/tf" in text:
        category = "tf"
    elif "io" in command or "hardware" in command or "channel" in text or "do" in text:
        category = "io"
    elif "motion" in command or "jog" in command or "joint" in text or "controller" in text:
        category = "motion"
    elif "safety" in command or "allow-real" in text or "confirmed" in text:
        category = "safety"
    elif "skill" in command or "planning" in text or "grounding" in text or "runtime" in text:
        category = "skill"
    elif "interface" in command or "ros" in command or "topic" in text or "service" in text:
        category = "interface"
    return {"category": category, "label": ISSUE_CATEGORY_LABELS[category]}


def mock_replay_payloads() -> list[dict[str, Any]]:
    return [
        {
            "id": "perception_rgb_ok",
            "label": "RGB 图像正常",
            "command": "debug-perception-visual",
            "payload": {
                "visualization": {
                    "item": "camera_rgb",
                    "label": "深度相机 - RGB图像",
                    "type": "rgb_image",
                    "topic": "/camera/color/image_raw",
                    "frame_id": "camera_color_optical_frame",
                    "timestamp": "replay",
                    "frequency_hz": 30,
                    "latency_ms": 42,
                    "status": "ok",
                }
            },
        },
        {
            "id": "tf_missing_camera",
            "label": "相机 TF 断链",
            "command": "debug-perception-tf-tree",
            "payload": {
                "frames": ["openarm_body_link0", "camera_link", "laser_frame"],
                "edges": [{"parent": "openarm_body_link0", "child": "laser_frame", "source": "replay"}],
                "disconnected": ["camera_link"],
                "source": "replay",
            },
        },
        {
            "id": "io_duplicate_do",
            "label": "I/O 通道重复",
            "command": "debug-tool-io-monitor",
            "payload": {
                "io": [
                    {"id": "pump_1", "label": "泵 1", "channel": 2, "state": "DUPLICATE", "direction": "DO"},
                    {"id": "pump_2", "label": "泵 2", "channel": 2, "state": "DUPLICATE", "direction": "DO"},
                ],
                "duplicates": [2],
            },
        },
    ]
