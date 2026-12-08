from __future__ import annotations

from typing import Any


PERCEPTION_VISUAL_TYPES: dict[str, dict[str, str]] = {
    "camera_rgb": {
        "type": "rgb_image",
        "label": "RGB 图像",
        "diagnostic": "检查 RGB topic 是否有帧、frame_id 是否和相机 TF 一致。",
    },
    "camera_depth": {
        "type": "depth_image",
        "label": "深度图像",
        "diagnostic": "检查深度 topic 是否有帧、深度单位和 RGB 对齐关系。",
    },
    "lidar_scan": {
        "type": "laser_scan",
        "label": "Scan",
        "diagnostic": "检查 scan topic、角度范围、距离范围和 laser frame。",
    },
    "lidar_points": {
        "type": "point_cloud",
        "label": "点云",
        "diagnostic": "检查点云 topic、frame_id、点数和 TF 连通性。",
    },
}


def perception_visual_type(item_id: str) -> dict[str, str]:
    return PERCEPTION_VISUAL_TYPES[item_id]


def task_trace_stages(*, allow_real: bool) -> list[dict[str, Any]]:
    return [
        {
            "stage": "Planning",
            "status": "configured",
            "input": "自然语言任务指令",
            "output": "候选 skill 顺序、任务约束、用户确认需求",
            "provider": "planner",
            "message": "解析自然语言任务，生成候选 skill 顺序和约束。",
            "check": "查看任务是否被拆成合理 skill，是否需要用户确认。",
        },
        {
            "stage": "Grounding",
            "status": "configured",
            "input": "任务中的物体、位置、目标 role",
            "output": "场景实体、frame、候选 pose",
            "provider": "grounding",
            "message": "把任务中的物体、位置、工具映射到场景实体和 frame。",
            "check": "查看物体名、目标 role、TF/frame、感知结果是否一致。",
        },
        {
            "stage": "Runtime",
            "status": "configured",
            "input": "skill contract、grounding 结果、安全配置",
            "output": "可执行 action template、参数和 provider 选择",
            "provider": "runtime",
            "message": "装配 skill contract、参数、安全限制和 provider。",
            "check": "查看 skill 是否可用、依赖硬件是否存在、参数是否满足约束。",
        },
        {
            "stage": "Execution",
            "status": "configured" if allow_real else "ok",
            "input": "runtime 生成的 action 调用",
            "output": "执行状态、硬件反馈、失败原因",
            "provider": "execution",
            "message": "将 action template 交给执行层；当前不会绕过安全确认。",
            "check": "真机执行前确认预检、现场安全和 allow-real 状态。",
        },
    ]
