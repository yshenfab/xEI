from __future__ import annotations

from typing import Any

from open.types import SkillCall, SkillPlan, WorldObject


def render_skill_plan_preview(
    plan: SkillPlan,
    world: list[WorldObject],
    *,
    instruction: str = "",
    skill_preview_templates: dict[str, Any] | None = None,
) -> str:
    objects_by_name = {item.name: item for item in world}
    lines = ["我准备按以下步骤执行："]
    if not plan.calls:
        lines.append("1. 当前没有可执行步骤。")
    for index, call in enumerate(plan.calls, start=1):
        rendered = _render_call(
            call,
            objects_by_name,
            instruction,
            skill_preview_templates or {},
        )
        lines.append(f"{index}. {_with_arm_assignment(rendered, call)}")
    lines.append("")
    lines.append("请确认是否执行。")
    return "\n".join(lines)


def render_planning_issue(message: str, unmapped_requests: list[dict[str, Any]]) -> str:
    lines = [message]
    if unmapped_requests:
        lines.append("")
        lines.append("需要用户补充或修改的部分：")
    for index, item in enumerate(unmapped_requests, start=1):
        request = _string(item.get("request")) or "未覆盖请求"
        reason = _string(item.get("reason")) or "没有给出原因"
        capability = _string(item.get("required_capability"))
        lines.append(f"{index}. {request}")
        lines.append(f"   原因：{reason}")
        if capability:
            lines.append(f"   需要能力：{capability}")
    lines.append("")
    lines.append("请给出修改意见，或重新描述任务。")
    return "\n".join(lines)


def _render_call(
    call: SkillCall,
    objects_by_name: dict[str, WorldObject],
    instruction: str,
    skill_preview_templates: dict[str, Any],
) -> str:
    if call.user_text.strip():
        return call.user_text.strip()
    templated = _render_template_call(call, objects_by_name, instruction, skill_preview_templates)
    if templated:
        return templated
    target = _display_object(call.target, objects_by_name, instruction)
    args = call.args or {}
    if call.skill == "observe":
        if call.target:
            return f"用相机观察或确认{target}。"
        return "用相机观察或拍照记录当前场景。"
    if call.skill == "move_object":
        destination = _display_object(_object_arg(args, "destination"), objects_by_name, instruction)
        if destination:
            return f"将{target}移动到以{destination}为目标的位置。"
        return f"移动{target}。"
    if call.skill == "pick_up_object":
        return f"拿起并保持拿着{target}。"
    if call.skill == "place_held_object":
        held = _display_object(_object_arg(args, "held"), objects_by_name, instruction)
        if held and target:
            return f"将已拿着的{held}放到以{target}为目标的位置。"
        return f"放置已拿着的{held or '对象'}。"
    if call.skill == "transfer_liquid":
        destination = _display_object(_object_arg(args, "destination"), objects_by_name, instruction)
        text = f"将{target}中的液体转移到{destination}。" if destination else f"转移{target}中的液体。"
        method = _method_text(_string(args.get("transfer_method")))
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        details = [item for item in [method, f"停留{dwell}" if dwell else ""] if item]
        return _with_details(text, details)
    if call.skill == "twist_control":
        state = _state_text(_string(args.get("target_state")))
        angle = _number_text(args.get("angle_deg"), "度")
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        details = [item for item in [f"目标状态：{state}" if state else "", f"角度约{angle}" if angle else "", f"停留{dwell}" if dwell else ""] if item]
        return _with_details(f"旋转{target}。", details)
    if call.skill == "toggle_control":
        state = _state_text(_string(args.get("target_state")))
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        details = [item for item in [f"目标状态：{state}" if state else "", f"停留{dwell}" if dwell else ""] if item]
        return _with_details(f"拨动或切换{target}。", details)
    if call.skill == "slide_control":
        direction = _direction_text(_string(args.get("direction")))
        displacement = _number_text(args.get("displacement_m"), "米")
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        details = [item for item in [direction, f"位移：{displacement}" if displacement else "", f"停留{dwell}" if dwell else ""] if item]
        return _with_details(f"滑动{target}。", details)
    if call.skill == "push_pull_control":
        direction = _direction_text(_string(args.get("direction")))
        distance = _number_text(args.get("distance_m"), "米")
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        details = [item for item in [direction, f"距离：{distance}" if distance else "", f"停留{dwell}" if dwell else ""] if item]
        return _with_details(f"推拉{target}。", details)
    if call.skill == "insert_object":
        destination = _display_object(_object_arg(args, "destination"), objects_by_name, instruction)
        text = f"将{target}插入{destination}。" if destination else f"插入{target}。"
        depth = _number_text(args.get("insert_depth_m"), "米")
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        leave = args.get("leave")
        details = [item for item in [f"插入深度：{depth}" if depth else "", f"停留{dwell}" if dwell else "", "插入后保持留置" if leave is True else ""] if item]
        return _with_details(text, details)
    if call.skill == "press":
        depth = _number_text(args.get("press_depth_m"), "米")
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        details = [item for item in [f"按压深度：{depth}" if depth else "", f"停留{dwell}" if dwell else ""] if item]
        return _with_details(f"按压或触发{target}。", details)
    if call.skill == "swipe":
        dx = _number_text(args.get("dx_m"), "米")
        dy = _number_text(args.get("dy_m"), "米")
        dwell = _number_text(args.get("dwell_ms"), "毫秒")
        details = [item for item in [f"横向位移：{dx}" if dx else "", f"纵向位移：{dy}" if dy else "", f"停留{dwell}" if dwell else ""] if item]
        return _with_details(f"在{target}上滑动。", details)
    if call.skill == "axis_move_abs":
        position = _number_text(args.get("position_mm"), "毫米")
        return f"将直线滑轨移动到绝对位置{position}。" if position else "移动直线滑轨到指定绝对位置。"
    if call.skill == "axis_move_rel":
        delta = _number_text(args.get("delta_mm"), "毫米")
        return f"将直线滑轨相对移动{delta}。" if delta else "相对移动直线滑轨。"
    if call.skill == "axis_home":
        return "让直线滑轨回零。"
    if call.skill == "axis_stop":
        return "停止直线滑轨。"
    if call.skill == "base_move_relative":
        return "按给定相对位移移动移动底盘。"
    if call.skill == "base_stop":
        return "停止移动底盘。"
    if call.skill == "navigate_to":
        return f"让移动底盘导航到以{target}为目标的位置。"
    if call.skill == "stop_navigation":
        return "停止当前导航。"
    return _render_generic_call(call, objects_by_name, instruction)


def _render_template_call(
    call: SkillCall,
    objects_by_name: dict[str, WorldObject],
    instruction: str,
    skill_preview_templates: dict[str, Any],
) -> str:
    raw = skill_preview_templates.get(call.skill)
    if isinstance(raw, dict):
        template = _string(raw.get("zh"))
    else:
        template = _string(raw)
    if not template:
        return ""
    args = call.args or {}
    values: dict[str, str] = {
        "target": _display_object(call.target, objects_by_name, instruction),
        "target_or_scene": _display_object(call.target, objects_by_name, instruction) or "当前场景",
        "owner": call.owner,
        "skill": call.skill,
    }
    for key, value in args.items():
        if isinstance(value, str):
            values[key] = _display_object(value, objects_by_name, instruction) or value
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values[key] = str(int(value) if float(value).is_integer() else value)
        elif isinstance(value, bool):
            values[key] = "是" if value else "否"
        else:
            values[key] = str(value)
    values["placement_relation_text"] = _placement_relation_text(args, objects_by_name, instruction)
    try:
        return template.format(**_FormatDefaults(values))
    except (KeyError, ValueError):
        return ""


def _render_generic_call(call: SkillCall, objects_by_name: dict[str, WorldObject], instruction: str) -> str:
    target = _display_object(call.target, objects_by_name, instruction)
    arg_text = []
    for key, value in sorted((call.args or {}).items()):
        if isinstance(value, str):
            value_text = _display_object(value, objects_by_name, instruction) or value
        else:
            value_text = str(value)
        arg_text.append(f"{key}={value_text}")
    suffix = f"（参数：{'; '.join(arg_text)}）" if arg_text else ""
    return f"执行 {call.skill}，目标是{target or call.owner}{suffix}。"


def _display_object(name: str | None, objects_by_name: dict[str, WorldObject], instruction: str) -> str:
    if not name:
        return ""
    obj = objects_by_name.get(name)
    if obj is None:
        return name
    return name


def _object_arg(args: dict[str, Any], key: str) -> str | None:
    value = args.get(key)
    return value if isinstance(value, str) and value.strip() else None


def _placement_relation_text(args: dict[str, Any], objects_by_name: dict[str, WorldObject], instruction: str) -> str:
    relation = _string(args.get("placement_relation"))
    if not relation:
        return ""
    labels = {
        "near": "，靠近参照物",
        "left_of": "，放在左侧",
        "right_of": "，放在右侧",
        "in_front_of": "，放在前侧",
        "behind": "，放在后侧",
        "on_top": "，放在上方",
        "inside": "，放在内部",
        "drop_into": "，投放到内部",
        "insert_area": "，靠近插孔区域",
    }
    if relation == "between":
        secondary = _display_object(_object_arg(args, "secondary_reference"), objects_by_name, instruction)
        return f"，放在与{secondary}之间" if secondary else "，放在两个参照物之间"
    return labels.get(relation, "")


def _number_text(value: Any, unit: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    number = int(value) if float(value).is_integer() else value
    return f"{number}{unit}"


def _string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _with_details(text: str, details: list[str]) -> str:
    if not details:
        return text
    return f"{text}（{'; '.join(details)}）"


def _with_arm_assignment(text: str, call: SkillCall) -> str:
    if call.owner != "arm":
        return text
    label = {
        "left": "左臂",
        "right": "右臂",
        "both": "双臂同步",
    }.get(call.arm_side)
    return f"{text}（执行机械臂：{label}）" if label else text


def _method_text(value: str) -> str:
    return {
        "pour": "方法：倾倒",
        "dropwise": "方法：滴加",
        "pump": "方法：泵送",
        "valve": "方法：阀控",
    }.get(value, "")


def _state_text(value: str) -> str:
    return {
        "open": "打开",
        "closed": "关闭",
        "on": "开启",
        "off": "关闭",
        "locked": "锁定",
        "unlocked": "解锁",
    }.get(value, value)


def _direction_text(value: str) -> str:
    return {
        "left": "方向：向左",
        "right": "方向：向右",
        "forward": "方向：向前",
        "backward": "方向：向后",
        "up": "方向：向上",
        "down": "方向：向下",
        "push": "方向：推",
        "pull": "方向：拉",
    }.get(value, "")


class _FormatDefaults(dict):
    def __missing__(self, key):
        return ""
