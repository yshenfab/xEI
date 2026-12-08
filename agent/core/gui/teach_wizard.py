from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from open.config import (
    DEFAULT_USAGE_PROFILE,
    AgentConfig,
    load_config_file,
    profile_root,
)
from open.profile_checks import CombinedProfileReport
from open.teaching.paths import (
    default_teaching_mat_manifest,
    drag_teach_recorder_dir,
    openarm_ros2_src_dir,
    teaching_assets_dir,
)
from open.teaching.teach_csv_importer import (
    apply_teach_patch,
    dump_config,
    import_teach_csv,
)
from open.teaching.teach_pose_capture import (
    capture_foundationpose_object_pose,
    capture_mat_object_pose,
    identity_pose,
    load_json_file,
    load_pose,
    update_annotation_file,
)
from open.tools.validate_profiles import _build_report as build_profile_report


@dataclass(frozen=True)
class TeachFiles:
    object_name: str
    skill: str
    variant: str | None
    data_dir: Path
    teach_dir: Path
    csv: Path
    annotation: Path
    patch: Path
    image: Path
    camera_info: Path


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.func(args)
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "message": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"错误: {exc}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_result(result)
    return 0 if result.get("ok", False) else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robot-teach",
        description=(
            "拖拽示教：进入 TEACH 模式后，按 Skill phase 手动开始、录点和结束。"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup = subparsers.add_parser("setup", help="首次构建 OpenArm 拖拽示教 recorder。")
    setup.add_argument("--dry-run", action="store_true", help="只打印将执行的命令。")
    setup.add_argument("--install-vision", action="store_true", help="同时安装示教板识别所需 Python 依赖。")
    setup.add_argument("--json", action="store_true", help="输出 JSON。")
    setup.set_defaults(func=run_setup)

    pose_capture = subparsers.add_parser(
        "pose-capture",
        parents=[_teach_target_parser(), _pose_capture_parser()],
        help="一条命令完成拍照、识别示教板 pose、写入 annotation。",
    )
    pose_capture.set_defaults(func=run_pose_capture)

    pose = subparsers.add_parser("pose", parents=[_teach_target_parser(), _pose_parser()], help="从已有图片或 pose 记录物体示教位姿。")
    pose.set_defaults(func=run_pose)

    session = subparsers.add_parser(
        "session",
        help="按 Skill phase 开始示教、人工录点和结束示教。",
    )
    session_actions = session.add_subparsers(dest="session_action", required=True)
    session_start = session_actions.add_parser(
        "start",
        parents=[_teach_session_target_parser(), _session_start_parser()],
        help="开始当前 phase；首次调用会创建 Skill CSV 会话。",
    )
    session_start.set_defaults(func=run_session_command)
    for action, help_text in (
        ("record", "人工记录当前机械臂和夹爪 waypoint。"),
        ("finish", "结束当前 phase；最后一个 phase 会完成 Skill 示教。"),
        ("status", "显示当前 Skill 和 phase 示教状态。"),
        ("cancel", "取消未完成的整个 Skill 示教会话。"),
    ):
        command = session_actions.add_parser(action, help=help_text)
        _add_session_state_arguments(command)
        command.set_defaults(func=run_session_command)

    recorder = subparsers.add_parser("recorder", parents=[_recorder_control_parser()], help="远程控制正在运行的拖拽示教 recorder。")
    recorder.set_defaults(func=run_recorder_control)

    apply = subparsers.add_parser("apply", parents=[_teach_target_parser(), _apply_parser()], help="导入示教结果并校验。")
    apply.set_defaults(func=run_apply)

    paths = subparsers.add_parser("paths", parents=[_teach_target_parser()], help="显示某个 object + skill 的默认文件路径。")
    paths.set_defaults(func=run_paths)
    return parser


def _teach_target_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--object", required=True, help="usage_profile.yaml 中的物体名。")
    parser.add_argument("--skill", required=True, help="要示教的 skill 名。")
    parser.add_argument("--variant", help="同一 object + skill 的可选版本名，例如 side_grasp。")
    parser.add_argument("--data-dir", help="示教数据目录，默认 agent/assets/teaching/data。")
    parser.add_argument("--csv", help="拖拽示教 CSV 路径；默认 <data-dir>/<object>/<skill>/waypoints.csv。")
    parser.add_argument("--annotation", help="annotation 路径；默认 <data-dir>/<object>/<skill>/annotation.yaml。")
    parser.add_argument("--patch-output", help="patch 路径；默认 <data-dir>/<object>/<skill>/patch.yaml。")
    parser.add_argument("--json", action="store_true", help="输出 JSON。")
    return parser


def _teach_session_target_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--object", required=True, help="usage_profile.yaml 中的物体名。")
    parser.add_argument("--skill", required=True, help="要示教的 Skill 名。")
    parser.add_argument(
        "--variant",
        help="同一 object + skill 的示教版本；重新示教时必须使用新版本。",
    )
    parser.add_argument(
        "--data-dir",
        help="示教数据目录，默认 agent/assets/teaching/data。",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON。")
    return parser


def _pose_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source", choices=["mat", "foundationpose", "manual"], default="mat", help="物体 pose 来源。")
    parser.add_argument("--arm", default="right", help="默认机械臂。")
    parser.add_argument("--base-frame", default="openarm_body_link0", help="写入 object_pose_at_teach 的目标坐标系。")
    parser.add_argument("--reference-object", help="记录目标/参考物体 pose，而不是根物体 pose。")

    parser.add_argument("--image", help="示教板照片，--source mat 时必填。")
    parser.add_argument("--mat-manifest", default=str(default_teaching_mat_manifest()), help="示教板 manifest。")
    parser.add_argument("--camera-info", help="相机内参 JSON/YAML，--source mat 时必填。")
    parser.add_argument("--camera-pose", help="T_base_camera pose JSON/YAML 或 JSON 字符串。")
    parser.add_argument("--mat-object-pose", help="T_mat_object pose JSON/YAML 或 JSON 字符串。")
    parser.add_argument("--object-z", type=float, help="物体中心在示教板坐标系的 z；未传 --mat-object-pose 时使用。")

    parser.add_argument("--service-url", help="FoundationPose 服务地址。")
    parser.add_argument("--response-json", help="已保存的 FoundationPose 响应。")
    parser.add_argument("--target-query", action="append", help="FoundationPose target query，可重复。")
    parser.add_argument("--timeout-s", type=float, help="FoundationPose 请求超时。")
    parser.add_argument("--rgb-npy", help="FoundationPose RGB .npy。")
    parser.add_argument("--depth-npy", help="FoundationPose depth .npy。")
    parser.add_argument("--scene-id", help="FoundationPose scene id。")

    parser.add_argument("--object-pose", help="已经转换到 base frame 的物体 pose，--source manual 时必填。")
    parser.add_argument("--mobility", choices=["movable", "immovable"], default="immovable", help="manual pose 的物体移动性。")
    parser.add_argument(
        "--manual-pose-source",
        default="manual_fixed_pose",
        choices=["fiducial", "probe", "manual_fixed_pose", "teach_mat_apriltag", "foundationpose"],
        help="manual pose 的位姿来源标签。",
    )
    return parser


def _pose_capture_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--arm", default="right", help="默认机械臂。")
    parser.add_argument("--base-frame", default="openarm_body_link0", help="写入 object_pose_at_teach 的目标坐标系。")
    parser.add_argument("--reference-object", help="记录目标/参考物体 pose，而不是根物体 pose。")
    parser.add_argument("--image-topic", default="/camera/camera/color/image_raw", help="用于拍照的 ROS 图像话题。")
    parser.add_argument("--camera-info-topic", default="/camera/camera/color/camera_info", help="用于读取内参的 ROS camera_info 话题。")
    parser.add_argument("--capture-timeout-s", type=float, default=8.0, help="等待图像和 camera_info 的超时时间。")
    parser.add_argument("--image-output", help="拍照输出路径；默认 <data-dir>/<object>/<skill>/mat.png。")
    parser.add_argument("--camera-info", help="已有相机内参 JSON/YAML；不传则从 --camera-info-topic 读取。")
    parser.add_argument(
        "--camera-pose",
        help="显式 T_base_camera pose；默认要求 D435 外参已标定并从实时 TF 读取。",
    )
    parser.add_argument("--mat-manifest", default=str(default_teaching_mat_manifest()), help="示教板 manifest。")
    parser.add_argument("--mat-object-pose", help="T_mat_object pose JSON/YAML 或 JSON 字符串。")
    parser.add_argument("--object-z", type=float, help="物体中心在示教板坐标系的 z；未传 --mat-object-pose 时使用。")
    return parser


def _session_start_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--arm", required=True, choices=["left", "right"])
    parser.add_argument(
        "--service-prefix",
        default="/openarm_drag_teach",
        help="ROS 示教节点前缀。",
    )
    parser.add_argument(
        "--state-file",
        default=str(teaching_assets_dir() / "data" / ".active_session.json"),
        help="跨 CLI 命令保存当前 Skill/phase 状态的 JSON 文件。",
    )
    return parser


def _add_session_state_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--state-file",
        default=str(teaching_assets_dir() / "data" / ".active_session.json"),
        help="由 session start 创建的状态文件。",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON。")


def _recorder_control_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "action",
        choices=["record", "status", "quit"],
        help=(
            "record 录当前点，status 查看控制器和录点状态，quit 关闭 recorder。"
        ),
    )
    parser.add_argument("--service-prefix", default="/openarm_drag_teach", help="ROS service 前缀。")
    parser.add_argument(
        "--require-drag-mode",
        action="store_true",
        help="调用录点前确认整机处于拖动示教模式。",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON。")
    return parser


def _apply_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--profile", help="写回的 usage profile；默认 agent/open/profiles/usage_profile.yaml。")
    parser.add_argument("--patch-only", action="store_true", help="只生成 patch，不写回 usage profile。")
    parser.add_argument("--skip-validate", action="store_true", help="写回后不运行 profile 校验。")
    parser.add_argument("--format", choices=["yaml", "json"], default="yaml", help="输出格式。")
    return parser


def run_setup(args: argparse.Namespace) -> dict[str, Any]:
    recorder = shlex.quote(str(drag_teach_recorder_dir()))
    ros_sources = openarm_ros2_src_dir()
    commands = [
        "source /opt/ros/${ROS_DISTRO}/setup.bash",
        "colcon build --base-paths "
        f"{recorder} "
        f"{shlex.quote(str(ros_sources / 'openarm_can'))} "
        f"{shlex.quote(str(ros_sources / 'openarm_description'))} "
        f"{shlex.quote(str(ros_sources / 'openarm_bringup'))}",
    ]
    if args.install_vision:
        commands.append("python3 -m pip install opencv-contrib-python matplotlib numpy PyYAML")
    script = " && ".join(commands)
    if args.dry_run:
        return {"ok": True, "message": "setup dry-run", "command": script}
    subprocess.run(["bash", "-lc", script], check=True)
    return {"ok": True, "message": "拖拽示教 recorder 构建完成。"}


def run_paths(args: argparse.Namespace) -> dict[str, Any]:
    files = _teach_files(args)
    return {
        "ok": True,
        "message": "object + skill 示教文件路径",
        "object": files.object_name,
        "skill": files.skill,
        "variant": files.variant,
        "directory": str(files.teach_dir),
        "image": str(files.image),
        "camera_info": str(files.camera_info),
        "csv": str(files.csv),
        "annotation": str(files.annotation),
        "patch": str(files.patch),
    }


def run_recorder_control(args: argparse.Namespace) -> dict[str, Any]:
    if args.require_drag_mode and args.action == "record":
        _require_managed_teach_mode()
    service_by_action = {
        "record": "record",
        "status": "status",
        "quit": "quit",
    }
    service_name = service_by_action[args.action]
    ok = _call_service(
        args.service_prefix,
        service_name,
        check_success=True,
        echo=not getattr(args, "json", False),
    )
    service = f"{args.service_prefix.rstrip('/')}/{service_name}"
    return {
        "ok": ok,
        "message": f"{service} 已调用。" if ok else f"{service} 返回失败；请查看 recorder 窗口或 ROS service 输出。",
        "action": args.action,
        "service": service,
    }


def run_session_command(args: argparse.Namespace) -> dict[str, Any]:
    """Run one persistent phase-session command from the real CLI."""

    from core.gui.teach_session import TeachSessionManager

    manager = TeachSessionManager(state_path=Path(args.state_file))
    action = str(args.session_action)
    if action == "start":
        payload = manager.start(
            {
                "object": args.object,
                "skill": args.skill,
                "variant": args.variant,
                "data_dir": args.data_dir,
                "arm": args.arm,
                "service_prefix": args.service_prefix,
            }
        )
    elif action == "record":
        payload = manager.record()
    elif action == "finish":
        payload = manager.finish()
    elif action == "status":
        payload = manager.status()
    elif action == "cancel":
        payload = manager.finish_active() or manager.status()
    else:  # pragma: no cover - argparse enforces the choices.
        raise ValueError(f"不支持的 session 动作: {action}")
    return dict(payload, command=f"session {action}")


def run_pose_capture(args: argparse.Namespace) -> dict[str, Any]:
    files = _teach_files(args)
    image_path = _resolve_task_path(args.image_output, files.image)
    camera_info_path = _resolve_task_path(args.camera_info, files.camera_info) if args.camera_info else files.camera_info
    image_path.parent.mkdir(parents=True, exist_ok=True)
    camera_info_path.parent.mkdir(parents=True, exist_ok=True)

    _capture_ros_image(args.image_topic, image_path, timeout_s=args.capture_timeout_s)
    if not args.camera_info:
        _capture_ros_camera_info(args.camera_info_topic, camera_info_path, timeout_s=args.capture_timeout_s)

    camera_pose = _camera_pose_for_capture(args, camera_info_path)

    object_pose = capture_mat_object_pose(
        image_path=image_path,
        manifest_path=Path(args.mat_manifest).expanduser(),
        camera_info_path=camera_info_path,
        camera_pose=camera_pose,
        mat_object_pose=(
            load_pose(args.mat_object_pose, context="mat_object_pose")
            if args.mat_object_pose
            else _mat_object_pose_from_z(args.object_z)
        ),
        base_frame=args.base_frame,
    )
    annotation = update_annotation_file(
        path=files.annotation,
        object_name=args.object,
        object_mobility="movable",
        object_pose_source="teach_mat_apriltag",
        object_pose_at_teach=object_pose,
        source_csv=str(files.csv),
        skill=args.skill,
        arm=args.arm,
        reference_object=args.reference_object,
    )
    return {
        "ok": True,
        "message": "已拍照并写入物体 pose。",
        "object": files.object_name,
        "skill": files.skill,
        "variant": files.variant,
        "image": str(image_path),
        "camera_info": str(camera_info_path),
        "annotation": str(files.annotation),
        "csv": str(files.csv),
        "object_pose_at_teach": object_pose,
        "waypoint_count": len(annotation.get("waypoints") or []),
    }


def run_pose(args: argparse.Namespace) -> dict[str, Any]:
    files = _teach_files(args)
    if args.source == "mat":
        object_pose = _capture_mat_pose(args)
        mobility = "movable"
        pose_source = "teach_mat_apriltag"
    elif args.source == "foundationpose":
        object_pose = _capture_foundationpose_pose(args)
        mobility = "immovable"
        pose_source = "foundationpose"
    else:
        if not args.object_pose:
            raise ValueError("--source manual requires --object-pose")
        object_pose = load_pose(args.object_pose, context="object_pose")
        object_pose["frame_id"] = args.base_frame
        mobility = args.mobility
        pose_source = args.manual_pose_source

    annotation = update_annotation_file(
        path=files.annotation,
        object_name=args.object,
        object_mobility=mobility,
        object_pose_source=pose_source,
        object_pose_at_teach=object_pose,
        source_csv=str(files.csv),
        skill=args.skill,
        arm=args.arm,
        reference_object=args.reference_object,
    )
    return {
        "ok": True,
        "message": "物体 pose 已写入 annotation。",
        "object": files.object_name,
        "skill": files.skill,
        "variant": files.variant,
        "annotation": str(files.annotation),
        "csv": str(files.csv),
        "object_pose_at_teach": object_pose,
        "waypoint_count": len(annotation.get("waypoints") or []),
    }


def run_apply(args: argparse.Namespace) -> dict[str, Any]:
    files = _teach_files(args)
    import_result = import_teach_csv(files.csv, files.annotation)
    files.patch.parent.mkdir(parents=True, exist_ok=True)
    files.patch.write_text(dump_config(import_result.patch, fmt=args.format), encoding="utf-8")
    if args.patch_only:
        return {
            "ok": True,
            "message": "patch 已生成，未写回 usage profile。",
            "patch": str(files.patch),
            "offsets": import_result.offsets,
        }

    profile_path = Path(args.profile).expanduser() if args.profile else _default_usage_profile()
    updated_profile = apply_teach_patch(load_config_file(profile_path), import_result.patch)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(dump_config(updated_profile, fmt=args.format), encoding="utf-8")

    validation: dict[str, Any] | None = None
    ok = True
    if not args.skip_validate:
        report = _validate_profile(profile_path)
        validation = report.to_dict()
        ok = report.ok
    return {
        "ok": ok,
        "message": "示教结果已写回 usage profile。" if ok else "示教结果已写回，但 profile 校验未通过。",
        "profile": str(profile_path),
        "patch": str(files.patch),
        "offsets": import_result.offsets,
        "validation": validation,
    }


def _capture_mat_pose(args: argparse.Namespace) -> dict[str, Any]:
    missing = [
        name
        for name, value in {
            "--image": args.image,
            "--camera-info": args.camera_info,
            "--camera-pose": args.camera_pose,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError("--source mat requires " + ", ".join(missing))
    mat_object_pose = (
        load_pose(args.mat_object_pose, context="mat_object_pose")
        if args.mat_object_pose
        else _mat_object_pose_from_z(args.object_z)
    )
    return capture_mat_object_pose(
        image_path=Path(args.image).expanduser(),
        manifest_path=Path(args.mat_manifest).expanduser(),
        camera_info_path=Path(args.camera_info).expanduser(),
        camera_pose=load_pose(args.camera_pose, context="camera_pose"),
        mat_object_pose=mat_object_pose,
        base_frame=args.base_frame,
    )


def _capture_foundationpose_pose(args: argparse.Namespace) -> dict[str, Any]:
    config = AgentConfig.from_env(dry_run=True).foundationpose.get("foundationpose", {})
    service_config = config.get("service", {}) if isinstance(config, dict) else {}
    service_url = args.service_url or service_config.get("base_url")
    timeout_s = args.timeout_s or float(service_config.get("timeout_s", 3.0))
    response = load_json_file(Path(args.response_json).expanduser()) if args.response_json else None
    return capture_foundationpose_object_pose(
        object_name=args.reference_object or args.object,
        response=response,
        service_url=service_url,
        target_queries=args.target_query,
        output_frame=args.base_frame,
        timeout_s=timeout_s,
        rgb_path=Path(args.rgb_npy).expanduser() if args.rgb_npy else None,
        depth_path=Path(args.depth_npy).expanduser() if args.depth_npy else None,
        camera_info_path=Path(args.camera_info).expanduser() if args.camera_info else None,
        scene_id=args.scene_id,
        camera_pose=load_pose(args.camera_pose, context="camera_pose") if args.camera_pose else None,
    )


def _mat_object_pose_from_z(z: float | None) -> dict[str, float]:
    pose = identity_pose()
    if z is not None:
        pose["z"] = float(z)
    return pose


def _require_managed_teach_mode() -> dict[str, Any]:
    from core.system_manager import request_manager

    status = request_manager("status", timeout_s=5.0)
    if status.get("ok") is not True:
        raise RuntimeError(str(status.get("message") or "无法读取整机状态。"))
    if status.get("mode") != "teach" or status.get("teach_ready") is not True:
        raise RuntimeError(
            "整机尚未进入可用的示教模式；请先在 GUI 中确认现场安全并进入示教。"
        )
    return status


def _configure_existing_recorder_output(
    service_prefix: str,
    csv_path: Path,
    arm: str,
) -> None:
    normalized_arm = str(arm).strip()
    if normalized_arm not in {"left", "right"}:
        raise ValueError("示教机械臂必须是 left 或 right。")
    node_name = service_prefix.rstrip("/") or "/openarm_drag_teach"
    if not node_name.startswith("/"):
        node_name = "/" + node_name
    parameters = [
        ("recording_active", "false"),
        ("recording_phase", json.dumps("")),
        ("output_file_policy", json.dumps("resume")),
        ("output_file", json.dumps(str(csv_path))),
        ("recording_arm", json.dumps(normalized_arm)),
    ]
    for name, value in parameters:
        _set_ros_parameter(node_name, name, value)


def _set_existing_recorder_phase(
    service_prefix: str,
    phase: str | None,
    *,
    active: bool,
) -> None:
    node_name = service_prefix.rstrip("/") or "/openarm_drag_teach"
    if not node_name.startswith("/"):
        node_name = "/" + node_name
    normalized = str(phase or "").strip()
    if active:
        if not normalized:
            raise ValueError("开始示教前必须指定 phase。")
        parameters = [
            ("recording_phase", json.dumps(normalized)),
            ("recording_active", "true"),
        ]
    else:
        parameters = [
            ("recording_active", "false"),
            ("recording_phase", json.dumps("")),
        ]
    for name, value in parameters:
        _set_ros_parameter(node_name, name, value)


def _set_ros_parameter(node_name: str, name: str, value: str) -> None:
    completed = subprocess.run(
        ["ros2", "param", "set", node_name, name, value],
        check=False,
        capture_output=True,
        text=True,
        timeout=8.0,
    )
    output = ((completed.stdout or "") + (completed.stderr or "")).strip()
    if completed.returncode != 0 or "successful" not in output.lower():
        raise RuntimeError(
            "无法配置现有示教控制器；"
            f"请检查节点 {node_name} 和动态参数 {name}。"
            + (f"\n{output}" if output else "")
        )


def _camera_pose_for_capture(args: argparse.Namespace, camera_info_path: Path) -> dict[str, Any]:
    if args.camera_pose:
        return load_pose(args.camera_pose, context="camera_pose")
    config = AgentConfig.from_env(dry_run=True)
    calibration = config.calibration if isinstance(config.calibration, dict) else {}
    metadata = calibration.get("metadata", {}) if isinstance(calibration.get("metadata"), dict) else {}
    mount = next(
        (
            item
            for item in calibration.get("static_transforms", [])
            if isinstance(item, dict) and item.get("name") == "d435_mount"
        ),
        None,
    )
    values = list(mount.get("xyz", [])) + list(mount.get("rpy", [])) if isinstance(mount, dict) else []
    calibrated = bool(
        metadata.get("calibrated_at")
        and len(values) == 6
        and any(abs(float(value)) > 1e-9 for value in values)
    )
    if not calibrated:
        raise RuntimeError(
            "D435 到机器人基座的外参尚未标定；禁止使用示例相机位姿生成示教数据。"
        )
    camera_info = load_config_file(camera_info_path)
    camera_frame = str(camera_info.get("frame_id") or config.ros2_config.get("frames", {}).get("camera_frame") or "camera_color_optical_frame")
    return _lookup_ros_transform(args.base_frame, camera_frame, timeout_s=args.capture_timeout_s)


def _lookup_ros_transform(parent_frame: str, child_frame: str, *, timeout_s: float) -> dict[str, Any]:
    import rclpy
    import tf2_ros
    from rclpy.time import Time

    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init(args=None)
    node = rclpy.create_node("robot_teach_camera_tf_lookup")
    buffer = tf2_ros.Buffer()
    _listener = tf2_ros.TransformListener(buffer, node)
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                transform = buffer.lookup_transform(parent_frame, child_frame, Time())
            except Exception:
                continue
            translation = transform.transform.translation
            rotation = transform.transform.rotation
            pose = {
                "x": float(translation.x),
                "y": float(translation.y),
                "z": float(translation.z),
                "qx": float(rotation.x),
                "qy": float(rotation.y),
                "qz": float(rotation.z),
                "qw": float(rotation.w),
            }
            from open.teaching.pose_transform import normalize_pose

            return normalize_pose(pose, context=f"TF {parent_frame}->{child_frame}")
        raise RuntimeError(
            f"未找到已标定相机 TF：{parent_frame} -> {child_frame}；请检查 D435 安装外参发布。"
        )
    finally:
        node.destroy_node()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()


def _call_service(service_prefix: str, name: str, *, check_success: bool, echo: bool = True) -> bool:
    service = f"{service_prefix.rstrip('/')}/{name}"
    output_file = _recorder_output_file(service_prefix) if name == "record" else None
    before = _file_signature(output_file) if output_file is not None else None
    try:
        result = subprocess.run(
            ["ros2", "service", "call", service, "std_srvs/srv/Trigger", "{}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=8.0 if name == "record" else 15.0,
        )
    except subprocess.TimeoutExpired:
        # Some Humble/Fast DDS combinations occasionally lose a delayed
        # Trigger response even though the recorder has already fsync'd the
        # waypoint.  The CSV is the source of truth, so verify it instead of
        # leaving the GUI button hung indefinitely or asking the operator to
        if output_file is not None and _wait_for_file_change(output_file, before, timeout_s=3.0):
            if echo:
                print(f"{service} 响应超时，但已核验 CSV 写入成功：{output_file}")
            return True
        if check_success:
            return False
        raise RuntimeError(f"ROS service call timed out: {service}")
    output = (result.stdout or "") + (result.stderr or "")
    if echo and output.strip():
        print(output.strip())
    if output_file is not None and _file_signature(output_file) != before:
        return True
    if result.returncode != 0:
        if check_success:
            return False
        raise RuntimeError(f"ROS service call failed: {service}")
    if not check_success:
        return True
    return _service_response_success(output)


def _service_response_success(output: str) -> bool:
    normalized = output.replace(" ", "").lower()
    return "success=true" in normalized or "success:true" in normalized


def _recorder_output_file(service_prefix: str) -> Path | None:
    node = service_prefix.rstrip("/") or "/openarm_drag_teach"
    try:
        result = subprocess.run(
            ["ros2", "param", "get", node, "output_file"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    line = next(
        (item for item in result.stdout.splitlines() if "value is:" in item.lower()),
        "",
    )
    raw_path = line.split(":", 1)[1].strip() if ":" in line else ""
    return Path(raw_path).expanduser().resolve() if raw_path else None


def _file_signature(path: Path | None) -> tuple[int, int] | None:
    if path is None or not path.exists():
        return None
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _wait_for_file_change(
    path: Path,
    previous: tuple[int, int] | None,
    *,
    timeout_s: float,
) -> bool:
    deadline = time.monotonic() + max(0.0, timeout_s)
    while time.monotonic() <= deadline:
        current = _file_signature(path)
        if current is not None and current != previous:
            return True
        time.sleep(0.05)
    return False


def _recorded_csv_indices(csv_path: Path) -> set[int]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        indices = set()
        for row in rows:
            raw_index = str(row.get("index", "")).strip()
            if not raw_index:
                continue
            try:
                indices.add(int(raw_index))
            except ValueError:
                continue
        return indices


def _capture_ros_image(topic: str, output_path: Path, *, timeout_s: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    cmd = [
        "ros2",
        "run",
        "image_view",
        "image_saver",
        "--ros-args",
        "-r",
        f"image:={topic}",
        "-p",
        f"filename_format:={output_path}",
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if output_path.exists() and output_path.stat().st_size > 0:
                return
            if process.poll() is not None:
                break
            time.sleep(0.1)
        output = process.stdout.read() if process.stdout else ""
        raise RuntimeError(
            f"未能从 {topic} 保存图像到 {output_path}；请检查相机 topic 和 image_view/image_saver。"
            + (f"\n{output.strip()}" if output.strip() else "")
        )
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()


def _capture_ros_camera_info(topic: str, output_path: Path, *, timeout_s: float) -> None:
    result = subprocess.run(
        ["ros2", "topic", "echo", "--once", topic],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"未能从 {topic} 读取 camera_info；请检查相机 topic。"
            + (f"\n{result.stderr.strip()}" if result.stderr.strip() else "")
        )
    camera_info = _camera_info_from_ros_echo(result.stdout)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(camera_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _camera_info_from_ros_echo(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("读取 ROS camera_info 需要 PyYAML") from exc
    documents = [item for item in yaml.safe_load_all(text) if item is not None]
    data = documents[0] if documents else None
    if not isinstance(data, dict):
        raise ValueError("camera_info topic did not return a YAML object")
    matrix = data.get("k") or data.get("K")
    if not isinstance(matrix, list) or len(matrix) < 6:
        raise ValueError("camera_info message missing calibration matrix K")
    header = data.get("header") if isinstance(data.get("header"), dict) else {}
    return {
        "frame_id": str(header.get("frame_id") or data.get("frame_id") or "camera_color_optical_frame"),
        "width": int(data.get("width") or 0),
        "height": int(data.get("height") or 0),
        "fx": float(matrix[0]),
        "fy": float(matrix[4]),
        "cx": float(matrix[2]),
        "cy": float(matrix[5]),
        "depth_scale": 0.001,
        "distortion": list(data.get("d") or data.get("D") or []),
    }


def _resolve_record_phases(args: argparse.Namespace, annotation_path: Path) -> list[dict[str, Any]]:
    if args.phase:
        return [_parse_phase_spec(item) for item in args.phase]
    annotation = load_config_file(annotation_path)
    skill = str(annotation.get("skill") or "").strip()
    if not skill:
        raise ValueError("annotation has no skill; run robot-teach pose-capture first or pass --phase")
    phases = _default_phases_for_skill(skill)
    if not phases:
        raise ValueError(
            f"skill {skill!r} has no teaching.default_phases in development_profile.yaml; "
            "add them under skill_action_bindings or pass --phase explicitly"
        )
    return phases


def _default_phases_for_skill(skill: str) -> list[dict[str, Any]]:
    config = AgentConfig.from_env(dry_run=True)
    return _phases_from_binding(config.skill_action_bindings.get(skill))


def _phases_from_binding(binding: Any) -> list[dict[str, Any]]:
    if not isinstance(binding, dict):
        return []
    teaching = binding.get("teaching")
    if not isinstance(teaching, dict):
        return []
    raw_phases = teaching.get("default_phases")
    if not isinstance(raw_phases, list):
        return []
    phases = []
    for raw in raw_phases:
        if isinstance(raw, str):
            phases.append(_parse_phase_spec(raw))
        elif isinstance(raw, dict) and raw.get("phase") is not None:
            phase = {"phase": str(raw["phase"])}
            if raw.get("reference_object"):
                phase["reference_object"] = str(raw["reference_object"])
            phases.append(phase)
    return phases


def _load_and_validate_record_annotation(args: argparse.Namespace, files: TeachFiles) -> dict[str, Any]:
    annotation = load_config_file(files.annotation)
    if not isinstance(annotation, dict) or not annotation:
        raise ValueError(
            f"annotation 不存在或为空: {files.annotation}；请先运行 robot-teach pose-capture。"
        )
    if annotation.get("object") != args.object:
        raise ValueError(
            f"annotation.object 是 {annotation.get('object')!r}，和当前 --object {args.object!r} 不一致。"
        )
    if annotation.get("skill") != args.skill:
        raise ValueError(
            f"annotation.skill 是 {annotation.get('skill')!r}，和当前 --skill {args.skill!r} 不一致。"
        )
    if not isinstance(annotation.get("object_pose_at_teach"), dict):
        raise ValueError("annotation 缺少 object_pose_at_teach；请先运行 robot-teach pose-capture。")
    return annotation


def _parse_phase_spec(value: str) -> dict[str, Any]:
    phase, marker, reference = value.partition("@")
    phase = phase.strip()
    if not phase:
        raise ValueError("--phase cannot be empty")
    item: dict[str, Any] = {"phase": phase}
    if marker:
        reference = reference.strip()
        if not reference:
            raise ValueError("--phase reference object cannot be empty")
        item["reference_object"] = reference
    return item


def _write_waypoints(
    annotation_path: Path,
    *,
    waypoints: list[dict[str, Any]],
    arm: str | None,
) -> list[dict[str, Any]]:
    annotation = load_config_file(annotation_path)
    if not isinstance(annotation, dict) or not annotation:
        raise ValueError(f"annotation is missing or empty: {annotation_path}")
    if arm:
        annotation["arm"] = arm
    annotation["waypoints"] = waypoints
    annotation_path.write_text(dump_config(annotation, fmt="yaml"), encoding="utf-8")
    return waypoints


def _verify_recorded_csv_rows(csv_path: Path, waypoints: list[dict[str, Any]]) -> None:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise RuntimeError(f"未生成拖拽示教 CSV: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    recorded_indices = {int(row.get("index", "-1")) for row in rows if str(row.get("index", "")).strip()}
    expected_indices = {int(waypoint["index"]) for waypoint in waypoints}
    missing = sorted(expected_indices - recorded_indices)
    if missing:
        raise RuntimeError(f"CSV 缺少 waypoint index: {missing}；请重新运行 record。")


def _teach_files(args: argparse.Namespace) -> TeachFiles:
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else teaching_assets_dir() / "data"
    data_dir = data_dir.resolve()
    object_name = _safe_path_segment(args.object, "--object")
    skill = _safe_path_segment(args.skill, "--skill")
    variant = _safe_path_segment(args.variant, "--variant") if getattr(args, "variant", None) else None
    teach_dir = data_dir / object_name / skill
    if variant:
        teach_dir = teach_dir / variant
    csv_path = _resolve_task_path(args.csv, teach_dir / "waypoints.csv")
    annotation_path = _resolve_task_path(args.annotation, teach_dir / "annotation.yaml")
    patch_path = _resolve_task_path(args.patch_output, teach_dir / "patch.yaml")
    image_path = _resolve_task_path(getattr(args, "image_output", None), teach_dir / "mat.png")
    camera_info_path = _resolve_task_path(None, teach_dir / "camera_info.json")
    return TeachFiles(
        object_name=object_name,
        skill=skill,
        variant=variant,
        data_dir=data_dir,
        teach_dir=teach_dir.resolve(),
        csv=csv_path,
        annotation=annotation_path,
        patch=patch_path,
        image=image_path,
        camera_info=camera_info_path,
    )


def _safe_path_segment(value: str, option_name: str) -> str:
    segment = str(value).strip()
    if not segment:
        raise ValueError(f"{option_name} cannot be empty")
    if "/" in segment or "\\" in segment:
        raise ValueError(f"{option_name} must be a simple name, not a path")
    return segment


def _resolve_task_path(raw_path: str | None, default: Path) -> Path:
    path = Path(raw_path).expanduser() if raw_path else default
    return path.resolve()


def _default_usage_profile() -> Path:
    agent_root = Path(__file__).resolve().parents[2]
    return profile_root(agent_root) / DEFAULT_USAGE_PROFILE


def _validate_profile(profile_path: Path) -> CombinedProfileReport:
    with _temporary_env({"ROBOT_AGENT_USAGE_PROFILE": str(profile_path)}):
        return build_profile_report(AgentConfig.from_env(dry_run=True), "open")


@contextmanager
def _temporary_env(values: dict[str, str]) -> Iterator[None]:
    original = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _print_result(result: dict[str, Any]) -> None:
    print(f"ok: {result.get('ok', False)}")
    print(f"message: {result.get('message', '')}")
    for key in ["annotation", "csv", "patch", "profile", "service"]:
        if result.get(key):
            print(f"{key}: {result[key]}")
    if "waypoints" in result:
        print("waypoints:")
        for waypoint in result["waypoints"]:
            line = f"  {waypoint['index']}: {waypoint['phase']}"
            if waypoint.get("reference_object"):
                line += f" @ {waypoint['reference_object']}"
            print(line)
    validation = result.get("validation")
    if isinstance(validation, dict):
        print(f"validation_ok: {validation.get('ok', False)}")


if __name__ == "__main__":
    raise SystemExit(main())
