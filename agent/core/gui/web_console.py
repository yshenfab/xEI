from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import socketserver
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

from core.agent import RobotAgent
from core.gui.web_console_assets import APP_CSS, APP_JS, INDEX_HTML
from core.gui.web_console_config import DEFAULT_PORT, CommandSpec, ConsoleConfig
from core.gui.web_console_debug import PERCEPTION_VISUAL_TYPES, perception_visual_type, task_trace_stages
from core.gui.web_console_protocol import classify_debug_issue, protocol_payload
from core.gui.web_console_session import list_sessions, replay_item, replay_items, start_session, write_session_snapshot
from open.config import AgentConfig, load_config_file, normalize_development_profile

HARDWARE_EXTENSION_ITEMS: dict[str, dict[str, Any]] = {
    "ros2": {
        "label": "机器人连接",
        "path": ("open", "profiles", "ros2_config.yaml"),
        "purpose": "topic、frame、MoveIt group、RGB-D、滑轨、底盘和 Nav2 配置。",
    },
    "io": {
        "label": "硬件 IO",
        "path": ("open", "profiles", "hardware_io.yaml"),
        "purpose": "泵、阀等外部数字 IO 配置；电机夹爪由机械臂控制集合管理。",
    },
    "safety": {
        "label": "安全限幅",
        "path": ("open", "profiles", "safety_limits.yaml"),
        "purpose": "workspace、相对运动、插入、按压和倾倒等安全边界。",
    },
    "calibration": {
        "label": "标定配置",
        "path": ("open", "profiles", "calibration_profile.yaml"),
        "purpose": "静态 TF、相机、桌面高度、workspace、滑轨和 scene origin。",
    },
    "foundationpose": {
        "label": "感知模块",
        "path": ("open", "profiles", "foundationpose.yaml"),
        "purpose": "FoundationPose 服务开关、endpoint、模型路径和输出 frame。",
    },
    "logging": {
        "label": "数据记录",
        "path": ("open", "profiles", "data_logging.yaml"),
        "purpose": "episode 数据记录开关、目录和 RGB-D 引用保存策略。",
    },
    "capability": {
        "label": "外部能力",
        "path": ("open", "profiles", "development_profile.yaml"),
        "purpose": "external_capabilities、skill bank、action bindings 和开发开关。",
    },
    "executor": {
        "label": "执行器适配",
        "path": ("open", "examples", "custom_arm_executor", "custom_arm_executor.py"),
        "protocol": ("open", "interfaces", "executor_protocol.py"),
        "purpose": "非 OpenArm 机器人接入已有 MotionGoal action 时实现 executor adapter。",
    },
    "provider": {
        "label": "外设适配",
        "path": ("open", "examples", "external_scale_provider", "external_scale_provider.py"),
        "protocol": ("open", "interfaces", "provider_protocol.py"),
        "purpose": "天平、读数仪、扫码器等外部设备或服务接入 provider。",
    },
    "perception": {
        "label": "感知适配",
        "path": ("open", "examples", "static_perception_provider", "static_perception_provider.py"),
        "protocol": ("open", "interfaces", "perception_provider_protocol.py"),
        "purpose": "自定义感知结果接入 perception provider。",
    },
}

HARDWARE_TYPE_FILES: dict[str, list[str]] = {
    "arm": ["ros2_config.yaml", "safety_limits.yaml", "calibration_profile.yaml"],
    "gripper": ["ros2_config.yaml", "safety_limits.yaml", "calibration_profile.yaml"],
    "io_device": ["hardware_io.yaml", "development_profile.yaml"],
    "camera": ["ros2_config.yaml", "calibration_profile.yaml", "foundationpose.yaml"],
    "linear_slide": ["ros2_config.yaml", "safety_limits.yaml", "calibration_profile.yaml"],
    "mobile_base": ["ros2_config.yaml", "safety_limits.yaml", "calibration_profile.yaml"],
    "navigation": ["ros2_config.yaml", "calibration_profile.yaml"],
    "external_device": ["development_profile.yaml"],
    "perception": ["development_profile.yaml", "foundationpose.yaml"],
}

HARDWARE_INTEGRATION_DETAILS: dict[str, dict[str, Any]] = {
    "ros": {
        "label": "现有 ROS 接口",
        "files": ["ros2_config.yaml"],
        "notes": ["填写 topic、service 或 action 名称。"],
    },
    "digital_io": {
        "label": "数字 IO",
        "files": ["hardware_io.yaml"],
        "notes": ["填写 channel 和开关值。"],
    },
    "executor": {
        "label": "Executor 适配",
        "files": ["development_profile.yaml"],
        "example": "agent/open/examples/custom_arm_executor/custom_arm_executor.py",
        "protocol": "agent/open/interfaces/executor_protocol.py",
        "notes": ["适合非 OpenArm 机器人接入已有 MotionGoal action。"],
    },
    "provider": {
        "label": "Provider 适配",
        "files": ["development_profile.yaml"],
        "example": "agent/open/examples/external_scale_provider/external_scale_provider.py",
        "protocol": "agent/open/interfaces/provider_protocol.py",
        "notes": ["适合天平、读数仪、扫码器等外部设备或服务。"],
    },
    "perception_provider": {
        "label": "Perception Provider",
        "files": ["development_profile.yaml"],
        "example": "agent/open/examples/static_perception_provider/static_perception_provider.py",
        "protocol": "agent/open/interfaces/perception_provider_protocol.py",
        "notes": ["适合自定义感知结果接入 world state。"],
    },
    "calibration_only": {
        "label": "仅配置标定",
        "files": ["calibration_profile.yaml", "safety_limits.yaml"],
        "notes": ["适合固定安装位置、workspace 或安全范围变化。"],
    },
}


class RobotThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = str(self.server_address[0])
        self.server_port = int(self.server_address[1])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Robot Agent web console.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host. Use 0.0.0.0 for LAN access.")
    parser.add_argument("--port", type=int, help="HTTP port. Defaults to 8765, or 8766 with --mock.")
    parser.add_argument("--data-root", help="Workspace for uploads and generated web-console data.")
    parser.add_argument("--token", default=os.environ.get("ROBOT_CONSOLE_TOKEN"), help="Optional token required for API calls.")
    parser.add_argument("--allow-real", action="store_true", help="Allow the GUI to submit robot-agent --real tasks.")
    parser.add_argument("--max-upload-mb", type=int, default=2048, help="Maximum single uploaded file size.")
    parser.add_argument("--mock", action="store_true", help="Serve the GUI with virtual API responses for local UI editing.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    port = int(args.port if args.port is not None else (8766 if args.mock else DEFAULT_PORT))
    config = ConsoleConfig(
        repo_root=repo_root,
        agent_root=repo_root / "agent",
        data_root=Path(args.data_root).expanduser().resolve()
        if args.data_root
        else (repo_root / "outputs" / "web_console").resolve(),
        host=args.host,
        port=port,
        token=args.token.strip() if args.token else None,
        allow_real=bool(args.allow_real),
        max_upload_bytes=max(1, int(args.max_upload_mb)) * 1024 * 1024,
        mock=bool(args.mock),
    )
    config.data_root.mkdir(parents=True, exist_ok=True)

    server = RobotThreadingHTTPServer(
        (config.host, config.port),
        _handler_factory(config),
    )
    url_host = "127.0.0.1" if config.host in {"0.0.0.0", "::"} else config.host
    label = "JLI Eureka D1 mock preview" if config.mock else "JLI Eureka D1"
    print(f"{label}: http://{url_host}:{config.port}")
    if config.mock:
        print("mock mode is enabled; API calls return virtual responses and do not control the robot.")
    if not config.token:
        print("warning: API token is disabled; use this only on a trusted local network.")
    if not config.allow_real:
        print("real robot execution is disabled; restart with --allow-real to expose --real.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nJLI Eureka D1 stopped.")
    finally:
        server.server_close()
    return 0


def _handler_factory(config: ConsoleConfig):
    class RobotConsoleHandler(BaseHTTPRequestHandler):
        server_version = "RobotWebConsole/0.1"

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                self._send_text(INDEX_HTML, "text/html; charset=utf-8")
                return
            if parsed.path == "/app.css":
                self._send_text(APP_CSS, "text/css; charset=utf-8")
                return
            if parsed.path == "/app.js":
                self._send_text(APP_JS, "application/javascript; charset=utf-8")
                return
            if parsed.path == "/api/status":
                if not self._authorized():
                    return
                self._send_json(_status_payload(config))
                return
            if parsed.path == "/api/options":
                if not self._authorized():
                    return
                self._send_json(_options_payload(config))
                return
            self._send_json({"ok": False, "message": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/api/") and not self._authorized():
                return
            if parsed.path == "/api/run":
                payload = self._read_json()
                if payload is None:
                    return
                self._send_json(_run_console_command(config, payload))
                return
            if parsed.path == "/api/upload":
                self._handle_upload(parsed)
                return
            self._send_json({"ok": False, "message": "not found"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, fmt: str, *args: Any) -> None:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {self.address_string()} {fmt % args}")

        def _authorized(self) -> bool:
            if not config.token:
                return True
            token = self.headers.get("X-Robot-Token", "")
            if token == config.token:
                return True
            self._send_json({"ok": False, "message": "unauthorized"}, status=HTTPStatus.UNAUTHORIZED)
            return False

        def _read_json(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json({"ok": False, "message": f"invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return None
            if not isinstance(data, dict):
                self._send_json({"ok": False, "message": "request JSON must be an object"}, status=HTTPStatus.BAD_REQUEST)
                return None
            return data

        def _handle_upload(self, parsed) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                self._send_json({"ok": False, "message": "empty upload"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length > config.max_upload_bytes:
                self._send_json({"ok": False, "message": "upload is too large"}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            query = parse_qs(parsed.query)
            name = _safe_filename((query.get("name") or ["upload.bin"])[0])
            upload_dir = config.data_root / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            output_path = upload_dir / name
            with output_path.open("wb") as stream:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    stream.write(chunk)
                    remaining -= len(chunk)
            self._send_json(
                {
                    "ok": True,
                    "message": "file uploaded",
                    "path": str(output_path),
                    "size": output_path.stat().st_size,
                }
            )

        def _send_text(self, text: str, content_type: str, *, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            self.wfile.write(body)

    return RobotConsoleHandler


def _status_payload(config: ConsoleConfig) -> dict[str, Any]:
    return {
        "ok": True,
        "mock": config.mock,
        "repo_root": str(config.repo_root),
        "data_root": str(config.data_root),
        "host": config.host,
        "port": config.port,
        "token_required": bool(config.token),
        "allow_real": config.allow_real,
        "python": sys.version.split()[0],
    }


def _options_payload(config: ConsoleConfig) -> dict[str, Any]:
    try:
        usage_profile = load_config_file(config.agent_root / "open" / "profiles" / "usage_profile.yaml")
        development_profile = normalize_development_profile(
            load_config_file(config.agent_root / "open" / "profiles" / "development_profile.yaml")
        )
    except Exception:
        if config.mock:
            return _mock_options_payload()
        raise
    skill_bank = development_profile.get("skill_bank", {})
    bindings = development_profile.get("skill_action_bindings", {})
    unified_skills = development_profile.get("skills", {})
    roles: set[str] = set()
    skills: set[str] = set()
    action_templates: set[str] = set()
    action_template_arg_schemas = (
        _action_template_arg_schemas_from_skills(unified_skills) if isinstance(unified_skills, dict) else {}
    )
    object_names: set[str] = set()

    objects = usage_profile.get("object_registry", {}).get("objects", [])
    if isinstance(objects, list):
        for item in objects:
            if not isinstance(item, dict):
                continue
            object_name = str(item.get("name") or "").strip()
            if object_name:
                object_names.add(object_name)
            roles.update(_string_values(item.get("roles")))
            object_skills = _string_values(item.get("skills"))
            skills.update(object_skills)

    if isinstance(skill_bank, dict):
        skills.update(_skill_names_from_bank(skill_bank))
        roles.update(_roles_from_skill_bank(skill_bank))
        if isinstance(bindings, dict):
            action_template_arg_schemas.update(
                _action_template_arg_schemas_from_skill_bank(skill_bank, bindings)
            )
    if isinstance(bindings, dict):
        action_templates.update(_action_templates_from_bindings(bindings))
    return {
        "ok": True,
        "mock": config.mock,
        "objects": sorted(object_names),
        "roles": sorted(roles),
        "skills": sorted(skills),
        "actionTemplates": sorted(action_templates),
        "actionTemplateArgSchemas": action_template_arg_schemas,
    }


def _mock_options_payload() -> dict[str, Any]:
    return {
        "ok": True,
        "mock": True,
        "objects": [
            "示例烧杯",
            "示例试管架",
            "示例滴瓶",
        ],
        "roles": [
            "closure",
            "fixture",
            "liquid_container",
            "movable",
            "place_target",
            "surface",
            "tube_holder",
        ],
        "skills": [
            "custom_drag_teach",
            "insert_object",
            "move_object",
            "pick_up_object",
            "place_held_object",
            "transfer_liquid",
            "twist_control",
        ],
        "actionTemplates": [
            "insert_object",
            "move_object",
            "observe",
            "pick_up_object",
            "place_held_object",
            "press",
            "transfer_liquid",
            "twist_control",
        ],
        "actionTemplateArgSchemas": {
            "move_object": {
                "destination": {"type": "object", "required": True, "roles_any": ["place_target", "surface"]},
                "placement_relation": {"type": "enum", "required": False, "values": ["near", "on_top", "inside"]},
                "placement_offset_m": {"type": "number", "required": False},
            },
            "twist_control": {
                "angle_deg": {"type": "number", "required": False},
                "dwell_ms": {"type": "number", "required": False},
                "target_state": {"type": "enum", "required": False, "values": ["open", "closed"]},
            },
        },
    }


def _skill_names_from_bank(skill_bank: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    cross_scene = skill_bank.get("cross_scene_skills", {})
    if isinstance(cross_scene, dict):
        names.update(str(name) for name in cross_scene if str(name).strip())
    domain_banks = skill_bank.get("domain_skill_banks", {})
    if isinstance(domain_banks, dict):
        for domain in domain_banks.values():
            if isinstance(domain, dict) and isinstance(domain.get("skills"), dict):
                names.update(str(name) for name in domain["skills"] if str(name).strip())
    legacy = skill_bank.get("skills", {})
    if isinstance(legacy, dict):
        names.update(str(name) for name in legacy if str(name).strip())
    return names


def _roles_from_skill_bank(skill_bank: dict[str, Any]) -> set[str]:
    roles: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"roles_any", "roles_all"}:
                    roles.update(_string_values(child))
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(skill_bank)
    return roles


def _action_templates_from_bindings(bindings: dict[str, Any]) -> set[str]:
    templates: set[str] = set()
    for raw in bindings.values():
        if not isinstance(raw, dict):
            continue
        template = raw.get("action_template", raw.get("template", raw.get("skill")))
        if isinstance(template, str) and template.strip():
            templates.add(template.strip())
    return templates


def _action_template_arg_schemas_from_skills(skills: dict[str, Any]) -> dict[str, Any]:
    schemas: dict[str, Any] = {}
    fallback_schemas: dict[str, Any] = {}
    for name, skill in skills.items():
        if not isinstance(skill, dict):
            continue
        execution = skill.get("execution")
        template = None
        if isinstance(execution, dict):
            raw_template = execution.get("action_template")
            if isinstance(raw_template, str) and raw_template.strip():
                template = raw_template.strip()
        if not template:
            raw_template = skill.get("action_template")
            if isinstance(raw_template, str) and raw_template.strip():
                template = raw_template.strip()
        args_schema = skill.get("args")
        if not template or not isinstance(args_schema, dict):
            continue
        fallback_schemas.setdefault(template, args_schema)
        if str(name) == template:
            schemas[template] = args_schema
    for template, schema in fallback_schemas.items():
        schemas.setdefault(template, schema)
    return {template: schemas[template] for template in sorted(schemas)}


def _action_template_arg_schemas_from_skill_bank(
    skill_bank: dict[str, Any],
    bindings: dict[str, Any],
) -> dict[str, Any]:
    contracts: dict[str, Any] = {}
    cross_scene = skill_bank.get("cross_scene_skills", {})
    if isinstance(cross_scene, dict):
        contracts.update(cross_scene)
    domain_banks = skill_bank.get("domain_skill_banks", {})
    if isinstance(domain_banks, dict):
        for domain in domain_banks.values():
            if isinstance(domain, dict) and isinstance(domain.get("skills"), dict):
                contracts.update(domain["skills"])
    legacy = skill_bank.get("skills", {})
    if isinstance(legacy, dict):
        contracts.update(legacy)

    schemas: dict[str, Any] = {}
    fallback_schemas: dict[str, Any] = {}
    for name, contract in contracts.items():
        if not isinstance(contract, dict):
            continue
        binding = bindings.get(name)
        if not isinstance(binding, dict):
            continue
        raw_template = binding.get("action_template", binding.get("template", binding.get("skill")))
        if not isinstance(raw_template, str) or not raw_template.strip():
            continue
        args_schema = contract.get("args")
        if not isinstance(args_schema, dict):
            continue
        template = raw_template.strip()
        fallback_schemas.setdefault(template, args_schema)
        if str(name) == template:
            schemas[template] = args_schema
    for template, schema in fallback_schemas.items():
        schemas.setdefault(template, schema)
    return {template: schemas[template] for template in sorted(schemas)}


def _teaching_default_phase_names(teaching: dict[str, Any]) -> list[str]:
    phases = teaching.get("default_phases")
    if not isinstance(phases, list):
        return []
    names: list[str] = []
    for phase in phases:
        if isinstance(phase, str) and phase.strip():
            names.append(phase.strip())
        elif isinstance(phase, dict) and str(phase.get("phase", "")).strip():
            names.append(str(phase["phase"]).strip())
    return names


def _string_values(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _string_list_arg(value: Any) -> list[str]:
    if isinstance(value, str):
        return [item.strip() for item in re.split(r"[\n,]+", value) if item.strip()]
    return _string_values(value)


def _json_object_arg(value: Any, key: str) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a JSON object")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{key} is invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{key} must be a JSON object")
    return parsed


def _json_value_arg(value: Any, key: str) -> Any:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{key} is invalid JSON: {exc}") from exc


def _write_config_file(path: Path, data: dict[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _run_development_skill_upsert(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    profile_path = config.agent_root / "open" / "profiles" / "development_profile.yaml"
    original_text = profile_path.read_text(encoding="utf-8")
    profile = load_config_file(profile_path)
    if not isinstance(profile, dict):
        raise ValueError("development_profile.yaml must contain an object")

    name = _required(args, "name")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("name must use letters, numbers, and underscores, and cannot start with a number")
    description = _required(args, "description")
    owner = _required(args, "owner")
    action_template = _required(args, "actionTemplate")
    roles = _string_list_arg(args.get("roles"))
    phases = _string_list_arg(args.get("phases"))
    unsupported = _string_list_arg(args.get("unsupportedRequests"))
    args_schema = _json_object_arg(args.get("argsSchema"), "argsSchema")
    default_args = _json_object_arg(args.get("defaultArgs"), "defaultArgs")
    preconditions = _json_value_arg(args.get("preconditions"), "preconditions")
    target_optional = _bool(args, "targetOptional")

    if not roles and not target_optional:
        raise ValueError("roles are required unless targetOptional is enabled")
    raw_args_schema = args.get("argsSchema")
    if raw_args_schema is None or (isinstance(raw_args_schema, str) and raw_args_schema.strip() == ""):
        raise ValueError("argsSchema is required; use {} when the skill has no arguments")
    if not _bool(args, "noTeaching") and not phases:
        raise ValueError("phases are required unless noTeaching is enabled")

    target = {"optional": True, "any_world_object": True} if target_optional else {"roles_any": roles}
    teaching: dict[str, Any] = {"required": False} if _bool(args, "noTeaching") else {"required": True}
    if phases and not _bool(args, "noTeaching"):
        teaching["phases"] = phases

    skill_entry: dict[str, Any] = {
        "description": description,
        "owner": owner,
        "target": target,
        "execution": {"action_template": action_template},
        "teaching": teaching,
        "args": args_schema,
    }
    if default_args:
        skill_entry["default_args"] = default_args
    if preconditions is not None:
        skill_entry["preconditions"] = preconditions
    if unsupported:
        skill_entry["unsupported_requests"] = unsupported
    skills = profile.setdefault("skills", {})
    if not isinstance(skills, dict):
        raise ValueError("skills must be an object")
    skills[name] = skill_entry
    _remove_legacy_skill_entries(profile, name)

    _write_config_file(profile_path, profile)
    if _bool(args, "skipValidate"):
        return {
            "ok": True,
            "message": "skill saved",
            "command": "development-skill-upsert",
            "path": str(profile_path),
            "skill": name,
        }

    validation = _run_console_command(config, {"command": "check-profile", "args": {"profile": "development"}})
    if not validation.get("ok"):
        profile_path.write_text(original_text, encoding="utf-8")
        return {
            "ok": False,
            "message": "skill validation failed; changes were rolled back",
            "command": "development-skill-upsert",
            "path": str(profile_path),
            "skill": name,
            "validation": validation,
        }
    return {
        "ok": True,
        "message": "skill saved and validated",
        "command": "development-skill-upsert",
        "path": str(profile_path),
        "skill": name,
        "validation": validation,
    }


def _run_development_skill_items(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    profile_path = config.agent_root / "open" / "profiles" / "development_profile.yaml"
    profile = normalize_development_profile(load_config_file(profile_path))
    skills = profile.get("skills")
    skill_bank = profile.get("skill_bank")
    bindings = profile.get("skill_action_bindings")
    previews = profile.get("skill_preview_templates")
    binding_map = bindings if isinstance(bindings, dict) else {}
    items_by_name: dict[str, dict[str, Any]] = {}

    if isinstance(skills, dict):
        for raw_name, raw_skill in sorted(skills.items()):
            if not isinstance(raw_skill, dict):
                continue
            name = str(raw_name)
            item = _public_development_skill_item(name, raw_skill, binding_map.get(name))
            if item:
                items_by_name[name] = item

    if isinstance(skill_bank, dict):
        for name, contract in sorted(_skill_contracts_from_bank(skill_bank).items()):
            if not isinstance(contract, dict):
                continue
            if name in items_by_name:
                _merge_development_skill_item(items_by_name[name], contract, binding_map.get(name))
                continue
            item = _public_development_skill_item(name, contract, binding_map.get(name))
            if item:
                items_by_name[name] = item

    for name, binding in sorted(binding_map.items()):
        name = str(name)
        if not isinstance(binding, dict) or not name.strip():
            continue
        if name in items_by_name:
            _merge_development_skill_item(items_by_name[name], {}, binding)
            continue
        item = _public_development_skill_item(name, {}, binding)
        if item:
            items_by_name[name] = item

    if isinstance(previews, dict):
        for raw_name in sorted(previews):
            name = str(raw_name)
            if name.strip() and name not in items_by_name:
                items_by_name[name] = _public_development_skill_item(name, {}, binding_map.get(name))

    items = [items_by_name[name] for name in sorted(items_by_name)]
    data = {"skills": items, "profile": str(profile_path)}
    return {
        "ok": True,
        "message": "development skills loaded",
        "command": "development-skill-items",
        "args": args,
        "duration_s": 0.0,
        "stdout": json.dumps(data, ensure_ascii=False, indent=2),
        "stderr": "",
        "data": data,
    }


def _skill_contracts_from_bank(skill_bank: dict[str, Any]) -> dict[str, dict[str, Any]]:
    contracts: dict[str, dict[str, Any]] = {}
    cross_scene = skill_bank.get("cross_scene_skills", {})
    if isinstance(cross_scene, dict):
        for raw_name, contract in cross_scene.items():
            name = str(raw_name).strip()
            if name and isinstance(contract, dict):
                contracts[name] = contract
    domain_banks = skill_bank.get("domain_skill_banks", {})
    if isinstance(domain_banks, dict):
        for domain in domain_banks.values():
            if not isinstance(domain, dict) or not isinstance(domain.get("skills"), dict):
                continue
            for raw_name, contract in domain["skills"].items():
                name = str(raw_name).strip()
                if name and isinstance(contract, dict):
                    contracts[name] = contract
    legacy = skill_bank.get("skills", {})
    if isinstance(legacy, dict):
        for raw_name, contract in legacy.items():
            name = str(raw_name).strip()
            if name and isinstance(contract, dict):
                contracts[name] = contract
    return contracts


def _binding_action_template(binding: Any) -> str:
    if not isinstance(binding, dict):
        return ""
    raw = binding.get("action_template", binding.get("template", binding.get("skill")))
    return raw.strip() if isinstance(raw, str) else ""


def _public_development_skill_item(
    name: str,
    skill: dict[str, Any],
    binding: Any | None = None,
) -> dict[str, Any]:
    execution = skill.get("execution") if isinstance(skill.get("execution"), dict) else {}
    teaching = skill.get("teaching") if isinstance(skill.get("teaching"), dict) else {}
    target = skill.get("target") if isinstance(skill.get("target"), dict) else {}
    binding_teaching = binding.get("teaching") if isinstance(binding, dict) and isinstance(binding.get("teaching"), dict) else {}
    roles = _string_values(target.get("roles_any") or skill.get("roles_any"))
    target_optional = bool(target.get("optional")) and (bool(target.get("any_world_object")) or not roles)
    phases = _teaching_default_phase_names({"default_phases": teaching.get("phases")})
    if not phases:
        phases = _string_values(teaching.get("phases"))
    if not phases:
        phases = _teaching_default_phase_names({"default_phases": binding_teaching.get("default_phases")})
    if not phases:
        phases = _string_values(binding_teaching.get("phases"))
    return {
        "name": name,
        "description": str(skill.get("description") or ""),
        "owner": str(skill.get("owner") or (binding.get("owner") if isinstance(binding, dict) else "") or ""),
        "actionTemplate": str(execution.get("action_template") or skill.get("action_template") or _binding_action_template(binding)),
        "roles": roles,
        "targetOptional": target_optional,
        "noTeaching": teaching.get("required") is False,
        "phases": phases,
        "argsSchema": skill.get("args") if isinstance(skill.get("args"), dict) else {},
        "defaultArgs": skill.get("default_args") if isinstance(skill.get("default_args"), dict) else {},
        "preconditions": skill.get("preconditions"),
        "unsupportedRequests": _string_values(skill.get("unsupported_requests")),
    }


def _merge_development_skill_item(item: dict[str, Any], skill: dict[str, Any], binding: Any | None = None) -> None:
    supplemental = _public_development_skill_item(str(item.get("name") or ""), skill, binding)
    for key in ("description", "owner", "actionTemplate"):
        if not item.get(key) and supplemental.get(key):
            item[key] = supplemental[key]
    for key in ("roles", "phases", "unsupportedRequests"):
        if not item.get(key) and supplemental.get(key):
            item[key] = supplemental[key]
    for key in ("argsSchema", "defaultArgs", "preconditions"):
        if not item.get(key) and supplemental.get(key):
            item[key] = supplemental[key]
    if not item.get("targetOptional") and supplemental.get("targetOptional"):
        item["targetOptional"] = supplemental["targetOptional"]
    if item.get("noTeaching") is False and supplemental.get("noTeaching") is True:
        item["noTeaching"] = True


def _mock_development_skill_items() -> list[dict[str, Any]]:
    return [
        {
            "name": "custom_drag_teach",
            "description": "通过拖动示教录制自定义动作。",
            "owner": "arm",
            "actionTemplate": "custom_drag_teach",
            "roles": ["movable"],
            "targetOptional": False,
            "noTeaching": False,
            "phases": ["approach", "execute", "retract"],
            "argsSchema": {},
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "insert_object",
            "description": "将一个物体或工具插入另一个目标。",
            "owner": "arm",
            "actionTemplate": "insert_object",
            "roles": ["movable"],
            "targetOptional": False,
            "noTeaching": True,
            "phases": [],
            "argsSchema": {"destination": {"type": "object", "required": True}},
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "move_object",
            "description": "移动指定物体到目标位置。",
            "owner": "arm",
            "actionTemplate": "move_object",
            "roles": ["movable"],
            "targetOptional": False,
            "noTeaching": True,
            "phases": [],
            "argsSchema": {
                "destination": {"type": "object", "required": True, "roles_any": ["place_target", "surface"]},
                "placement_relation": {"type": "enum", "required": False, "values": ["near", "on_top", "inside"]},
            },
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "observe",
            "description": "观察指定物体或场景区域。",
            "owner": "camera",
            "actionTemplate": "observe",
            "roles": [],
            "targetOptional": True,
            "noTeaching": True,
            "phases": [],
            "argsSchema": {},
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "pick_up_object",
            "description": "抓取指定物体。",
            "owner": "arm",
            "actionTemplate": "pick_up_object",
            "roles": ["movable"],
            "targetOptional": False,
            "noTeaching": False,
            "phases": ["pre_grasp", "grasp", "lift"],
            "argsSchema": {},
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "place_held_object",
            "description": "放置当前持有物体。",
            "owner": "arm",
            "actionTemplate": "place_held_object",
            "roles": ["place_target", "surface"],
            "targetOptional": False,
            "noTeaching": False,
            "phases": ["place_approach", "place", "release"],
            "argsSchema": {},
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "press",
            "description": "按压按钮、开关或柔性目标。",
            "owner": "arm",
            "actionTemplate": "press",
            "roles": ["pressable"],
            "targetOptional": False,
            "noTeaching": False,
            "phases": ["press_approach_pose", "press_pose", "press_retract_pose"],
            "argsSchema": {"force_n": {"type": "number", "required": False}},
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "transfer_liquid",
            "description": "将液体从源容器转移到目标容器。",
            "owner": "arm",
            "actionTemplate": "transfer_liquid",
            "roles": ["liquid_container"],
            "targetOptional": False,
            "noTeaching": False,
            "phases": ["pour_approach_pose", "pour_pose", "pour_retract_pose"],
            "argsSchema": {"volume_ml": {"type": "number", "required": False}},
            "defaultArgs": {},
            "preconditions": None,
            "unsupportedRequests": [],
        },
        {
            "name": "twist_control",
            "description": "围绕目标轴线旋转，用于旋盖或旋钮。",
            "owner": "arm",
            "actionTemplate": "twist_control",
            "roles": ["closure"],
            "targetOptional": False,
            "noTeaching": False,
            "phases": ["twist_approach_pose", "twist_pose", "twist_retract_pose"],
            "argsSchema": {"angle_deg": {"type": "number", "required": False}},
            "defaultArgs": {"angle_deg": 90},
            "preconditions": None,
            "unsupportedRequests": ["torque-limited cap opening"],
        },
    ]


def _remove_legacy_skill_entries(profile: dict[str, Any], name: str) -> None:
    skill_bank = profile.get("skill_bank")
    if isinstance(skill_bank, dict):
        cross_scene = skill_bank.get("cross_scene_skills")
        if isinstance(cross_scene, dict):
            cross_scene.pop(name, None)
        domain_banks = skill_bank.get("domain_skill_banks")
        if isinstance(domain_banks, dict):
            for domain in domain_banks.values():
                if isinstance(domain, dict) and isinstance(domain.get("skills"), dict):
                    domain["skills"].pop(name, None)
    bindings = profile.get("skill_action_bindings")
    if isinstance(bindings, dict):
        bindings.pop(name, None)
    previews = profile.get("skill_preview_templates")
    if isinstance(previews, dict):
        previews.pop(name, None)


def _run_console_command(
    config: ConsoleConfig,
    payload: dict[str, Any],
) -> dict[str, Any]:
    name = str(payload.get("command") or "").strip()
    args = payload.get("args") or {}
    if not isinstance(args, dict):
        return {"ok": False, "message": "args must be an object"}
    if name in {"agent-run", "agent-run-confirmed"}:
        try:
            _validate_agent_run_request(config, args)
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name.startswith("robot-system-"):
        try:
            return _finalize_command_result(
                config, _run_robot_system_command(config, name, args)
            )
        except (ValueError, RuntimeError) as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-log-view":
        try:
            return _run_debug_log_view(config, args)
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "development-skill-items":
        try:
            return _run_development_skill_items(config, args)
        except Exception as exc:
            if not config.mock:
                return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-perception-tf-frames":
        try:
            return _finalize_command_result(config, _run_debug_perception_tf_frames(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-perception-tf-tree":
        try:
            return _finalize_command_result(config, _run_debug_perception_tf_tree(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-perception-visual":
        try:
            return _finalize_command_result(config, _run_debug_perception_visual(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-tool-io-history":
        try:
            return _finalize_command_result(config, _run_debug_io_history(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-protocol-view":
        return _finalize_command_result(config, _run_debug_protocol_view(config, args))
    if name == "debug-session-start":
        return _finalize_command_result(config, _run_debug_session_start(config, args))
    if name == "debug-session-snapshot":
        return _finalize_command_result(config, _run_debug_session_snapshot(config, args))
    if name == "debug-session-list":
        return _finalize_command_result(config, _run_debug_session_list(config, args))
    if name == "debug-replay-list":
        return _finalize_command_result(config, _run_debug_replay_list(config, args))
    if name == "debug-replay-load":
        try:
            return _finalize_command_result(config, _run_debug_replay_load(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-error-classify":
        return _finalize_command_result(config, _run_debug_error_classify(config, args))
    if name == "debug-report-generate":
        try:
            return _finalize_command_result(config, _run_debug_report_generate(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-live-overview":
        try:
            return _finalize_command_result(config, _run_debug_live_overview(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-error-aggregate":
        try:
            return _finalize_command_result(config, _run_debug_error_aggregate(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-motion-state":
        try:
            return _finalize_command_result(config, _run_debug_motion_state(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-point-list":
        try:
            return _finalize_command_result(config, _run_debug_point_list(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-task-trace":
        try:
            return _finalize_command_result(config, _run_debug_task_trace(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if config.mock:
        try:
            return _finalize_command_result(config, _mock_console_command(name, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "development-skill-upsert":
        try:
            return _finalize_command_result(config, _run_development_skill_upsert(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "hardware-extension-info":
        try:
            return _finalize_command_result(config, _hardware_extension_info(config.agent_root, args, mock=False))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "hardware-extension-draft":
        try:
            return _finalize_command_result(config, _run_hardware_extension_draft(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "hardware-extension-check":
        try:
            return _finalize_command_result(config, _run_hardware_extension_check(args, mock=False))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name in {"debug-status-overview", "debug-status-safety", "debug-status-runtime", "debug-status-machine"}:
        try:
            return _finalize_command_result(config, _run_debug_status(config, name, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-ros-items":
        try:
            return _run_debug_ros_items(config, args)
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-interface-items":
        try:
            return _run_debug_interface_items(config, args)
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "debug-perception-tf":
        try:
            return _finalize_command_result(config, _run_debug_perception_tf(config, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name.startswith("debug-interface-"):
        try:
            return _finalize_command_result(config, _run_debug_interface(config, name, args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name.startswith("debug-tool-"):
        try:
            return _finalize_command_result(config, _run_debug_tool(config, name, args))
        except (ValueError, RuntimeError) as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "agent-plan-preview":
        try:
            return _finalize_command_result(config, _run_agent_plan_preview(args))
        except ValueError as exc:
            return {"ok": False, "message": str(exc), "command": name}
    if name == "agent-run-confirmed":
        try:
            return _finalize_command_result(config, _run_agent_confirmed(args))
        except (ValueError, RuntimeError) as exc:
            return {"ok": False, "message": str(exc), "command": name}
    try:
        spec = _build_command(config, name, args)
    except ValueError as exc:
        return {"ok": False, "message": str(exc), "command": name}

    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_path(config.agent_root, _prepend_path(config.repo_root, env.get("PYTHONPATH")))
    started = time.time()
    try:
        completed = subprocess.run(
            spec.argv,
            cwd=config.repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=spec.timeout_s,
            check=False,
        )
    except OSError as exc:
        return _finalize_command_result(config, {
            "ok": False,
            "message": str(exc),
            "command": name,
            "argv": spec.argv,
            "returncode": None,
            "duration_s": round(time.time() - started, 3),
            "stdout": "",
            "stderr": str(exc),
        })
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "message": f"command timed out after {spec.timeout_s:.0f}s",
            "command": name,
            "argv": spec.argv,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
        }

    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    parsed: Any = None
    if spec.parse_json and stdout.strip():
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError:
            parsed = None
    ok = completed.returncode == 0
    if isinstance(parsed, dict) and "ok" in parsed:
        ok = ok and parsed.get("ok") is True
    return _finalize_command_result(config, {
        "ok": ok,
        "message": "command completed" if ok else "command failed",
        "command": name,
        "argv": spec.argv,
        "returncode": completed.returncode,
        "duration_s": round(time.time() - started, 3),
        "stdout": stdout,
        "stderr": stderr,
        "data": parsed,
    })


def _mock_console_command(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if not name:
        return {"ok": False, "mock": True, "message": "command is required"}
    data: dict[str, Any] = {"ok": True, "mock": True}
    if name in {"usage-list", "usage-summary"}:
        data["objects"] = [
            {
                "name": "示例烧杯",
                "roles": ["movable", "liquid_container"],
                "skills": ["pick_up_object", "move_object", "transfer_liquid"],
            },
            {
                "name": "示例试管架",
                "roles": ["fixture", "tube_holder", "place_target"],
                "skills": ["insert_object", "place_held_object"],
            },
        ]
    elif name == "usage-show":
        data["object"] = {
            "name": str(args.get("name") or "示例物体"),
            "roles": ["movable"],
            "skills": ["pick_up_object", "move_object"],
            "description": "mock preview object; no profile was changed",
        }
    elif name in {"usage-upsert", "usage-delete", "development-skill-upsert"}:
        data["changed"] = False
        data["note"] = "mock mode: no files were written"
    elif name == "development-skill-items":
        data["skills"] = _mock_development_skill_items()
    elif name.startswith("model-"):
        data["modeling"] = {
            "object": args.get("objectName") or "示例物体",
            "output_dir": args.get("outputDir") or "outputs/object_modeling/mock_object",
        }
    elif name == "agent-run":
        data["plan_preview"] = "1. 模拟解析任务；2. 模拟生成机器人动作；3. mock 模式不执行真机。"
    elif name == "agent-plan-preview":
        data["plan_preview"] = "1. 模拟解析任务。\n2. 模拟生成机器人动作。\n\n请确认是否执行。"
        data["plan"] = {
            "intent": str(args.get("instruction") or "mock task"),
            "calls": [
                {
                    "step_id": "step_001",
                    "owner": "arm",
                    "target": "示例物体",
                    "skill": "move_object",
                    "args": {},
                    "user_text": "模拟移动示例物体。",
                }
            ],
            "unmapped_requests": [],
            "safety_notes": [],
        }
        data["needs_confirmation"] = True
        data["executable"] = True
        data["user_feedback"] = [{"kind": "mock_feedback", "feedback": args.get("feedback")}] if args.get("feedback") else []
    elif name == "agent-run-confirmed":
        data["plan_preview"] = "1. 模拟解析任务；2. 模拟生成机器人动作；3. mock 模式不执行真机。"
        data["executed"] = [{"step_id": "step_001", "status": "mock"}]
        data["message"] = "mock task executed"
    elif name == "hardware-extension-info":
        return _hardware_extension_info(Path("agent"), args, mock=True)
    elif name == "hardware-extension-check":
        return _run_hardware_extension_check(args, mock=True)
    elif name == "hardware-extension-draft":
        return _mock_hardware_extension_draft(args)
    elif name.startswith("check-"):
        data["checks"] = [{"name": name, "status": "ok", "message": "mock check passed"}]
    elif name.startswith("ros-"):
        data["ros"] = "mock ROS response; no ROS graph was queried"
    elif name == "debug-ros-items":
        data["kind"] = _debug_kind(args, {"topic", "service", "action", "node"}, "topic")
        data["items"] = _mock_debug_ros_items(data["kind"])
    elif name == "debug-status-overview":
        data["target"] = _debug_kind(args, {"agent", "ros", "recorder", "perception", "profiles", "all"}, "all", key="target")
        data["connections"] = [
            {"name": "Agent", "status": "ok", "message": "mock startup check passed"},
            {"name": "ROS", "status": "ok", "message": "mock ROS graph is reachable"},
            {"name": "示教器", "status": "ok", "message": "mock teach device is ready"},
            {"name": "感知模块", "status": "configured", "message": "mock camera/lidar/FoundationPose config exists"},
            {"name": "配置文件", "status": "ok", "message": "mock profiles available"},
        ]
    elif name == "debug-status-safety":
        data["safety"] = [
            {"name": "安全限幅配置", "status": "ok", "message": "mock safety limits available"},
            {"name": "停止接口", "status": "ok", "message": "mock stop interfaces available"},
        ]
    elif name == "debug-status-runtime":
        data["runtime"] = [
            {"name": "Agent", "status": "idle", "message": "mock agent is idle"},
            {"name": "World State", "status": "ok", "message": "mock world state available"},
        ]
    elif name == "debug-status-machine":
        data["machine"] = [
            {"name": "运行模式", "status": "ok", "message": "mock / 非真机"},
            {"name": "真机使能", "status": "ok", "message": "未使能"},
            {"name": "急停", "status": "ok", "message": "未触发"},
            {"name": "报警", "status": "ok", "message": "无报警"},
            {"name": "速度倍率", "status": "ok", "message": "0%"},
        ]
        data["diagnostics"] = [
            "真机联调前确认 --allow-real、控制柜模式、急停和使能链路。",
            "接入真实控制器后，将这里的 mock 字段替换为安全 PLC / 控制器状态读取。",
        ]
    elif name == "debug-interface-items":
        data["kind"] = _debug_interface_kind(args)
        data["items"] = _debug_interface_items(data["kind"])
    elif name.startswith("debug-interface-"):
        data["interfaces"] = [{"name": name, "status": "ok", "message": "mock interface check passed"}]
        data["diagnostics"] = _diagnostic_suggestions(name.removeprefix("debug-interface-"), str(args.get("item") or "__all__"))
    elif name == "debug-perception-tf":
        source = str(args.get("source") or "openarm_body_link0").strip()
        target = str(args.get("target") or "camera_link").strip()
        data["tf"] = {
            "source": source,
            "target": target,
            "status": "mock",
            "message": "mock mode: TF query was validated but no ROS tf tree was queried",
        }
        data["diagnostics"] = [
            "真机/仿真启动后，用该入口检查 base、camera、lidar、tool 等 frame 是否连通。",
            f"等价终端命令：ros2 run tf2_ros tf2_echo {source} {target}",
        ]
    elif name == "debug-tool-jog":
        data["tool"] = {
            "name": "jog",
            "status": "mock",
            "arm": args.get("arm") or "right",
            "mode": args.get("mode") or "joint",
            "axis": args.get("axis") or "j1_pos",
            "step": args.get("step") or 5,
            "speed_percent": args.get("speed") or 10,
            "message": "mock mode: jog command was validated but not sent to hardware",
        }
        data["diagnostics"] = ["接入真机后将该命令映射到机械臂 jog service/action。"]
    elif name == "debug-tool-point-refresh":
        data["points"] = _mock_debug_points()
    elif name == "debug-tool-point-save":
        data["point"] = {
            "name": args.get("name") or "unnamed_point",
            "arm": args.get("arm") or "right",
            "source": "mock_current_pose",
            "pose": {"x": 0.32, "y": -0.08, "z": 0.18, "rx": 0.0, "ry": 3.14, "rz": 0.0},
        }
        data["points"] = [*_mock_debug_points(), data["point"]]
    elif name == "debug-tool-point-move":
        data["point_move"] = {
            "name": args.get("point") or "unnamed_point",
            "arm": args.get("arm") or "right",
            "status": "mock",
            "message": "mock mode: point move command was validated but not sent to hardware",
        }
    elif name == "debug-tool-io-monitor":
        data["io"] = _mock_debug_io_status()
    elif name.startswith("debug-tool-"):
        data["tool"] = {"name": name, "status": "ok", "message": "mock mode: no hardware command was sent"}
    else:
        raise ValueError(f"unknown command: {name}")
    return {
        "ok": True,
        "mock": True,
        "message": "mock command completed",
        "command": name,
        "args": args,
        "duration_s": 0.0,
        "stdout": json.dumps(data, ensure_ascii=False, indent=2),
        "stderr": "",
        "data": data,
    }


def _run_agent_plan_preview(args: dict[str, Any]) -> dict[str, Any]:
    instruction = _required(args, "instruction")
    feedback = str(args.get("feedback") or "").strip()
    agent = RobotAgent(AgentConfig.from_env(dry_run=True))
    pre_grounding: list[dict[str, Any]] = []
    try:
        pre_grounding = agent.scene_origin_preparer.prepare()
        robot_state = agent.state_monitor.current_state()
        world = agent.world_grounder.ground()
    except Exception as exc:
        return {
            "ok": False,
            "message": f"planning preparation failed: {exc}",
            "command": "agent-plan-preview",
            "data": {
                "ok": False,
                "message": str(exc),
                "pre_grounding": pre_grounding,
                "needs_confirmation": False,
            },
        }

    used_feedback = False

    def confirmation_callback(_prompt_text: str):
        nonlocal used_feedback
        if feedback and not used_feedback:
            used_feedback = True
            return feedback
        return ""

    plan_result = agent._plan_with_user_confirmation(
        instruction,
        world,
        robot_state,
        pre_grounding=pre_grounding,
        confirmation_callback=confirmation_callback,
        max_user_feedback_replans=1,
    )
    if isinstance(plan_result, tuple):
        plan, plan_preview, user_feedback = plan_result
        data = {
            "ok": False,
            "message": "Plan is ready for user confirmation.",
            "pre_grounding": pre_grounding,
            "world": [item.to_dict() for item in world],
            "plan": plan.to_dict(),
            "plan_preview": plan_preview,
            "needs_confirmation": True,
            "user_feedback": user_feedback,
        }
    else:
        data = plan_result.to_dict()
    plan = data.get("plan") if isinstance(data, dict) else {}
    calls = plan.get("calls") if isinstance(plan, dict) else []
    data["executable"] = bool(calls)
    ok = bool(data.get("plan_preview"))
    return {
        "ok": ok,
        "message": "plan ready for confirmation" if ok else data.get("message", "planning failed"),
        "command": "agent-plan-preview",
        "data": data,
    }


def _run_agent_confirmed(args: dict[str, Any]) -> dict[str, Any]:
    instruction = _required(args, "instruction")
    real = _bool(args, "real")
    feedback = str(args.get("feedback") or "").strip()
    if real:
        from core.execution.agent_topic_client import run_instruction_via_ros
        from core.system_manager import request_manager

        system_status = request_manager("status", timeout_s=5.0)
        if system_status.get("autonomous_ready") is not True:
            raise ValueError("整机尚未进入自主模式；请先在“整机控制”中使能或切换到自主模式。")
        if (
            _instruction_requires_navigation(instruction)
            and system_status.get("navigation_ready") is not True
        ):
            raise ValueError("导航尚未就绪；请先完成地图定位并设置机器人初始位姿。")
        if (
            system_status.get("grasp_ready") is not True
            and _instruction_requires_perception_motion(instruction)
        ):
            raise ValueError(str(system_status.get("calibration_reason") or "相机外参未就绪，禁止自动抓取。"))
        result = run_instruction_via_ros(instruction, feedback=feedback)
        return {
            "ok": result.get("ok") is True,
            "message": str(result.get("message") or "robot task finished"),
            "command": "agent-run-confirmed",
            "data": result,
        }

    agent = RobotAgent(AgentConfig.from_env(dry_run=True))
    used_feedback = False

    def confirmation_callback(_prompt_text: str):
        nonlocal used_feedback
        if feedback and not used_feedback:
            used_feedback = True
            return feedback
        return True

    result = agent.run(instruction, confirmation_callback=confirmation_callback, max_user_feedback_replans=1)
    return {
        "ok": bool(result.ok),
        "message": result.message,
        "command": "agent-run-confirmed",
        "data": result.to_dict(),
    }


def _instruction_requires_perception_motion(instruction: str) -> bool:
    text = str(instruction).lower()
    keywords = (
        "抓",
        "拿",
        "拾取",
        "夹取",
        "放到",
        "移动物体",
        "试管",
        "烧杯",
        "瓶",
        "倒液",
        "转液",
        "旋盖",
        "插入",
        "pick",
        "grasp",
        "place",
    )
    return any(keyword in text for keyword in keywords)


def _instruction_requires_navigation(instruction: str) -> bool:
    text = str(instruction).lower()
    keywords = (
        "导航",
        "底盘",
        "移动机器人",
        "机器人移动",
        "走到",
        "前往",
        "去往",
        "navigate",
        "navigation",
        "mobile base",
        "move the robot",
    )
    return any(keyword in text for keyword in keywords)


_POWER_ON_EXPECTED_COMPONENTS = (
    ("base", "底盘驱动", False),
    ("control_authority", "OpenArm机器级控制权威", True),
    ("lidar", "激光雷达驱动", False),
    ("lidar_tf", "雷达坐标", False),
    ("scan", "二维扫描", False),
    ("camera", "深度相机驱动", False),
    ("base_to_body_tf", "底盘到机械臂坐标", False),
)


def _power_on_self_check(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the expected, motion-safe state immediately after power-on."""

    components = data.get("components", {}) if isinstance(data.get("components"), dict) else {}
    checks = [
        {
            "name": label,
            "ok": bool(components.get(name, {}).get("running")),
            "required": required,
            "detail": "已启动" if components.get(name, {}).get("running") else "未启动",
        }
        for name, label, required in _POWER_ON_EXPECTED_COMPONENTS
    ]
    base_running = bool(components.get("base", {}).get("running"))
    base_gated = bool(components.get("base", {}).get("command_gated"))
    checks.append(
        {
            "name": "底盘运动指令隔离",
            "ok": base_gated or not base_running,
            "required": False,
            "detail": (
                "已隔离"
                if base_gated
                else "底盘未启动，不适用"
                if not base_running
                else "未确认"
            ),
        }
    )
    ros_runtime = data.get("ros_runtime", {}) if isinstance(data.get("ros_runtime"), dict) else {}
    arm_feedback_ready = bool(
        ros_runtime.get("joint_states_ready")
        and ros_runtime.get("gripper_state_ready")
    )
    checks.append(
        {
            "name": "OpenArm权威反馈链路",
            "ok": arm_feedback_ready,
            "required": True,
            "detail": "关节与夹爪反馈就绪" if arm_feedback_ready else "反馈未就绪",
        }
    )
    applicable = data.get("mode") == "disabled"
    required_passed = all(
        item["ok"] for item in checks if item.get("required") is True
    )
    passed = bool(
        applicable
        and data.get("mode") == "disabled"
        and data.get("drivers_ready") is True
        and required_passed
    )
    auxiliary_failures = [
        item["name"]
        for item in checks
        if item.get("required") is False and not item["ok"]
    ]
    if passed and auxiliary_failures:
        summary = (
            "核心上电自检通过；以下Agent辅助能力尚未就绪："
            + "、".join(auxiliary_failures)
            + "。"
        )
    elif passed:
        summary = "上电自检通过：OpenArm控制权威和反馈链路已就绪。"
    elif not applicable:
        summary = "机器人已进入第二阶段；如需检查上电状态，请先失能并返回驱动就绪层。"
    else:
        failed = "、".join(
            item["name"]
            for item in checks
            if item.get("required") is True and not item["ok"]
        )
        summary = f"上电自检未通过：{failed or '驱动层未就绪'}。"
    return {
        "ok": passed,
        "degraded": passed and bool(auxiliary_failures),
        "applicable": applicable,
        "checks": checks,
        "summary": summary,
    }


def _run_robot_system_command(config: ConsoleConfig, name: str, args: dict[str, Any]) -> dict[str, Any]:
    actions = {
        "robot-system-status": "status",
        "robot-system-start": "enable",
        "robot-system-stop": "disable",
        "robot-system-switch": "switch",
        "robot-system-nav-initialize": "nav-initialize",
    }
    action = actions.get(name)
    if action is None:
        raise ValueError(f"unsupported robot system command: {name}")
    if config.mock:
        mode = "disabled" if action in {"status", "disable"} else "autonomous"
        mode_enabled = mode == "autonomous"
        data = {
            "ok": True,
            "mode": mode,
            "stage": "drivers_ready" if mode == "disabled" else "enabled",
            "enabled": mode_enabled,
            "drivers_ready": True,
            "runtime_ready": mode_enabled,
            "teach_ready": False,
            "autonomous_ready": mode == "autonomous",
            "navigation_ready": mode == "autonomous",
            "grasp_ready": False,
            "camera_extrinsics_calibrated": False,
            "camera_tf_ready": False,
            "calibration_reason": "mock：D435 外参未标定",
            "ros_runtime": {
                "arm_hardware_inactive": mode == "disabled",
                "arm_hardware_active": mode_enabled,
                "joint_states_ready": True,
                "gripper_state_ready": True,
                "control_authority_intent_ready": mode_enabled,
            },
            "components": {
                **{
                    component: {
                        "running": True,
                        **({"command_gated": True} if component == "base" else {}),
                    }
                    for component, _label, _required in _POWER_ON_EXPECTED_COMPONENTS
                },
                "agent": {"running": mode == "autonomous"},
                "base_gate": {"running": mode_enabled},
            },
            "warnings": [],
            "message": "mock robot system command completed",
        }
    else:
        if action != "status" and not config.allow_real:
            raise ValueError("该 Web GUI 未启用真机整机控制。")
        from core.system_manager import request_manager

        request_payload = {
            "mode": str(args.get("mode") or "autonomous"),
            "confirmed": _bool(args, "confirmed"),
            "operator_ready": _bool(args, "operatorReady"),
            "include_external": True,
        }
        if action == "nav-initialize":
            try:
                raw_pose = (args.get("x"), args.get("y"), args.get("yaw"))
                if any(isinstance(value, bool) for value in raw_pose):
                    raise ValueError
                x, y, yaw = (float(value) for value in raw_pose)
                if not all(math.isfinite(value) for value in (x, y, yaw)):
                    raise ValueError
                request_payload.update(
                    x=x,
                    y=y,
                    yaw=yaw,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("导航初始位姿 x、y、yaw 必须填写数字。") from exc
        data = request_manager(action, request_payload, timeout_s=90.0)
    if action == "status":
        data["power_on_self_check"] = _power_on_self_check(data)
    return {
        "ok": data.get("ok") is True,
        "message": str(
            data.get("message")
            or ("上电自检完成。" if action == "status" else "整机命令已完成。")
        ),
        "command": name,
        "data": data,
    }


def _validate_agent_run_request(config: ConsoleConfig, args: dict[str, Any]) -> None:
    _required(args, "instruction")
    real = _bool(args, "real")
    if real and not config.allow_real:
        raise ValueError("real execution is disabled on this web-console server")
    if real and not _bool(args, "confirmed"):
        raise ValueError("real execution requires explicit confirmation")


def _finalize_command_result(config: ConsoleConfig, result: dict[str, Any]) -> dict[str, Any]:
    if result.get("command") != "debug-log-view":
        _append_command_history(config, result)
    return result


def _append_command_history(config: ConsoleConfig, result: dict[str, Any]) -> None:
    try:
        path = _command_history_path(config)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": result.get("command"),
            "ok": result.get("ok") is True,
            "message": result.get("message"),
            "stdout": _tail_text(str(result.get("stdout") or ""), 6000),
            "stderr": _tail_text(str(result.get("stderr") or ""), 3000),
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        return


def _command_history_path(config: ConsoleConfig) -> Path:
    return config.data_root / "logs" / "command_history.jsonl"


def _tail_text(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[-limit:]


def _positive_int(value: Any, default: int, *, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(parsed, maximum))


def _run_debug_log_view(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    lines = _positive_int(args.get("lines"), 50, maximum=200)
    path = _command_history_path(config)
    entries = _read_command_history(config, lines)
    stdout = _format_history_entries(entries) if entries else "暂无命令历史。先执行一次检查或查询后再查看。"
    return {
        "ok": True,
        "message": "log view completed",
        "command": "debug-log-view",
        "args": {"lines": lines},
        "duration_s": 0.0,
        "stdout": stdout,
        "stderr": "",
        "data": {"entries": entries, "history_path": str(path)},
    }


def _read_command_history(config: ConsoleConfig, lines: int) -> list[dict[str, Any]]:
    path = _command_history_path(config)
    entries: list[dict[str, Any]] = []
    if not path.exists():
        return entries
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()[-lines:]
    except OSError:
        return entries
    for raw in raw_lines:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            entries.append(parsed)
    return entries


def _format_history_entries(entries: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for entry in entries:
        header = f"[{entry.get('time') or '-'}] {entry.get('command') or '-'} {'OK' if entry.get('ok') else 'FAIL'}"
        parts = [header]
        message = str(entry.get("message") or "")
        stdout = str(entry.get("stdout") or "").strip()
        stderr = str(entry.get("stderr") or "").strip()
        if message:
            parts.append(f"message: {message}")
        if stdout:
            parts.append("stdout:\n" + stdout)
        if stderr:
            parts.append("stderr:\n" + stderr)
        blocks.append("\n".join(parts))
    return "\n\n---\n\n".join(blocks)


def _console_env(config: ConsoleConfig) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_path(config.agent_root, _prepend_path(config.repo_root, env.get("PYTHONPATH")))
    return env


def _probe_command(config: ConsoleConfig, name: str, argv: list[str], env: dict[str, str], timeout_s: float = 20.0) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            argv,
            cwd=config.repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return {"name": name, "status": "missing", "message": f"{argv[0]} not found"}
    except subprocess.TimeoutExpired:
        return {"name": name, "status": "timeout", "message": f"timed out after {timeout_s:.0f}s"}
    text = (completed.stdout or completed.stderr or "").strip()
    return {
        "name": name,
        "status": "ok" if completed.returncode == 0 else "error",
        "message": _tail_text(text, 1200) if text else ("ok" if completed.returncode == 0 else "command failed"),
        "returncode": completed.returncode,
    }


def _debug_kind(args: dict[str, Any], allowed: set[str], default: str, *, key: str = "kind") -> str:
    value = str(args.get(key) or default).strip()
    if value not in allowed:
        raise ValueError(f"invalid {key}")
    return value


def _debug_interface_kind(args: dict[str, Any]) -> str:
    return _debug_kind(args, {"agent", "perception", "http", "motion", "hardware"}, "agent")


def _mock_debug_points() -> list[dict[str, Any]]:
    return [
        {
            "name": "home",
            "arm": "right",
            "joint_positions": [0.0, -0.52, 1.05, 0.0, 0.79, 0.0, 0.0],
            "gripper_position": 0.044,
        },
        {
            "name": "observe",
            "arm": "right",
            "pose": {"x": 0.28, "y": 0.0, "z": 0.34, "roll": 0.0, "pitch": 3.14, "yaw": 0.0},
        },
        {
            "name": "pick_demo",
            "arm": "left",
            "pose": {"x": 0.22, "y": 0.18, "z": 0.12, "roll": 0.0, "pitch": 3.14, "yaw": 0.0},
        },
    ]


def _mock_debug_io_status() -> list[dict[str, Any]]:
    states = {"pump": "OFF", "valve": "CLOSED", "gripper": "OPEN"}
    return [
        {
            "id": item["id"],
            "label": item["label"],
            "channel": item["channel"],
            "state": states.get(item["id"], "UNKNOWN"),
            "source": "mock",
            "actions": item.get("actions") or [],
            "direction": "DO",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for item in _mock_hardware_io_items()
    ]


def _debug_item(args: dict[str, Any]) -> str:
    return str(args.get("item") or "__all__").strip() or "__all__"


def _run_debug_status(config: ConsoleConfig, name: str, args: dict[str, Any]) -> dict[str, Any]:
    env = _console_env(config)
    py = sys.executable
    if name == "debug-status-machine":
        checks = _machine_safety_status(config)
        return _debug_result(
            name,
            args,
            True,
            {
                "machine": checks,
                "diagnostics": [
                    "真机联调前确认 --allow-real、控制柜模式、急停和使能链路。",
                    "若急停或报警异常，在右侧终端查看 ROS 控制器和安全相关 topic/service。",
                ],
            },
        )
    if name == "debug-status-safety":
        checks = [
            _profile_status(config, "safety_limits.yaml"),
            _probe_command(config, "ROS Controller", ["ros2", "control", "list_controllers"], env, timeout_s=8.0),
        ]
        key = "safety"
    elif name == "debug-status-runtime":
        checks = [
            _probe_command(config, "Agent", [py, "-m", "core.cli", "--preflight", "--json"], env, timeout_s=45.0),
            _probe_command(config, "ROS Node", ["ros2", "node", "list"], env, timeout_s=8.0),
        ]
        key = "runtime"
    else:
        target = _debug_kind(args, {"agent", "ros", "recorder", "perception", "profiles", "all"}, "all", key="target")
        checks = []
        if target in {"all", "agent"}:
            checks.append(_probe_command(config, "Agent", [py, "-m", "core.cli", "--startup-check", "--json"], env, timeout_s=45.0))
        if target in {"all", "ros"}:
            checks.extend([
                _probe_command(config, "ROS Node", ["ros2", "node", "list"], env, timeout_s=8.0),
                _probe_command(config, "ROS Topic", ["ros2", "topic", "list"], env, timeout_s=8.0),
            ])
        if target in {"all", "recorder"}:
            prefix = str(args.get("servicePrefix") or "/openarm_drag_teach").strip()
            checks.append(_probe_command(config, "示教器", [py, "-m", "core.gui.teach_wizard", "recorder", "status", "--json", "--service-prefix", prefix], env, timeout_s=12.0))
        if target in {"all", "perception"}:
            checks.extend([_profile_status(config, "foundationpose.yaml"), _profile_status(config, "calibration_profile.yaml")])
        if target in {"all", "profiles"}:
            checks.extend(_profile_file_status(config))
        key = "connections"
    ok = all(item.get("status") in {"ok", "configured"} for item in checks)
    return _debug_result(name, args, ok, {key: checks})


def _run_debug_live_overview(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    profile_checks = _profile_file_status(config)
    hardware_items = _configured_hardware_io_items(config) or (_mock_hardware_io_items() if config.mock else [])
    perception_items = _debug_interface_items("perception", config)
    motion_items = _debug_interface_items("motion", config)
    points = _debug_points_for_display(config)
    items = [
        {"name": "GUI 服务", "status": "ok", "message": "web console running"},
        {
            "name": "真机控制",
            "status": "configured" if config.allow_real else "ok",
            "message": "已允许真机命令" if config.allow_real else "mock / 真机锁定",
        },
        {
            "name": "配置文件",
            "status": "ok" if all(item.get("status") == "ok" for item in profile_checks) else "missing",
            "message": f"{sum(1 for item in profile_checks if item.get('status') == 'ok')}/{len(profile_checks)} 已找到",
        },
        {
            "name": "运动接口",
            "status": "configured" if motion_items else "missing",
            "message": f"{len(motion_items)} 个调试对象",
        },
        {
            "name": "感知接口",
            "status": "configured" if perception_items else "missing",
            "message": f"{len(perception_items)} 个调试对象",
        },
        {
            "name": "硬件 IO",
            "status": "configured" if hardware_items else "missing",
            "message": f"{len(hardware_items)} 个通道",
        },
        {
            "name": "点位",
            "status": "configured" if points else "missing",
            "message": f"{len(points)} 个已保存点位",
        },
    ]
    return _debug_result(
        "debug-live-overview",
        args,
        True,
        {
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "overview": items,
            "diagnostics": ["这是调试模式的快速总览；发现异常后进入对应页面或右侧终端继续查接口。"],
        },
    )


def _run_debug_error_aggregate(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    lines = _positive_int(args.get("lines"), 50, maximum=200)
    entries = _read_command_history(config, lines)
    failures = [entry for entry in entries if not entry.get("ok")]
    groups: dict[str, dict[str, Any]] = {}
    for entry in failures:
        command = str(entry.get("command") or "-")
        group = groups.setdefault(
            command,
            {
                "command": command,
                "count": 0,
                "latest_time": "",
                "latest_message": "",
                "latest_stderr": "",
            },
        )
        group["count"] += 1
        group["latest_time"] = str(entry.get("time") or "")
        group["latest_message"] = str(entry.get("message") or "")
        group["latest_stderr"] = _tail_text(str(entry.get("stderr") or "").strip(), 500)
        group["classification"] = classify_debug_issue({**entry, **group})
    errors = sorted(groups.values(), key=lambda item: (item["latest_time"], item["command"]), reverse=True)
    return _debug_result(
        "debug-error-aggregate",
        args,
        True,
        {
            "checked_entries": len(entries),
            "failure_count": len(failures),
            "errors": errors,
            "diagnostics": ["聚合最近命令失败记录；若为空，说明当前 GUI 命令历史里没有失败项。"],
        },
    )


def _run_debug_protocol_view(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    return _debug_result(
        "debug-protocol-view",
        args,
        True,
        {
            **protocol_payload(),
            "diagnostics": ["这是 GUI 和真机/仿真调试数据之间的轻量协议，后续 ROS bridge 或 adapter 按这些字段返回。"],
        },
    )


def _run_debug_session_start(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    session = start_session(config.data_root)
    return _debug_result(
        "debug-session-start",
        args,
        True,
        {
            "session": session,
            "diagnostics": ["已开始新的调试 session；后续快照、报告和 replay 可按 session 归档。"],
        },
    )


def _debug_snapshot_payload(config: ConsoleConfig) -> dict[str, Any]:
    errors = _run_debug_error_aggregate(config, {"lines": 80})["data"]
    return {
        "overview": _run_debug_live_overview(config, {})["data"],
        "tf": _run_debug_perception_tf_tree(config, {})["data"],
        "io": _run_debug_io_monitor(config, {})["data"],
        "motion": _run_debug_motion_state(config, {})["data"],
        "errors": errors,
    }


def _run_debug_session_snapshot(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    saved = write_session_snapshot(config.data_root, _debug_snapshot_payload(config))
    return _debug_result(
        "debug-session-snapshot",
        args,
        True,
        {
            "snapshot": saved,
            "diagnostics": ["已保存当前诊断、TF、I/O、运动和错误聚合快照。"],
        },
    )


def _run_debug_session_list(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    return _debug_result(
        "debug-session-list",
        args,
        True,
        {
            "sessions": list_sessions(config.data_root),
            "diagnostics": ["调试 session 用于记录一次联调或一次实验的状态快照。"],
        },
    )


def _run_debug_replay_list(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    return _debug_result(
        "debug-replay-list",
        args,
        True,
        {
            "replays": replay_items(),
            "diagnostics": ["Replay 用于在没有真机时模拟图像、TF、I/O 等典型状态。"],
        },
    )


def _run_debug_replay_load(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    item_id = _required(args, "id")
    item = replay_item(item_id)
    if item is None:
        raise ValueError("unknown replay item")
    return _debug_result(
        "debug-replay-load",
        args,
        True,
        {
            "replay": item,
            "diagnostics": ["已加载 replay 数据；交互窗口会按 replay command 渲染该样例。"],
        },
    )


def _run_debug_error_classify(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    entries = _read_command_history(config, _positive_int(args.get("lines"), 80, maximum=200))
    failures = [entry for entry in entries if not entry.get("ok")]
    classified = [{**entry, "classification": classify_debug_issue(entry)} for entry in failures[-30:]]
    counts: dict[str, int] = {}
    for entry in classified:
        category = entry["classification"]["category"]
        counts[category] = counts.get(category, 0) + 1
    return _debug_result(
        "debug-error-classify",
        args,
        True,
        {
            "classified": classified,
            "counts": counts,
            "diagnostics": ["异常分类用于把失败归到感知、TF、I/O、运动、安全、skill、接口或系统层。"],
        },
    )


def _run_debug_motion_state(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    ros2_profile = _load_ros2_profile(config)
    state_config = (
        ros2_profile.get("state", {})
        if isinstance(ros2_profile.get("state"), dict)
        else {}
    )
    moveit = (
        ros2_profile.get("moveit", {})
        if isinstance(ros2_profile.get("moveit"), dict)
        else {}
    )
    joint_topic = str(state_config.get("joint_states_topic") or "/joint_states")
    move_action = str(moveit.get("action_name") or "/move_action")
    points = _debug_points_for_display(config)
    if config.mock:
        runtime = {
            "joint_states_ready": True,
            "moveit_ready": True,
            "agent_debug_ready": True,
        }
        mode = "mock"
        autonomous_ready = False
        snapshots: dict[str, Any] = {}
        state_errors: dict[str, str] = {}
    else:
        from core.system_manager import request_manager

        try:
            system_status = request_manager("status", timeout_s=5.0)
            system_error = ""
        except (OSError, RuntimeError, ValueError) as exc:
            system_status = {}
            system_error = str(exc)
        runtime = system_status.get("ros_runtime")
        if not isinstance(runtime, dict):
            runtime = {}
        mode = str(system_status.get("mode") or "unknown")
        autonomous_ready = system_status.get("autonomous_ready") is True
        snapshots = {}
        state_errors = (
            {"left": system_error, "right": system_error} if system_error else {}
        )
        if runtime.get("agent_debug_ready"):
            for arm in ("left", "right"):
                try:
                    result = _run_robot_debug_command(
                        config,
                        {"operation": "state", "arm": arm},
                        timeout_s=8.0,
                    )
                    state = result.get("state")
                    if result.get("ok") is not True or not isinstance(state, dict):
                        raise RuntimeError(
                            str(result.get("message") or "状态接口返回无效数据")
                        )
                    snapshots[arm] = state
                except (OSError, RuntimeError, ValueError) as exc:
                    state_errors[arm] = str(exc)
    items = [
        {"name": "运行模式", "status": "ok" if config.mock or autonomous_ready else "missing", "message": mode},
        {"name": "Joint State", "status": "ok" if runtime.get("joint_states_ready") else "missing", "message": joint_topic},
        {"name": "Move Action", "status": "ok" if runtime.get("moveit_ready") else "missing", "message": move_action},
        {"name": "Agent 调试接口", "status": "ok" if runtime.get("agent_debug_ready") else "missing", "message": "命令/结果话题已就绪" if runtime.get("agent_debug_ready") else "未就绪"},
        {"name": "点位数量", "status": "configured" if points else "missing", "message": str(len(points))},
        *[
            {
                "name": f"{'左' if arm == 'left' else '右'}臂实时状态",
                "status": "ok" if arm in snapshots else "missing",
                "message": _format_debug_arm_state(snapshots[arm]) if arm in snapshots else state_errors.get(arm, "调试接口未上线"),
            }
            for arm in ("left", "right")
        ],
        {"name": "运动限位", "status": "configured", "message": "由 safety_limits.yaml 和控制器限位共同约束"},
        {"name": "报警 / 清错", "status": "configured", "message": "等待控制器报警码和 clear-error service 接入"},
        {"name": "运动执行链路", "status": "ok" if autonomous_ready else "missing", "message": "GUI → Agent 调试协议 → 安全门 → MoveIt"},
    ]
    return _debug_result(
        "debug-motion-state",
        args,
        True,
        {
            "motion": items,
            "states": snapshots,
            "state_errors": state_errors,
            "diagnostics": ["该卡片读取真实 JointState 和双臂 TCP；需要主动移动时仍使用“手动点动”。"],
        },
    )


def _format_debug_arm_state(state: dict[str, Any]) -> str:
    joints = state.get("joint_positions")
    pose = state.get("pose")
    if not isinstance(joints, list) or not isinstance(pose, dict):
        return "状态数据不完整"
    joint_text = ", ".join(f"{float(value):.3f}" for value in joints)
    pose_text = ", ".join(
        f"{axis}={float(pose.get(axis, 0.0)):.3f}"
        for axis in ("x", "y", "z", "roll", "pitch", "yaw")
    )
    gripper = state.get("gripper_position")
    gripper_text = "未知" if gripper is None else f"{float(gripper):.4f}"
    return f"q=[{joint_text}] rad；TCP({pose_text})；夹爪={gripper_text}"


def _run_debug_point_list(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    points = _debug_points_for_display(config)
    counts: dict[str, int] = {}
    for point in points:
        arm = str(point.get("arm") or "unknown")
        counts[arm] = counts.get(arm, 0) + 1
    return _debug_result(
        "debug-point-list",
        args,
        True,
        {
            "points": points,
            "counts": counts,
            "diagnostics": ["该卡片用于查看已保存点位清单；记录新点或回到点位仍在“手动点动”卡片完成。"],
        },
    )


def _run_debug_task_trace(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    instruction = str(args.get("instruction") or "").strip()
    if not instruction:
        raise ValueError("请输入要调试的自然语言任务指令")
    stages = task_trace_stages(allow_real=config.allow_real)
    return _debug_result(
        "debug-task-trace",
        args,
        True,
        {
            "instruction": instruction,
            "stages": stages,
            "diagnostics": ["这是任务链路调试视图，不直接驱动硬件；需要执行任务时回到使用模式运行页。"],
        },
    )


def _debug_points_for_display(config: ConsoleConfig) -> list[dict[str, Any]]:
    points = _load_debug_points(config)
    if config.mock and not points:
        return _mock_debug_points()
    return points


def _nested_config_value(node: Any, key: str) -> str:
    if not isinstance(node, dict):
        return ""
    value = node.get(key)
    if value is None:
        return ""
    return str(value).strip()


def _machine_safety_status(config: ConsoleConfig) -> list[dict[str, Any]]:
    mode = "真机允许" if config.allow_real else "mock / 真机锁定"
    enable = "允许真机命令" if config.allow_real else "未使能"
    speed = "100%" if config.allow_real else "0%"
    return [
        {"name": "运行模式", "status": "ok", "message": mode},
        {"name": "真机使能", "status": "ok", "message": enable},
        {"name": "急停", "status": "configured", "message": "等待真实安全链路接入"},
        {"name": "报警", "status": "configured", "message": "等待真实控制器报警接入"},
        {"name": "速度倍率", "status": "ok", "message": speed},
    ]


def _profile_status(config: ConsoleConfig, filename: str) -> dict[str, Any]:
    path = config.agent_root / "open" / "profiles" / filename
    return {
        "name": filename,
        "status": "ok" if path.exists() else "missing",
        "message": str(path),
    }


def _profile_file_status(config: ConsoleConfig) -> list[dict[str, Any]]:
    names = [
        "usage_profile.yaml",
        "development_profile.yaml",
        "ros2_config.yaml",
        "hardware_io.yaml",
        "safety_limits.yaml",
        "calibration_profile.yaml",
        "foundationpose.yaml",
    ]
    return [_profile_status(config, name) for name in names]


def _run_debug_ros_items(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    kind = _debug_kind(args, {"topic", "service", "action", "node"}, "topic")
    fallback_items = _configured_debug_ros_items(config, kind)
    if config.mock:
        items = _mock_debug_ros_items(kind)
    else:
        env = _console_env(config)
        probe = _probe_command(config, f"ROS {kind}", ["ros2", kind, "list"], env, timeout_s=10.0)
        if probe["status"] != "ok":
            ok = bool(fallback_items)
            return _debug_result(
                "debug-ros-items",
                args,
                ok,
                {"kind": kind, "items": fallback_items, "probe": probe, "source": "configured"},
            )
        items = [line.strip() for line in str(probe.get("message") or "").splitlines() if line.strip()]
        items = _merge_debug_ros_items(items, fallback_items)
    return _debug_result("debug-ros-items", args, True, {"kind": kind, "items": items})


def _merge_debug_ros_items(primary: Sequence[str], fallback: Sequence[str]) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for item in [*primary, *fallback]:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        items.append(value)
        seen.add(value)
    return items


def _configured_debug_ros_items(config: ConsoleConfig, kind: str) -> list[str]:
    paths = [
        config.agent_root / "open" / "profiles" / "ros2_config.yaml",
        config.agent_root / "open" / "profiles" / "hardware_io.yaml",
        config.agent_root / "open" / "profiles" / "calibration_profile.yaml",
    ]
    items: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        item = value.strip()
        if not item:
            return
        if kind == "node" and not item.startswith("/"):
            item = f"/{item}"
        if item not in seen:
            items.append(item)
            seen.add(item)

    def maybe_add(path: tuple[str, ...], value: Any) -> None:
        if not isinstance(value, str):
            return
        leaf = path[-1].lower() if path else ""
        dotted = ".".join(part.lower() for part in path)
        text = value.strip()
        if not text:
            return
        if kind == "topic" and ("topic" in leaf or "topics" in dotted) and text.startswith("/"):
            add(text)
        elif kind == "service" and "service" in dotted and text.startswith("/"):
            add(text)
        elif kind == "action" and "action" in dotted and text.startswith("/"):
            add(text)
        elif kind == "node" and ("node" in dotted and leaf in {"name", "node_name"}):
            add(text)

    def walk(node: Any, path: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, (*path, str(key)))
        elif isinstance(node, list):
            for value in node:
                walk(value, path)
        else:
            maybe_add(path, node)

    for path in paths:
        if not path.exists():
            continue
        try:
            walk(load_config_file(path))
        except Exception:
            continue
    return items


def _mock_debug_ros_items(kind: str) -> list[str]:
    return {
        "topic": ["/joint_states", "/camera/color/image_raw", "/scan"],
        "service": ["/openarm_drag_teach/status", "/foundationpose/health"],
        "action": ["/move_action", "/navigate_to_pose"],
        "node": ["/robot_agent", "/foundationpose", "/controller_manager"],
    }.get(kind, [])


def _debug_interface_items(kind: str, config: ConsoleConfig | None = None) -> list[dict[str, Any]]:
    if kind == "perception" and config is not None:
        return _configured_perception_items(config)
    if kind == "hardware" and config is not None:
        return _configured_hardware_io_items(config)
    return {
        "agent": [
            {"id": "instruction", "label": "/robot_agent/instruction"},
            {"id": "result", "label": "/robot_agent/result"},
            {"id": "world_state", "label": "world state"},
        ],
        "perception": _mock_perception_items(),
        "http": [
            {"id": "foundationpose_health", "label": "FoundationPose /health"},
            {"id": "foundationpose_estimate", "label": "FoundationPose /estimate"},
        ],
        "motion": [
            {"id": "moveit", "label": "MoveIt"},
            {"id": "joint_states", "label": "/joint_states"},
            {"id": "controllers", "label": "controller manager"},
            {"id": "slide", "label": "linear slide"},
            {"id": "base", "label": "mobile base"},
        ],
        "hardware": _mock_hardware_io_items(),
    }.get(kind, [])


def _run_debug_interface_items(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    kind = _debug_interface_kind(args)
    return _debug_result("debug-interface-items", args, True, {"kind": kind, "items": _debug_interface_items(kind, config)})


def _run_debug_interface(config: ConsoleConfig, name: str, args: dict[str, Any]) -> dict[str, Any]:
    env = _console_env(config)
    py = sys.executable
    if name == "debug-interface-teach":
        prefix = str(args.get("servicePrefix") or "/openarm_drag_teach").strip()
        checks = [_probe_command(config, "示教器", [py, "-m", "core.gui.teach_wizard", "recorder", "status", "--json", "--service-prefix", prefix], env, timeout_s=12.0)]
        return _debug_result(name, args, checks[0]["status"] == "ok", {"interfaces": checks, "diagnostics": _diagnostic_suggestions("teach")})
    kind = name.removeprefix("debug-interface-")
    if kind not in {"agent", "perception", "http", "motion", "hardware"}:
        raise ValueError("invalid debug interface")
    item = _debug_item(args)
    checks = _interface_checks(config, env, kind, item)
    ok = all(check.get("status") in {"ok", "configured"} for check in checks)
    return _debug_result(name, args, ok, {"kind": kind, "item": item, "interfaces": checks, "diagnostics": _diagnostic_suggestions(kind, item)})


def _run_debug_perception_tf_frames(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    configured_frames = _configured_tf_frames(config)
    runtime_frames: list[str] = []
    probe: dict[str, Any] = {
        "name": "TF frames",
        "status": "skipped" if config.mock else "not_run",
        "message": "mock mode uses configured frames" if config.mock else "runtime TF query was not run",
    }
    if not config.mock:
        probe, runtime_frames = _runtime_tf_frames(config)
    frames = _merge_debug_ros_items(runtime_frames, configured_frames)
    source = "runtime+configured" if runtime_frames else "configured"
    return _debug_result(
        "debug-perception-tf-frames",
        args,
        bool(frames),
        {
            "frames": frames,
            "source": source,
            "probe": probe,
            "diagnostics": [
                "刷新会先尝试读取当前 ROS TF 树；失败时使用配置文件中的 frame 候选项。",
                "下拉菜单只是候选项，仍可手动输入运行时临时 frame。",
            ],
        },
    )


def _run_debug_perception_tf_tree(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    frame_result = _run_debug_perception_tf_frames(config, args)
    frame_data = frame_result.get("data") if isinstance(frame_result.get("data"), dict) else {}
    configured = _configured_tf_tree(config)
    frames = _merge_debug_ros_items(frame_data.get("frames") or [], configured["frames"])
    return _debug_result(
        "debug-perception-tf-tree",
        args,
        bool(frames),
        {
            "frames": frames,
            "edges": configured["edges"],
            "probe": frame_data.get("probe"),
            "source": frame_data.get("source"),
            "diagnostics": [
                "TF 树用于检查 base、camera、lidar、tool 等坐标系是否连通。",
                "edges 来自配置文件 parent/child/frame 字段；真机运行时可结合刷新 Frame 的 ROS TF 结果排查断链。",
            ],
        },
    )


def _configured_tf_tree(config: ConsoleConfig) -> dict[str, list[dict[str, str]] | list[str]]:
    paths = [
        config.agent_root / "open" / "profiles" / "ros2_config.yaml",
        config.agent_root / "open" / "profiles" / "calibration_profile.yaml",
        config.agent_root / "open" / "profiles" / "foundationpose.yaml",
        config.agent_root / "open" / "profiles" / "usage_profile.yaml",
    ]
    frames: list[str] = []
    seen_frames: set[str] = set()
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_frame(value: Any) -> str:
        frame = str(value or "").strip()
        if not frame or frame.startswith("/"):
            return ""
        if frame not in seen_frames:
            frames.append(frame)
            seen_frames.add(frame)
        return frame

    def add_edge(parent: Any, child: Any, source: str) -> None:
        parent_frame = add_frame(parent)
        child_frame = add_frame(child)
        if not parent_frame or not child_frame or parent_frame == child_frame:
            return
        key = (parent_frame, child_frame, source)
        if key in seen_edges:
            return
        edges.append({"parent": parent_frame, "child": child_frame, "source": source})
        seen_edges.add(key)

    def walk(node: Any, source: str) -> None:
        if isinstance(node, dict):
            add_edge(node.get("parent_frame"), node.get("child_frame"), source)
            add_edge(node.get("parent_frame"), node.get("frame_id"), source)
            add_edge(node.get("base_frame"), node.get("tool_frame"), source)
            add_edge(node.get("odom_frame"), node.get("base_frame"), source)
            add_edge(node.get("camera_frame"), node.get("camera_optical_frame") or node.get("optical_frame"), source)
            for value in node.values():
                walk(value, source)
        elif isinstance(node, list):
            for value in node:
                walk(value, source)

    for path in paths:
        if not path.exists():
            continue
        try:
            walk(load_config_file(path), path.name)
        except Exception:
            continue
    for frame in _configured_tf_frames(config):
        add_frame(frame)
    return {"frames": frames, "edges": edges}


def _run_debug_perception_visual(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    item_id = _debug_kind(args, set(PERCEPTION_VISUAL_TYPES), "camera_rgb", key="item")
    items = _configured_perception_items(config)
    if config.mock and not any(item.get("id") == item_id for item in items):
        items = _mock_perception_items()
    entry = next((item for item in items if item.get("id") == item_id), None)
    if entry is None:
        return _debug_result(
            "debug-perception-visual",
            args,
            False,
            {
                "visualization": {"item": item_id, "status": "missing", "message": "该感知数据源未在 ros2_config.yaml 中配置"},
                "diagnostics": ["先在接口页面确认对应相机/激光雷达 topic 已配置，再查看感知预览。"],
            },
        )
    env = _console_env(config)
    if config.mock:
        check = {"name": entry["label"], "status": "mock", "message": "mock mode: preview metadata only"}
    else:
        check = _perception_interface_status(config, env, entry)
    visual_meta = perception_visual_type(item_id)
    return _debug_result(
        "debug-perception-visual",
        args,
        check.get("status") in {"ok", "configured", "mock"},
        {
            "visualization": {
                "item": item_id,
                "label": entry["label"],
                "type": visual_meta["type"],
                "topic": entry.get("topic"),
                "frame_id": entry.get("frame") or entry.get("message"),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "frequency_hz": None,
                "latency_ms": None,
                "status": check.get("status"),
                "message": check.get("message"),
            },
            "interfaces": [check],
            "diagnostics": [
                "当前入口用于快速确认图像/Scan/点云数据源是否可读，并在右侧终端显示预览元数据。",
                visual_meta["diagnostic"],
                "接入前端图像/点云渲染后，该入口可直接显示 RGB、深度图、Scan 或点云画面。",
            ],
        },
    )


def _runtime_tf_frames(config: ConsoleConfig) -> tuple[dict[str, Any], list[str]]:
    env = _console_env(config)
    try:
        with tempfile.TemporaryDirectory(prefix="robot_gui_tf_") as tmp:
            completed = subprocess.run(
                ["ros2", "run", "tf2_tools", "view_frames"],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            texts = [(completed.stdout or ""), (completed.stderr or "")]
            for path in Path(tmp).glob("frames*"):
                if path.is_file() and path.suffix.lower() in {"", ".yaml", ".yml", ".dot", ".gv"}:
                    try:
                        texts.append(path.read_text(encoding="utf-8", errors="replace"))
                    except OSError:
                        continue
            text = "\n".join(texts)
            probe = {
                "name": "TF frames",
                "status": "ok" if completed.returncode == 0 else "error",
                "message": _tail_text(text.strip(), 1200) if text.strip() else ("ok" if completed.returncode == 0 else "command failed"),
                "returncode": completed.returncode,
            }
            return probe, _parse_tf_frame_names(text)
    except FileNotFoundError:
        return {"name": "TF frames", "status": "missing", "message": "ros2 not found"}, []
    except subprocess.TimeoutExpired:
        return {"name": "TF frames", "status": "timeout", "message": "timed out after 8s"}, []


def _parse_tf_frame_names(text: str) -> list[str]:
    frames: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        frame = value.strip().strip("'\"")
        if not frame or frame in seen:
            return
        if frame.lower() in {"parent", "broadcaster", "rate", "buffer_length", "most_recent_transform", "oldest_transform"}:
            return
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]*", frame):
            return
        frames.append(frame)
        seen.add(frame)

    for match in re.finditer(r"(?m)^([A-Za-z0-9][A-Za-z0-9_./-]*):\s*$", text):
        add(match.group(1))
    for match in re.finditer(r"(?m)^\s*parent:\s*['\"]?([^'\"\s]+)", text):
        add(match.group(1))
    for match in re.finditer(r'"([^"]+)"\s*->\s*"([^"]+)"', text):
        add(match.group(1))
        add(match.group(2))
    return frames


def _configured_tf_frames(config: ConsoleConfig) -> list[str]:
    paths = [
        config.agent_root / "open" / "profiles" / "ros2_config.yaml",
        config.agent_root / "open" / "profiles" / "calibration_profile.yaml",
        config.agent_root / "open" / "profiles" / "foundationpose.yaml",
        config.agent_root / "open" / "profiles" / "usage_profile.yaml",
    ]
    frames: list[str] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        if not isinstance(value, str):
            return
        frame = value.strip()
        if not frame or frame.startswith("/") or frame in seen:
            return
        frames.append(frame)
        seen.add(frame)

    def maybe_add(path: tuple[str, ...], value: Any) -> None:
        leaf = path[-1].lower() if path else ""
        dotted = ".".join(part.lower() for part in path)
        if (
            "frame" in leaf
            or leaf in {"parent_frame", "child_frame", "base_frame", "tool_frame", "optical_frame", "frame_id"}
            or dotted.endswith(".static_transforms.parent_frame")
            or dotted.endswith(".static_transforms.child_frame")
        ):
            add(value)

    def walk(node: Any, path: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, (*path, str(key)))
        elif isinstance(node, list):
            for value in node:
                walk(value, path)
        else:
            maybe_add(path, node)

    for path in paths:
        if not path.exists():
            continue
        try:
            walk(load_config_file(path))
        except Exception:
            continue
    return frames


def _run_debug_perception_tf(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    source = _required(args, "source")
    target = _required(args, "target")
    if source == target:
        raise ValueError("source and target frame must be different")
    env = _console_env(config)
    check = _probe_command(
        config,
        f"{source} -> {target}",
        ["ros2", "run", "tf2_ros", "tf2_echo", source, target],
        env,
        timeout_s=5.0,
    )
    ok = check.get("status") == "ok"
    return _debug_result(
        "debug-perception-tf",
        args,
        ok,
        {
            "tf": check,
            "source": source,
            "target": target,
            "diagnostics": [
                "若查询超时，先确认 /tf、/tf_static 是否发布。",
                "再检查相机/激光雷达 frame_id 与 ros2_config.yaml 中的配置是否一致。",
            ],
        },
    )


def _diagnostic_suggestions(kind: str, item: str = "__all__") -> list[str]:
    if kind == "perception":
        return [
            "ros2 topic list",
            "ros2 topic echo --once <感知 topic>",
            "ros2 node info /foundationpose",
        ]
    if kind == "hardware":
        return [
            "ros2 topic list",
            "检查 hardware_io.yaml 的 channel/kind/actions 是否和现场接线一致",
            "需要主动驱动时切到“硬件 / 手动控制”并确认现场安全",
        ]
    if kind == "motion":
        return ["ros2 topic echo --once /joint_states", "ros2 control list_controllers", "ros2 node list"]
    if kind == "agent":
        return ["robot-agent --startup-check --json", "robot-agent --preflight --json"]
    if kind == "http":
        return ["curl <服务 endpoint>/health", "检查 foundationpose.yaml 的 endpoint/base_url"]
    if kind == "teach":
        return ["ros2 service list", "检查 /openarm_drag_teach/status 是否存在"]
    return ["根据上方接口名，在右侧调试终端继续查看 topic/service/action/node。"]


def _interface_checks(config: ConsoleConfig, env: dict[str, str], kind: str, item: str) -> list[dict[str, Any]]:
    items = _debug_interface_items(kind, config)
    selected = items if item == "__all__" else [entry for entry in items if entry["id"] == item]
    checks: list[dict[str, Any]] = []
    for entry in selected:
        label = entry["label"]
        if kind == "http" and entry["id"].startswith("foundationpose"):
            checks.append(_foundationpose_http_status(config, label))
        elif kind == "perception":
            checks.append(_perception_interface_status(config, env, entry))
        elif kind in {"agent", "perception", "motion", "hardware"}:
            checks.append(_probe_command(config, label, ["ros2", "topic", "list"], env, timeout_s=8.0))
        else:
            checks.append({"name": label, "status": "configured", "message": "configured"})
    return checks


def _foundationpose_http_status(config: ConsoleConfig, name: str) -> dict[str, Any]:
    profile_path = config.agent_root / "open" / "profiles" / "foundationpose.yaml"
    try:
        profile = load_config_file(profile_path)
        if not isinstance(profile, dict):
            raise ValueError("foundationpose profile must be an object")
        foundationpose = profile.get("foundationpose")
        if not isinstance(foundationpose, dict):
            raise ValueError("foundationpose section is missing")
        service = foundationpose.get("service")
        if not isinstance(service, dict):
            raise ValueError("foundationpose.service section is missing")
        endpoint = str(service.get("base_url") or "").rstrip("/")
        if not endpoint:
            raise ValueError("foundationpose.service.base_url is empty")
        estimate_path = str(service.get("estimate_endpoint") or "/estimate")
        if not estimate_path.startswith("/"):
            estimate_path = "/" + estimate_path
        timeout_s = min(
            _bounded_debug_number(
                service.get("timeout_s", 4.0),
                "foundationpose.service.timeout_s",
                low=0.1,
                high=120.0,
            ),
            4.0,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return {"name": name, "status": "error", "message": str(exc)}
    try:
        with urlopen(endpoint + "/health", timeout=timeout_s) as response:
            text = response.read(1000).decode("utf-8", errors="replace")
        target = endpoint + ("/health" if "health" in name.lower() else estimate_path)
        return {
            "name": name,
            "status": "ok",
            "message": f"{target}；health={text or 'ok'}",
        }
    except URLError as exc:
        return {"name": name, "status": "error", "message": str(exc)}


def _configured_perception_items(config: ConsoleConfig) -> list[dict[str, Any]]:
    profile = _load_ros2_profile(config)
    camera = profile.get("camera", {}) if isinstance(profile.get("camera"), dict) else {}
    lidar = profile.get("lidar", {}) if isinstance(profile.get("lidar"), dict) else {}
    items: list[dict[str, Any]] = [
        {
            "id": "camera_config",
            "label": "深度相机 - 配置",
            "probe": "config",
            "message": _config_message(camera),
        },
    ]
    _append_topic_item(items, "camera_rgb", "深度相机 - RGB图像", camera.get("rgb_topic"))
    _append_topic_item(items, "camera_depth", "深度相机 - 深度图像", camera.get("depth_topic"))
    _append_topic_item(items, "camera_intrinsics", "深度相机 - 内参", camera.get("camera_info_topic"))
    items.append(
        {
            "id": "lidar_config",
            "label": "激光雷达 - 配置",
            "probe": "config",
            "message": _config_message(lidar),
        }
    )
    _append_topic_item(items, "lidar_scan", "激光雷达 - Scan", lidar.get("scan_topic"))
    _append_topic_item(items, "lidar_points", "激光雷达 - 点云", lidar.get("point_cloud_topic"))
    frame = str(lidar.get("frame") or lidar.get("frame_id") or "").strip()
    if frame:
        items.append({"id": "lidar_frame", "label": "激光雷达 - Frame", "probe": "config", "message": frame})
    return items


def _mock_perception_items() -> list[dict[str, Any]]:
    return [
        {"id": "camera_config", "label": "深度相机 - 配置", "probe": "config", "message": "enabled=false"},
        {"id": "camera_rgb", "label": "深度相机 - RGB图像", "probe": "topic_once", "topic": "/camera/color/image_raw"},
        {"id": "camera_depth", "label": "深度相机 - 深度图像", "probe": "topic_once", "topic": "/camera/aligned_depth_to_color/image_raw"},
        {"id": "camera_intrinsics", "label": "深度相机 - 内参", "probe": "topic_once", "topic": "/camera/color/camera_info"},
        {"id": "lidar_config", "label": "激光雷达 - 配置", "probe": "config", "message": "enabled=false"},
        {"id": "lidar_scan", "label": "激光雷达 - Scan", "probe": "topic_once", "topic": "/scan"},
        {"id": "lidar_points", "label": "激光雷达 - 点云", "probe": "topic_once", "topic": "/points"},
        {"id": "lidar_frame", "label": "激光雷达 - Frame", "probe": "config", "message": "laser_frame"},
    ]


def _load_ros2_profile(config: ConsoleConfig) -> dict[str, Any]:
    try:
        profile = load_config_file(config.agent_root / "open" / "profiles" / "ros2_config.yaml")
    except Exception:
        return {}
    return profile if isinstance(profile, dict) else {}


def _config_message(section: dict[str, Any]) -> str:
    return json.dumps(section, ensure_ascii=False, indent=2) if section else "not configured"


def _append_topic_item(items: list[dict[str, Any]], item_id: str, label: str, topic: Any) -> None:
    value = str(topic or "").strip()
    if value:
        items.append({"id": item_id, "label": label, "probe": "topic_once", "topic": value})


def _perception_interface_status(config: ConsoleConfig, env: dict[str, str], entry: dict[str, Any]) -> dict[str, Any]:
    if entry.get("probe") == "topic_once":
        topic = str(entry.get("topic") or "").strip()
        if not topic:
            return {"name": entry["label"], "status": "missing", "message": "topic is not configured"}
        return _probe_command(config, entry["label"], ["ros2", "topic", "echo", "--once", topic], env, timeout_s=8.0)
    return {"name": entry["label"], "status": "configured", "message": str(entry.get("message") or "configured")}


def _configured_hardware_io_items(config: ConsoleConfig) -> list[dict[str, Any]]:
    items = list(_hardware_io_item_map(config).values())
    return [_public_hardware_io_item(item) for item in items]


def _mock_hardware_io_items() -> list[dict[str, Any]]:
    return [
        {
            "id": "pump",
            "label": "泵 · DO2",
            "kind": "pump",
            "channel": 2,
            "actions": _hardware_action_specs("pump", {"on_value": 1, "off_value": 0}),
        },
        {
            "id": "valve",
            "label": "阀 · DO3",
            "kind": "valve",
            "channel": 3,
            "actions": _hardware_action_specs("valve", {"open_value": 1, "close_value": 0}),
        },
    ]


def _hardware_io_item_map(config: ConsoleConfig) -> dict[str, dict[str, Any]]:
    profile_path = config.agent_root / "open" / "profiles" / "hardware_io.yaml"
    try:
        profile = load_config_file(profile_path)
    except Exception:
        return {}
    channels = profile.get("channels") if isinstance(profile, dict) else None
    if not isinstance(channels, dict):
        return {}
    items: dict[str, dict[str, Any]] = {}
    for raw_name, raw in channels.items():
        if not isinstance(raw, dict):
            continue
        try:
            channel = int(raw.get("channel"))
        except (TypeError, ValueError):
            continue
        channel_id = _safe_hardware_id(str(raw.get("id") or raw_name))
        if not channel_id:
            continue
        kind = _hardware_kind(channel_id, raw)
        actions = _hardware_action_specs(kind, raw)
        if not actions:
            continue
        label = str(raw.get("label") or "").strip() or _hardware_channel_label(channel_id, kind, channel)
        items[channel_id] = {
            "id": channel_id,
            "label": label,
            "kind": kind,
            "channel": channel,
            "actions": actions,
            "raw": raw,
            "digital_io": profile.get("digital_io", {}) if isinstance(profile.get("digital_io"), dict) else {},
        }
    return items


def _safe_hardware_id(value: str) -> str:
    item = value.strip()
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:-]*", item):
        return item
    return re.sub(r"[^A-Za-z0-9_:-]+", "_", item).strip("_")


def _hardware_kind(channel_id: str, raw: dict[str, Any]) -> str:
    declared = str(raw.get("kind") or raw.get("type") or "").strip()
    if declared:
        return declared
    text = channel_id.lower()
    if "pump" in text or "泵" in text:
        return "pump"
    if "valve" in text or "阀" in text:
        return "valve"
    if "gripper" in text or "夹爪" in text:
        return "gripper"
    if "on_value" in raw or "off_value" in raw:
        return "io"
    if "open_value" in raw or "close_value" in raw:
        return "valve"
    return "io"


def _hardware_kind_label(kind: str) -> str:
    return {
        "pump": "泵",
        "valve": "阀",
        "gripper": "夹爪",
        "io": "IO",
    }.get(kind, kind)


def _hardware_channel_label(channel_id: str, kind: str, channel: int) -> str:
    kind_label = _hardware_kind_label(kind)
    if channel_id == kind:
        return f"{kind_label} · DO{channel}"
    return f"{kind_label} · {channel_id} · DO{channel}"


def _hardware_action_specs(kind: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if "on_value" in raw and "off_value" in raw:
        on_label = "启动泵" if kind == "pump" else "置为 ON"
        off_label = "停止泵" if kind == "pump" else "置为 OFF"
        pulse_label = "泵点动 300ms" if kind == "pump" else "点动 300ms"
        specs.extend(
            [
                {"value": "on", "label": on_label},
                {"value": "off", "label": off_label},
                {"value": "pulse_on", "label": pulse_label},
            ]
        )
    if "open_value" in raw and "close_value" in raw:
        if kind == "gripper":
            specs.extend(
                [
                    {"value": "open", "label": "张开夹爪"},
                    {"value": "close", "label": "闭合夹爪"},
                ]
            )
        else:
            open_label = "打开阀" if kind == "valve" else "打开"
            close_label = "关闭阀" if kind == "valve" else "关闭"
            pulse_label = "阀点动 300ms" if kind == "valve" else "点动 300ms"
            specs.extend(
                [
                    {"value": "open", "label": open_label},
                    {"value": "close", "label": close_label},
                    {"value": "pulse_open", "label": pulse_label},
                ]
            )
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for spec in specs:
        value = str(spec.get("value") or "").strip()
        if value and value not in seen:
            deduped.append(spec)
            seen.add(value)
    return deduped


def _public_hardware_io_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "label": item["label"],
        "kind": item["kind"],
        "channel": item["channel"],
        "actions": item["actions"],
    }


def _hardware_action_values(item: dict[str, Any], action: str) -> tuple[Any, Any | None]:
    raw = item["raw"]
    if action == "on" and "on_value" in raw:
        return raw["on_value"], None
    if action == "off" and "off_value" in raw:
        return raw["off_value"], None
    if action == "pulse_on" and "on_value" in raw and "off_value" in raw:
        return raw["on_value"], raw["off_value"]
    if action == "open" and "open_value" in raw:
        return raw["open_value"], None
    if action == "close" and "close_value" in raw:
        return raw["close_value"], None
    if action == "pulse_open" and "open_value" in raw and "close_value" in raw:
        return raw["open_value"], raw["close_value"]
    raise ValueError("invalid hardware action for selected channel")


def _run_debug_hardware_control(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    target = _required(args, "target")
    action = _required(args, "action")
    items = _hardware_io_item_map(config)
    item = items.get(target)
    if item is None:
        raise ValueError("unknown hardware IO channel")
    action_values = {str(spec.get("value")) for spec in item["actions"]}
    if action not in action_values:
        raise ValueError("invalid hardware IO action")
    active_value, restore_value = _hardware_action_values(item, action)
    pulse_ms = _positive_int(args.get("pulseMs"), 300, maximum=5000)
    env = _console_env(config)
    writes = [_publish_digital_io(config, env, item, active_value)]
    if restore_value is not None:
        time.sleep(pulse_ms / 1000.0)
        writes.append(_publish_digital_io(config, env, item, restore_value))
    ok = all(write.get("status") == "ok" for write in writes)
    return _debug_result(
        "debug-tool-hardware",
        args,
        ok,
        {
            "tool": "hardware_io",
            "target": _public_hardware_io_item(item),
            "action": action,
            "writes": writes,
            "pulse_ms": pulse_ms if restore_value is not None else None,
        },
    )


def _debug_points_path(config: ConsoleConfig) -> Path:
    return config.data_root / "debug_points.json"


def _load_debug_points(config: ConsoleConfig) -> list[dict[str, Any]]:
    path = _debug_points_path(config)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    points = payload.get("points") if isinstance(payload, dict) else payload
    if not isinstance(points, list):
        return []
    return [point for point in points if isinstance(point, dict)]


def _save_debug_points(config: ConsoleConfig, points: list[dict[str, Any]]) -> None:
    path = _debug_points_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"points": points}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run_debug_point_refresh(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    return _debug_result("debug-tool-point-refresh", args, True, {"points": _load_debug_points(config)})


def _run_debug_point_save(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    name = _required(args, "name")
    arm = _debug_kind(args, {"right", "left"}, "right", key="arm")
    state_result = _run_robot_debug_command(
        config, {"operation": "state", "arm": arm}, timeout_s=8.0
    )
    if state_result.get("ok") is not True:
        raise RuntimeError(str(state_result.get("message") or "读取机械臂状态失败"))
    state = state_result.get("state")
    if not isinstance(state, dict):
        raise RuntimeError("机器人状态接口返回了无效数据")
    points = [point for point in _load_debug_points(config) if point.get("name") != name]
    point = {
        "name": name,
        "arm": arm,
        "source": "robot_agent_live_state",
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pose": state.get("pose"),
        "joint_names": state.get("joint_names"),
        "joint_positions": state.get("joint_positions"),
        "gripper_joint": state.get("gripper_joint"),
        "gripper_position": state.get("gripper_position"),
    }
    points.append(point)
    _save_debug_points(config, points)
    return _debug_result(
        "debug-tool-point-save",
        args,
        True,
        {
            "point": point,
            "points": points,
            "diagnostics": ["已同时保存当前 TCP、七轴关节和夹爪位置。"],
        },
    )


def _run_debug_io_monitor(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    hardware_items = _configured_hardware_io_items(config) or (_mock_hardware_io_items() if config.mock else [])
    channel_counts: dict[int, int] = {}
    for item in hardware_items:
        channel_counts[int(item["channel"])] = channel_counts.get(int(item["channel"]), 0) + 1
    items = [
        {
            "id": item["id"],
            "label": item["label"],
            "channel": item["channel"],
            "state": "DUPLICATE" if channel_counts.get(int(item["channel"]), 0) > 1 else "CONFIGURED",
            "source": "hardware_io.yaml",
            "actions": item.get("actions") or [],
            "direction": "DO",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for item in hardware_items
    ]
    duplicates = sorted(channel for channel, count in channel_counts.items() if count > 1)
    return _debug_result(
        "debug-tool-io-monitor",
        args,
        not duplicates,
        {
            "io": items,
            "duplicates": duplicates,
            "diagnostics": [
                "当前读取 IO 配置；接入 DI/DO 状态 topic 后显示实时电平。",
                "发现重复 DO 通道，请检查 hardware_io.yaml。" if duplicates else "未发现重复 DO 通道。",
            ],
        },
    )


def _run_debug_io_history(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    lines = _positive_int(args.get("lines"), 50, maximum=200)
    entries = [
        entry
        for entry in _read_command_history(config, lines)
        if str(entry.get("command") or "") in {"debug-tool-io-monitor", "debug-tool-hardware"}
    ]
    return _debug_result(
        "debug-tool-io-history",
        args,
        True,
        {
            "history": entries[-20:],
            "history_path": str(_command_history_path(config)),
            "diagnostics": ["这里显示最近 I/O 刷新和手动控制记录，用于回看刚才操作了哪一路 DO、执行了什么动作。"],
        },
    )


def _run_debug_report_generate(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_dir = config.data_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"debug_report_{timestamp}.json"
    live = _run_debug_live_overview(config, {})["data"]
    frames = _run_debug_perception_tf_frames(config, {})["data"]
    tf_tree = _run_debug_perception_tf_tree(config, {})["data"]
    io = _run_debug_io_monitor(config, {})["data"]
    history = _read_command_history(config, 50)
    classified_history = [{**entry, "classification": classify_debug_issue(entry)} for entry in history if not entry.get("ok")]
    abnormal = [
        item
        for group in [live.get("overview", []), io.get("io", [])]
        for item in group
        if str(item.get("status") or "").lower() not in {"ok", "configured", "mock"}
    ]
    report = {
        "session_id": timestamp,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": {"mock": config.mock, "allow_real": config.allow_real},
        "profiles": _profile_file_status(config),
        "overview": live.get("overview", []),
        "perception": {
            "interfaces": _debug_interface_items("perception", config),
            "frames": frames.get("frames", []),
            "tf_edges": tf_tree.get("edges", []),
        },
        "hardware": {
            "io": io.get("io", []),
            "channels": _configured_hardware_io_items(config),
        },
        "motion": {
            "points": _debug_points_for_display(config),
        },
        "abnormal_count": len(abnormal),
        "abnormal_items": abnormal,
        "classified_failures": classified_history,
        "history_tail": history,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    session_snapshot = write_session_snapshot(
        config.data_root,
        {"kind": "report", "report_path": str(report_path), "report": report},
    )
    return _debug_result(
        "debug-report-generate",
        args,
        True,
        {
            "report_path": str(report_path),
            "session_id": timestamp,
            "session_snapshot": session_snapshot,
            "abnormal_count": len(abnormal),
            "sections": list(report.keys()),
            "diagnostics": ["报告已生成，可用于真机联调后记录配置、接口、Frame、I/O 和最近命令历史。"],
        },
    )


def _run_debug_motion(config: ConsoleConfig, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if not _bool(args, "confirmed"):
        raise ValueError("motion tool requires explicit safety confirmation")
    if not config.allow_real:
        raise ValueError("real robot execution is disabled on this web-console server")
    _require_autonomous_debug_mode()
    arm = _debug_kind(args, {"right", "left"}, "right", key="arm")
    velocity_scaling = _bounded_debug_number(
        args.get("speed", 10.0), "speed", low=1.0, high=30.0
    ) / 100.0
    if name == "debug-tool-point-move":
        point_name = _required(args, "point")
        point = next(
            (
                item
                for item in _load_debug_points(config)
                if item.get("name") == point_name and item.get("arm") == arm
            ),
            None,
        )
        if point is None:
            raise ValueError(f"未找到 {arm} 臂点位 {point_name!r}")
        positions = _debug_joint_positions(point.get("joint_positions"))
        goal = {
            "action": "move_joints",
            "joint_positions": positions,
            "metadata": {
                "arm_side": arm,
                "velocity_scaling": velocity_scaling,
                "source": "web_console_saved_point",
                "point": point_name,
            },
        }
        result = _run_robot_debug_command(
            config, {"operation": "motion", "goal": goal}
        )
        return _debug_result(
            name,
            args,
            result.get("ok") is True,
            {"point_move": {**point, "result": result}},
        )

    mode = _debug_kind(args, {"joint", "cartesian"}, "joint", key="mode")
    axis = _required(args, "axis")
    state_result = _run_robot_debug_command(
        config, {"operation": "state", "arm": arm}, timeout_s=8.0
    )
    if state_result.get("ok") is not True:
        raise RuntimeError(str(state_result.get("message") or "读取机械臂状态失败"))
    state = state_result.get("state")
    if not isinstance(state, dict):
        raise RuntimeError("机器人状态接口返回了无效数据")
    step = _bounded_debug_number(
        args.get("step"),
        "step",
        low=0.1,
        high=10.0 if mode == "joint" else 100.0,
    )
    goal = _debug_jog_goal(
        arm=arm,
        mode=mode,
        axis=axis,
        step=step,
        velocity_scaling=velocity_scaling,
        state=state,
    )
    result = _run_robot_debug_command(
        config, {"operation": "motion", "goal": goal}
    )
    return _debug_result(
        name,
        args,
        result.get("ok") is True,
        {
            "tool": {
                "name": "jog",
                "arm": arm,
                "mode": mode,
                "axis": axis,
                "step": step,
                "speed_percent": velocity_scaling * 100.0,
                "result": result,
            }
        },
    )


def _debug_jog_goal(
    *,
    arm: str,
    mode: str,
    axis: str,
    step: float,
    velocity_scaling: float,
    state: dict[str, Any],
) -> dict[str, Any]:
    metadata = {
        "arm_side": arm,
        "velocity_scaling": velocity_scaling,
        "source": "web_console_jog",
    }
    direction = 1.0 if axis.endswith("_pos") else -1.0 if axis.endswith("_neg") else 0.0
    if direction == 0.0:
        raise ValueError("axis must end with _pos or _neg")
    axis_name = axis.rsplit("_", 1)[0]
    if mode == "joint":
        match = re.fullmatch(r"j([1-7])", axis_name)
        if match is None:
            raise ValueError("joint jog axis must be j1 through j7")
        positions = _debug_joint_positions(state.get("joint_positions"))
        positions[int(match.group(1)) - 1] += direction * math.radians(step)
        return {
            "action": "move_joints",
            "joint_positions": positions,
            "metadata": metadata,
        }
    if axis_name not in {"x", "y", "z", "roll", "pitch", "yaw"}:
        raise ValueError("cartesian jog axis must be x, y, z, roll, pitch, or yaw")
    raw_pose = state.get("pose")
    if not isinstance(raw_pose, dict):
        raise RuntimeError("机器人状态没有有效 TCP 位姿")
    pose = {
        key: float(raw_pose.get(key, 0.0))
        for key in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    delta = math.radians(step) if axis_name in {"roll", "pitch", "yaw"} else step / 1000.0
    pose[axis_name] += direction * delta
    return {"action": "move_to", "pose": pose, "metadata": metadata}


def _debug_joint_positions(value: Any) -> list[float]:
    if not isinstance(value, list) or len(value) != 7:
        raise ValueError("点位必须包含七个关节位置")
    if any(isinstance(item, bool) for item in value):
        raise ValueError("点位关节位置必须是有限数值")
    try:
        positions = [float(item) for item in value]
    except (TypeError, ValueError):
        raise ValueError("点位关节位置必须是有限数值") from None
    if not all(math.isfinite(item) for item in positions):
        raise ValueError("点位关节位置必须是有限数值")
    return positions


def _bounded_debug_number(
    value: Any, name: str, *, low: float, high: float
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be within [{low}, {high}]")
    return number


def _require_autonomous_debug_mode() -> None:
    from core.system_manager import request_manager

    status = request_manager("status", timeout_s=5.0)
    if status.get("autonomous_ready") is not True:
        raise ValueError("整机尚未进入自主模式，不能发送手动运动命令。")


def _run_robot_debug_command(
    config: ConsoleConfig,
    command: dict[str, Any],
    *,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    from core.execution.agent_topic_client import run_debug_command_via_ros

    node = _load_ros2_profile(config).get("node", {})
    if not isinstance(node, dict):
        node = {}
    return run_debug_command_via_ros(
        command,
        command_topic=str(
            node.get("debug_command_topic", "/robot_agent/debug_command")
        ),
        result_topic=str(
            node.get("debug_result_topic", "/robot_agent/debug_result")
        ),
        timeout_s=timeout_s,
    )


def _publish_digital_io(config: ConsoleConfig, env: dict[str, str], item: dict[str, Any], value: Any) -> dict[str, Any]:
    digital_io = item.get("digital_io") if isinstance(item.get("digital_io"), dict) else {}
    command_encoding = str(digital_io.get("command_encoding") or "channel_value")
    if command_encoding != "channel_value":
        return {
            "name": item["label"],
            "status": "error",
            "message": f"unsupported digital IO command_encoding: {command_encoding}",
        }
    topic_name = str(digital_io.get("topic_name") or "/openarm/digital_outputs")
    message = json.dumps({"data": [int(item["channel"]), int(value)]})
    result = _probe_command(
        config,
        item["label"],
        ["ros2", "topic", "pub", "--once", topic_name, "std_msgs/msg/Int32MultiArray", message],
        env,
        timeout_s=8.0,
    )
    result["channel"] = item["channel"]
    result["value"] = value
    result["topic"] = topic_name
    return result


def _run_debug_tool(config: ConsoleConfig, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "debug-tool-io-monitor":
        return _run_debug_io_monitor(config, args)
    if name == "debug-tool-io-history":
        return _run_debug_io_history(config, args)
    if name == "debug-tool-point-refresh":
        return _run_debug_point_refresh(config, args)
    if name == "debug-tool-point-save":
        return _run_debug_point_save(config, args)
    if name in {"debug-tool-jog", "debug-tool-point-move"}:
        return _run_debug_motion(config, name, args)
    if name == "debug-tool-hardware":
        if not _bool(args, "confirmed"):
            raise ValueError("hardware tool requires explicit safety confirmation")
        if not config.allow_real:
            raise ValueError("real robot execution is disabled on this web-console server")
        return _run_debug_hardware_control(config, args)
    raise ValueError("invalid debug tool")


def _debug_result(command: str, args: dict[str, Any], ok: bool, data: dict[str, Any]) -> dict[str, Any]:
    stdout = json.dumps(data, ensure_ascii=False, indent=2)
    return {
        "ok": ok,
        "message": "debug command completed" if ok else "debug command failed",
        "command": command,
        "args": args,
        "duration_s": 0.0,
        "stdout": stdout,
        "stderr": "",
        "data": data,
    }


def _json_arg(args: dict[str, Any], key: str) -> Any:
    value = args.get(key)
    if value is None or value == "":
        return {}
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{key} must be valid JSON") from exc


def _hardware_extension_plan(args: dict[str, Any]) -> dict[str, Any]:
    name = _required(args, "name")
    hardware_type = _required(args, "hardwareType")
    integration = _required(args, "integration")
    if hardware_type not in HARDWARE_TYPE_FILES:
        raise ValueError("unknown hardware type")
    details = HARDWARE_INTEGRATION_DETAILS.get(integration)
    if details is None:
        raise ValueError("unknown integration")
    connection = _json_arg(args, "connection")
    safety = _json_arg(args, "safety")
    calibration = _json_arg(args, "calibration")
    capability = _json_arg(args, "capability")
    affected_files = sorted(set(HARDWARE_TYPE_FILES[hardware_type]) | set(details.get("files", [])))
    needs_code = integration in {"executor", "provider", "perception_provider"}
    core_required = bool(args.get("newCoreAction"))
    next_steps = [
        "把保存结果中的连接、IO、安全或标定字段写入对应 profile。",
        "到调试模式验证连接、标定和硬件状态。",
    ]
    if needs_code:
        next_steps.insert(1, "按 protocol 实现适配代码，并先运行示例自测。")
    if core_required:
        next_steps.insert(0, "该硬件需要新的 MotionGoal action、action template 或 executor router 分支，需研发团队更新 core。")
    return {
        "name": name,
        "hardware_type": hardware_type,
        "integration": integration,
        "integration_label": details["label"],
        "affected_files": affected_files,
        "connection": connection,
        "safety": safety,
        "calibration": calibration,
        "external_capability": capability,
        "needs_adapter_code": needs_code,
        "core_required": core_required,
        "example": details.get("example"),
        "protocol": details.get("protocol"),
        "notes": details.get("notes", []),
        "next_steps": next_steps,
    }


def _run_hardware_extension_draft(config: ConsoleConfig, args: dict[str, Any]) -> dict[str, Any]:
    plan = _hardware_extension_plan(args)
    draft_dir = config.data_root / "hardware_extensions"
    draft_dir.mkdir(parents=True, exist_ok=True)
    draft_path = draft_dir / f"{_safe_filename(plan['name'])}.json"
    draft = {
        "ok": True,
        "hardware_extension": plan,
        "readme": str(config.agent_root / "open" / "README.md"),
    }
    draft_path.write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draft["draft_path"] = str(draft_path)
    return {
        "ok": True,
        "message": "hardware extension saved",
        "command": "hardware-extension-draft",
        "args": args,
        "duration_s": 0.0,
        "stdout": json.dumps(draft, ensure_ascii=False, indent=2),
        "stderr": "",
        "data": draft,
    }


def _run_hardware_extension_check(args: dict[str, Any], *, mock: bool) -> dict[str, Any]:
    plan = _hardware_extension_plan(args)
    checks = [
        {"name": "硬件名称", "status": "ok", "message": plan["name"]},
        {"name": "硬件类型", "status": "ok", "message": plan["hardware_type"]},
        {"name": "接入方式", "status": "ok", "message": plan["integration_label"]},
    ]
    if plan["connection"]:
        checks.append({"name": "连接信息", "status": "ok", "message": "已填写"})
    else:
        checks.append({"name": "连接信息", "status": "warn", "message": "未填写，保存后仍需补充 topic/service/endpoint/channel 等信息"})
    if plan["safety"]:
        checks.append({"name": "安全限制", "status": "ok", "message": "已填写"})
    else:
        checks.append({"name": "安全限制", "status": "warn", "message": "未填写，真机接入前建议补充速度、范围、力或 workspace 限制"})
    if plan["calibration"]:
        checks.append({"name": "标定信息", "status": "ok", "message": "已填写"})
    elif plan["hardware_type"] in {"camera", "perception", "linear_slide"}:
        checks.append({"name": "标定信息", "status": "warn", "message": "该硬件通常需要 frame 或标定信息"})
    if plan["external_capability"]:
        checks.append({"name": "外部能力", "status": "ok", "message": "已填写"})
    if plan["needs_adapter_code"]:
        checks.append({"name": "适配代码", "status": "warn", "message": "该接入方式通常需要实现 provider/executor/perception 适配代码"})
    if plan["core_required"]:
        checks.append({"name": "底层动作能力", "status": "warn", "message": "已标记需要新增，需研发团队补齐底层 action/template/executor"})
    ok = not any(check["status"] == "error" for check in checks)
    data = {
        "ok": ok,
        "mock": mock,
        "hardware_extension": plan,
        "checks": checks,
        "next_steps": plan["next_steps"],
    }
    return {
        "ok": ok,
        "mock": mock,
        "message": "hardware extension config checked",
        "command": "hardware-extension-check",
        "args": args,
        "duration_s": 0.0,
        "stdout": json.dumps(data, ensure_ascii=False, indent=2),
        "stderr": "",
        "data": data,
    }


def _mock_hardware_extension_draft(args: dict[str, Any]) -> dict[str, Any]:
    plan = _hardware_extension_plan(args)
    data = {
        "ok": True,
        "mock": True,
        "draft_path": f"outputs/web_console/hardware_extensions/{_safe_filename(plan['name'])}.json",
        "hardware_extension": plan,
        "readme": "agent/open/README.md",
    }
    return {
        "ok": True,
        "mock": True,
        "message": "mock hardware extension saved",
        "command": "hardware-extension-draft",
        "args": args,
        "duration_s": 0.0,
        "stdout": json.dumps(data, ensure_ascii=False, indent=2),
        "stderr": "",
        "data": data,
    }


def _hardware_extension_info(agent_root: Path, args: dict[str, Any], *, mock: bool) -> dict[str, Any]:
    item = str(args.get("item") or "").strip()
    spec = HARDWARE_EXTENSION_ITEMS.get(item)
    if spec is None:
        raise ValueError("unknown hardware extension item")
    path = agent_root.joinpath(*spec["path"])
    extension: dict[str, Any] = {
        "item": item,
        "label": spec["label"],
        "path": str(path),
        "purpose": spec["purpose"],
        "readme": str(agent_root / "open" / "README.md"),
    }
    protocol = spec.get("protocol")
    if isinstance(protocol, tuple):
        extension["protocol"] = str(agent_root.joinpath(*protocol))
    if item in {"executor", "provider", "perception"}:
        extension["example_command"] = f"PYTHONPATH=agent python3 {path}"
    data = {"ok": True, "mock": mock, "hardware_extension": extension}
    return {
        "ok": True,
        "mock": mock,
        "message": "hardware extension info",
        "command": "hardware-extension-info",
        "args": args,
        "duration_s": 0.0,
        "stdout": json.dumps(data, ensure_ascii=False, indent=2),
        "stderr": "",
        "data": data,
    }


def _build_command(config: ConsoleConfig, name: str, args: dict[str, Any]) -> CommandSpec:
    py = sys.executable
    if name == "usage-list":
        return CommandSpec([py, "-m", "open.cli", "usage-edit", "list", "--json"])
    if name == "usage-summary":
        return CommandSpec([py, "-m", "open.cli", "--usage-summary", "--json"])
    if name == "usage-show":
        return CommandSpec([py, "-m", "open.cli", "usage-edit", "show", _required(args, "name"), "--json"])
    if name == "usage-delete":
        argv = [py, "-m", "open.cli", "usage-edit", "delete", _required(args, "name"), "--yes", "--json"]
        if _bool(args, "dryRun"):
            argv.insert(-1, "--dry-run")
        return CommandSpec(argv)
    if name == "usage-upsert":
        argv = [py, "-m", "open.cli", "usage-edit", "upsert", _required(args, "name")]
        _extend_repeat(argv, "--role", args.get("roles"))
        _extend_repeat(argv, "--skill", args.get("skills"))
        _append_option(argv, "--mesh-path", args.get("meshPath"))
        _append_option(argv, "--point-cloud-path", args.get("pointCloudPath"))
        _append_option(argv, "--description", args.get("description"))
        metadata = args.get("metadata")
        if isinstance(metadata, dict) and metadata:
            argv.extend(["--metadata-json", json.dumps(metadata, ensure_ascii=False)])
        if _bool(args, "dryRun"):
            argv.append("--dry-run")
        argv.append("--json")
        return CommandSpec(argv)

    if name == "model-check":
        return CommandSpec([py, "-m", "perception.offline_object_modeling", "check"], parse_json=False)
    if name == "model-reconstruct":
        object_name = _required(args, "objectName")
        output_dir = str(args.get("outputDir") or (config.repo_root / "outputs" / "object_modeling" / object_name))
        argv = [
            py,
            "-m",
            "perception.offline_object_modeling",
            "reconstruct",
            "--video",
            _required(args, "video"),
            "--output-dir",
            output_dir,
            "--object-name",
            object_name,
        ]
        for flag, key in [
            ("--overwrite", "overwrite"),
            ("--extract-only", "extractOnly"),
            ("--sparse-only", "sparseOnly"),
            ("--no-gpu", "noGpu"),
            ("--auto-crop-object-area", "autoCropObjectArea"),
        ]:
            if _bool(args, key):
                argv.append(flag)
        _append_option(argv, "--max-frames", args.get("maxFrames"))
        _append_option(argv, "--scale-bbox-size-mm", args.get("scaleBboxSizeMm"))
        _append_option(argv, "--mat-manifest", args.get("matManifest"))
        return CommandSpec(argv, timeout_s=3600.0, parse_json=False)
    if name == "model-install":
        argv = [
            py,
            "-m",
            "perception.offline_object_modeling",
            "install",
            "--model-dir",
            _required(args, "modelDir"),
            "--asset-root",
            str(args.get("assetRoot") or (config.repo_root / "agent" / "assets" / "object_models")),
            "--update-usage-profile",
            str(args.get("usageProfile") or (config.repo_root / "agent" / "open" / "profiles" / "usage_profile.yaml")),
            "--json",
        ]
        _append_option(argv, "--object-name", args.get("objectName"))
        _extend_repeat(argv, "--role", args.get("roles"))
        _extend_repeat(argv, "--skill", args.get("skills"))
        if _bool(args, "overwrite"):
            argv.append("--overwrite")
        return CommandSpec(argv, timeout_s=600.0)

    if name == "agent-run":
        _validate_agent_run_request(config, args)
        real = _bool(args, "real")
        argv = [py, "-m", "core.cli"]
        if real:
            argv.append("--real")
        argv.extend([_required(args, "instruction"), "--json"])
        return CommandSpec(argv, timeout_s=float(args.get("timeoutS") or 900.0))

    if name == "check-profile":
        profile = str(args.get("profile") or "open")
        if profile not in {"open", "usage", "development", "calibration", "all"}:
            raise ValueError("invalid profile")
        if profile in {"calibration", "all"}:
            return CommandSpec([py, "-m", "core.cli", "--profile-check", profile, "--json"], timeout_s=180.0)
        return CommandSpec([py, "-m", "open.tools.validate_profiles", "--profile", profile], timeout_s=180.0)
    if name == "check-startup":
        return CommandSpec([py, "-m", "core.cli", "--startup-check", "--json"], timeout_s=180.0)
    if name == "check-preflight":
        return CommandSpec([py, "-m", "core.cli", "--preflight", "--json"], timeout_s=180.0)
    if name == "check-usage":
        return CommandSpec([py, "-m", "core.cli", "--usage-check", "--json"], timeout_s=180.0)
    if name == "check-calibration":
        return CommandSpec([py, "-m", "core.cli", "--calibration-check", "--json"], timeout_s=180.0)
    if name == "check-smoke":
        return CommandSpec([py, "-m", "open.tools.smoke_test"], timeout_s=120.0)
    if name == "check-run-all":
        argv = [py, "-m", "open.tools.run_checks"]
        if _bool(args, "skipUnitTests"):
            argv.append("--skip-unit-tests")
        return CommandSpec(argv, timeout_s=1800.0, parse_json=False)

    if name == "ros-list":
        kind = str(args.get("kind") or "topic")
        if kind not in {"topic", "service", "action", "node"}:
            raise ValueError("invalid ROS list kind")
        return CommandSpec(["ros2", kind, "list"], timeout_s=30.0, parse_json=False)
    if name == "ros-joint-once":
        return CommandSpec(["ros2", "topic", "echo", "--once", "/joint_states"], timeout_s=30.0, parse_json=False)
    if name == "ros-topic-once":
        return CommandSpec(["ros2", "topic", "echo", "--once", _required(args, "topic")], timeout_s=30.0, parse_json=False)
    if name == "ros-service-type":
        return CommandSpec(["ros2", "service", "type", _required(args, "name")], timeout_s=30.0, parse_json=False)
    if name == "ros-action-info":
        return CommandSpec(["ros2", "action", "info", _required(args, "name")], timeout_s=30.0, parse_json=False)
    if name == "ros-node-info":
        return CommandSpec(["ros2", "node", "info", _required(args, "name")], timeout_s=30.0, parse_json=False)
    if name == "ros-control-list":
        return CommandSpec(["ros2", "control", "list_controllers"], timeout_s=30.0, parse_json=False)

    raise ValueError(f"unknown command: {name}")


def _required(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if value is None or str(value).strip() == "":
        raise ValueError(f"{key} is required")
    return str(value).strip()


def _bool(args: dict[str, Any], key: str) -> bool:
    return bool(args.get(key))


def _append_option(argv: list[str], option: str, value: Any) -> None:
    if value is None or str(value).strip() == "":
        return
    argv.extend([option, str(value).strip()])


def _extend_repeat(argv: list[str], option: str, values: Any) -> None:
    if values is None:
        return
    if isinstance(values, str):
        values = [item.strip() for item in values.split(",")]
    if not isinstance(values, list):
        return
    for value in values:
        if value is None or str(value).strip() == "":
            continue
        argv.extend([option, str(value).strip()])


def _prepend_path(path: Path, current: str | None) -> str:
    value = str(path)
    if not current:
        return value
    parts = current.split(os.pathsep)
    if value in parts:
        return current
    return os.pathsep.join([value, current])


def _safe_filename(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    safe = safe.strip("._")
    return safe or "upload.bin"


if __name__ == "__main__":
    raise SystemExit(main())
