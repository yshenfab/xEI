from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from open.config import normalize_development_profile
from core.gui.web_console import (
    APP_CSS,
    APP_JS,
    ConsoleConfig,
    INDEX_HTML,
    _build_command,
    _debug_jog_goal,
    _foundationpose_http_status,
    _instruction_requires_navigation,
    _options_payload,
    _power_on_self_check,
    _run_console_command,
)


class WebConsoleTest(unittest.TestCase):
    def test_foundationpose_debug_probe_uses_nested_service_config(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, _limit):
                return b'{"ok":true}'

        with TemporaryDirectory() as tmp:
            agent_root = Path(tmp) / "agent"
            profile_dir = agent_root / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            (profile_dir / "foundationpose.yaml").write_text(
                json.dumps(
                    {
                        "foundationpose": {
                            "service": {
                                "base_url": "http://gpu.example:8088",
                                "estimate_endpoint": "/estimate_pose",
                                "timeout_s": 20.0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=Path(tmp),
                agent_root=agent_root,
                data_root=Path(tmp) / "data",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024,
            )
            with patch(
                "core.gui.web_console.urlopen", return_value=Response()
            ) as urlopen_mock:
                result = _foundationpose_http_status(
                    config, "FoundationPose /estimate"
                )

        urlopen_mock.assert_called_once_with(
            "http://gpu.example:8088/health", timeout=4.0
        )
        self.assertEqual(result["status"], "ok")
        self.assertIn("http://gpu.example:8088/estimate_pose", result["message"])

    def test_debug_jog_builds_deterministic_joint_and_cartesian_goals(self):
        state = {
            "joint_positions": [0.0] * 7,
            "pose": {
                "x": 0.4,
                "y": 0.0,
                "z": 0.3,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
        }

        joint = _debug_jog_goal(
            arm="right",
            mode="joint",
            axis="j2_pos",
            step=5.0,
            velocity_scaling=0.1,
            state=state,
        )
        cartesian = _debug_jog_goal(
            arm="left",
            mode="cartesian",
            axis="z_neg",
            step=10.0,
            velocity_scaling=0.2,
            state=state,
        )

        self.assertAlmostEqual(joint["joint_positions"][1], math.radians(5.0))
        self.assertEqual(joint["metadata"]["arm_side"], "right")
        self.assertAlmostEqual(cartesian["pose"]["z"], 0.29)
        self.assertEqual(cartesian["metadata"]["arm_side"], "left")

        for option in ("j7_pos", "y_neg", "roll_pos", "pitch_neg", "yaw_pos"):
            self.assertIn(f'data-debug-tool-option="{option}"', INDEX_HTML)

    def test_run_page_exposes_unified_robot_controls(self):
        self.assertIn("<title>JLI Eureka D1</title>", INDEX_HTML)
        self.assertIn('<span class="brand-primary">JLI</span><span class="brand-secondary">Eureka D1</span>', INDEX_HTML)
        self.assertIn('aria-label="机器人状态"', INDEX_HTML)
        self.assertIn('id="status-machine"', INDEX_HTML)
        self.assertIn('id="status-enabled"', INDEX_HTML)
        self.assertIn('id="status-machine" data-state="loading"', INDEX_HTML)
        self.assertIn('id="status-enabled" data-state="loading"', INDEX_HTML)
        self.assertIn('.top-status[data-state="loading"] .status-dot', APP_CSS)
        self.assertNotIn('id="status-agent"', INDEX_HTML)
        self.assertNotIn('id="status-ros"', INDEX_HTML)
        self.assertNotIn('id="status-real"', INDEX_HTML)
        self.assertNotIn("loadTopStatus", APP_JS)
        self.assertIn("loadHeaderRobotStatus();", APP_JS)
        self.assertIn('body: JSON.stringify({ command: "robot-system-status", args: {} })', APP_JS)
        header_loader = APP_JS[
            APP_JS.index("async function loadHeaderRobotStatus()") : APP_JS.index("function outputTimestamp()")
        ]
        self.assertIn("updateHeaderRobotStatus(payload);", header_loader)
        self.assertIn("updateRobotHardwareStatus(payload);", header_loader)
        self.assertNotIn("updateRobotSystemState(payload);", header_loader)
        self.assertIn('id="robot-system-mode"', INDEX_HTML)
        self.assertIn('data-action="robot-system-status"', INDEX_HTML)
        self.assertIn("<span>刷新状态</span>", INDEX_HTML)
        self.assertIn("待刷新", INDEX_HTML)
        self.assertNotIn("loadRobotSystemState();", APP_JS)
        self.assertNotIn("setInterval(", APP_JS)
        self.assertNotIn('data-action="robot-system-mode-confirm"', INDEX_HTML)
        self.assertNotIn("<span>进入自主控制</span>", INDEX_HTML)
        self.assertNotIn('data-action="robot-system-nav-initialize"', INDEX_HTML)
        self.assertNotIn('id="robot-nav-initial-x"', INDEX_HTML)
        self.assertIn('id="robot-system-confirm"', INDEX_HTML)
        self.assertNotIn('id="robot-system-operator-ready"', INDEX_HTML)
        self.assertIn('id="robot-system-confirm-strip"', INDEX_HTML)
        self.assertIn("进入自主控制前必须勾选", INDEX_HTML)
        self.assertIn("现场安全已确认", INDEX_HTML)
        self.assertIn('confirmStrip?.classList.add("needs-attention")', APP_JS)
        self.assertIn('const modePayload = await run("robot-system-switch"', APP_JS)
        self.assertIn("if (!modePayload?.ok) return modePayload;", APP_JS)
        self.assertIn("正在执行上电自检", APP_JS)
        self.assertIn("上电检查项", APP_JS)

    def test_run_page_follows_two_layer_robot_control_order(self):
        run_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="usage-run-panel"') : INDEX_HTML.index(
                '<section id="user-development"'
            )
        ]
        ordered = [
            'id="robot-status-card"',
            'id="robot-mode-card"',
            'id="robot-autonomous-task-card"',
            'id="robot-autonomous-safety-card"',
            'data-action="agent-run"',
        ]
        positions = [run_panel.index(item) for item in ordered]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('id="robot-system-mode-dropdown"', run_panel)
        self.assertIn('<input id="robot-system-mode" type="hidden" value="autonomous">', run_panel)
        self.assertIn('data-robot-system-mode-option="autonomous"', run_panel)
        self.assertNotIn('data-robot-system-mode-option="teach"', run_panel)
        self.assertNotIn('<select id="robot-system-mode">', run_panel)
        self.assertNotIn('自主控制（MoveIt + Nav2）', run_panel)
        self.assertIn('id="robot-autonomous-workspace"', run_panel)
        self.assertNotIn('id="robot-teach-workspace"', run_panel)
        self.assertIn('aria-label="整机硬件状态"', run_panel)
        self.assertNotIn('id="robot-preflight-module"', run_panel)
        self.assertNotIn('id="task-preflight-state"', run_panel)
        self.assertNotIn('data-action="check-preflight"', run_panel)
        for hardware in (
            "工控机",
            "双机械臂",
            "左右夹爪",
            "移动底盘",
            "深度相机",
            "激光雷达",
            "升降轨",
            "外部数字 IO",
        ):
            self.assertIn(hardware, run_panel)
        self.assertNotIn("D435 相机", run_panel)
        self.assertNotIn("MID-360 雷达", run_panel)
        self.assertIn('function updateRobotHardwareStatus(payload)', APP_JS)
        self.assertIn('function syncRobotModeWorkspace()', APP_JS)
        self.assertIn('function selectRobotSystemMode(_mode, markDirty = true)', APP_JS)

    def test_power_on_self_check_requires_arm_but_not_auxiliary_drivers(self):
        components = {
            name: {"running": True, **({"command_gated": True} if name == "base" else {})}
            for name in (
                "base",
                "lidar",
                "lidar_tf",
                "scan",
                "camera",
                "base_to_body_tf",
                "control_authority",
            )
        }
        report = _power_on_self_check(
            {
                "mode": "disabled",
                "drivers_ready": True,
                "components": components,
                "ros_runtime": {
                    "joint_states_ready": True,
                    "gripper_state_ready": True,
                },
            }
        )
        self.assertTrue(report["ok"])
        self.assertIn("上电自检通过", report["summary"])

        components["camera"]["running"] = False
        degraded = _power_on_self_check(
            {
                "mode": "disabled",
                "drivers_ready": True,
                "components": components,
                "ros_runtime": {
                    "joint_states_ready": True,
                    "gripper_state_ready": True,
                },
            }
        )
        self.assertTrue(degraded["ok"])
        self.assertTrue(degraded["degraded"])
        self.assertIn("深度相机驱动", degraded["summary"])

        components["base"]["running"] = False
        auxiliary_missing = _power_on_self_check(
            {
                "mode": "disabled",
                "drivers_ready": True,
                "components": components,
                "ros_runtime": {
                    "joint_states_ready": True,
                    "gripper_state_ready": True,
                },
            }
        )
        self.assertTrue(auxiliary_missing["ok"])
        self.assertTrue(auxiliary_missing["degraded"])
        self.assertIn("底盘驱动", auxiliary_missing["summary"])

        components["control_authority"]["running"] = False
        failed = _power_on_self_check(
            {
                "mode": "disabled",
                "drivers_ready": False,
                "components": components,
                "ros_runtime": {
                    "joint_states_ready": True,
                    "gripper_state_ready": True,
                },
            }
        )
        self.assertFalse(failed["ok"])
        self.assertIn("OpenArm机器级控制权威", failed["summary"])

    def test_mock_robot_system_command_is_safe_and_reports_mode(self):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            config = ConsoleConfig(
                repo_root=root,
                agent_root=root / "agent",
                data_root=root / "outputs",
                host="127.0.0.1",
                port=8766,
                token=None,
                allow_real=False,
                max_upload_bytes=1024,
                mock=True,
            )
            payload = _run_console_command(
                config,
                {
                    "command": "robot-system-start",
                    "args": {"mode": "autonomous", "confirmed": True, "operatorReady": True},
                },
            )
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"]["mode"], "autonomous")
        self.assertFalse(payload["data"]["grasp_ready"])

    def test_legacy_teach_workspace_and_commands_are_absent(self):
        combined = "\n".join((INDEX_HTML, APP_JS))
        for legacy_marker in (
            "robot-teach-workspace",
            "teach-session-",
            "teach-pose-capture",
            "teach-recorder",
            "teach-apply",
            "payload-identify",
            "teach-mode-",
            "teach-paths",
            "robot-teach",
        ):
            self.assertNotIn(legacy_marker, combined)

    def test_only_navigation_instructions_require_nav2_localization(self):
        self.assertTrue(_instruction_requires_navigation("让底盘导航到实验台"))
        self.assertTrue(_instruction_requires_navigation("move the robot to station B"))
        self.assertFalse(_instruction_requires_navigation("用右臂抓起试管"))

    def test_removed_legacy_teach_commands_are_unknown_in_all_modes(self):
        for mock in (False, True):
            for command in (
                "teach-session-start",
                "teach-recorder",
                "teach-pose-capture",
                "teach-apply",
                "payload-identify",
            ):
                result = _run_console_command(
                    _config(mock=mock), {"command": command, "args": {}}
                )
                self.assertFalse(result["ok"], command)
                self.assertIn("unknown command", result["message"], command)

    def test_object_entry_uses_minimal_fields_and_progressive_supplement(self):
        scene_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="usage-scene-panel"') : INDEX_HTML.index(
                '<section id="usage-run-panel"'
            )
        ]
        self.assertIn('id="object-query-dropdown"', scene_panel)
        self.assertIn('<div class="field-label">名称</div>', scene_panel)
        self.assertIn('<input id="object-query" type="hidden" value="">', scene_panel)
        self.assertIn('class="field-dropdown-button is-placeholder" id="object-query-button"', scene_panel)
        self.assertIn('id="object-query-menu"', scene_panel)
        self.assertNotIn('<label>名称<input id="object-query"', scene_panel)
        self.assertIn('data-action="usage-show"', scene_panel)
        self.assertIn('href="#icon-search"', scene_panel)
        self.assertIn("<span>查询</span>", scene_panel)
        self.assertNotIn('data-run="usage-list"', scene_panel)
        self.assertNotIn(">查看</button>", scene_panel)
        self.assertNotIn(">全部物体</button>", scene_panel)
        self.assertIn('<label>名称<input id="object-name" placeholder="自定义物体名称"></label>', scene_panel)
        self.assertNotIn('<label>物体名<input id="object-query"', scene_panel)
        self.assertNotIn('<label>物体名<input id="object-name"', scene_panel)
        self.assertNotIn('placeholder="handled_beaker_250ml"', scene_panel)
        self.assertNotIn('<input id="object-query" placeholder=', scene_panel)
        self.assertIn('<div class="field-label">物体类型（Roles）</div>', scene_panel)
        self.assertIn('<div class="field-label">适用技能（Skills）</div>', scene_panel)
        self.assertIn('class="field-grid object-entry-taxonomy-grid"', scene_panel)
        taxonomy_grid = scene_panel[
            scene_panel.index('class="field-grid object-entry-taxonomy-grid"') : scene_panel.index(
                '<div id="object-supplement-structured" hidden>'
            )
        ]
        self.assertIn('id="object-roles-menu"', taxonomy_grid)
        self.assertIn('id="object-skills-menu"', taxonomy_grid)
        self.assertIn(".object-entry-taxonomy-grid", APP_CSS)
        self.assertNotIn("<label>描述<textarea", scene_panel)
        self.assertIn('<div id="object-supplement-structured" hidden>', scene_panel)
        self.assertIn('id="object-size-x"', scene_panel)
        self.assertIn('id="object-grasp-strategy"', scene_panel)
        self.assertIn('id="object-capacity-ml"', scene_panel)
        self.assertIn('id="object-closure"', scene_panel)
        self.assertIn('id="object-dispense-mode"', scene_panel)
        self.assertIn('<label id="object-supplement-field" hidden>补充信息<textarea id="object-supplement"', scene_panel)
        self.assertNotIn("<label>Roles</label>", scene_panel)
        self.assertNotIn("<label>Skills</label>", scene_panel)
        self.assertNotIn("<label>Description<textarea", scene_panel)
        self.assertNotIn("object-description", scene_panel)
        self.assertIn("font-size: 14px", APP_CSS)
        self.assertIn("line-height: 20px", APP_CSS)
        self.assertIn("input::placeholder, textarea::placeholder", APP_CSS)
        self.assertIn("font-size: 12px", APP_CSS)
        self.assertIn("objects: []", APP_JS)
        self.assertIn("renderObjectQueryOptions(payload.objects || [])", APP_JS)
        self.assertIn("selectObjectQuery", APP_JS)
        self.assertIn('button.textContent = objectName || "选择"', APP_JS)
        self.assertIn("objectQueryOption", APP_JS)
        self.assertIn('const ALL_OBJECTS_OPTION = "所有物体";', APP_JS)
        self.assertIn('id="object-query-mode" type="hidden" value="single"', scene_panel)
        self.assertIn('if (queryObjectName() === ALL_OBJECTS_OPTION) return run("usage-list");', APP_JS)
        self.assertIn("setDeleteObjectModalVisible(true, objectName)", APP_JS)
        self.assertIn("confirmDeleteObject", APP_JS)
        self.assertNotIn("window.confirm", APP_JS)
        self.assertIn("请选择一个具体物体后再删除。", APP_JS)
        self.assertNotIn('blank.textContent = "选择"', APP_JS)
        self.assertNotIn('blank.dataset[datasetKey] = "";', APP_JS)
        self.assertIn("closeOpenMultiSelects", APP_JS)
        self.assertIn("details.multi-select[open]", APP_JS)
        self.assertIn('上传素材 <span class="file-field-label">（物体图片或视频）</span>', scene_panel)
        self.assertIn('<label class="file-select-button" for="upload-file">选择文件</label>', scene_panel)
        self.assertIn('<input id="upload-file" type="file">', scene_panel)
        self.assertIn('class="small ghost file-clear" id="clear-upload-file" type="button" hidden', scene_panel)
        self.assertIn('href="#icon-x"', scene_panel)
        self.assertIn(".file-control", APP_CSS)
        self.assertIn(".file-control .file-clear[hidden]", APP_CSS)
        self.assertIn("display: none", APP_CSS)
        self.assertIn("updateUploadClearButton", APP_JS)
        self.assertIn("clearUploadFileSelection", APP_JS)
        self.assertIn("const selected = input.files && input.files.length;", APP_JS)
        self.assertIn("button.hidden = !selected;", APP_JS)
        self.assertIn('$("upload-file").addEventListener("change", updateUploadClearButton);', APP_JS)
        self.assertIn('$("clear-upload-file").addEventListener("click", clearUploadFileSelection);', APP_JS)
        self.assertIn("showObjectSupplementPrompt", APP_JS)
        self.assertIn('const field = $("object-supplement-field");', APP_JS)
        self.assertIn('metadata: objectSupplementMetadata()', APP_JS)
        self.assertIn("validateUsageArgs", APP_JS)
        self.assertIn("passiveObjectRoles", APP_JS)
        self.assertIn("metadata.computed_size", APP_JS)
        usage_save_block = APP_JS[
            APP_JS.index('if (action === "usage-save")') : APP_JS.index('if (action === "usage-show")')
        ]
        self.assertNotIn("meshPath", usage_save_block)
        self.assertNotIn("pointCloudPath", usage_save_block)
        self.assertNotIn('description: value("object-description")', APP_JS)

    def test_checkbox_labels_do_not_wrap(self):
        self.assertIn("white-space: nowrap", APP_CSS)
        self.assertIn("column-gap: 24px", APP_CSS)
        run_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="usage-run-panel"') : INDEX_HTML.index('<section id="user-development"')
        ]
        self.assertNotIn('id="real-mode"', run_panel)
        self.assertNotIn('id="real-confirm"', run_panel)
        self.assertNotIn("<span>真机执行</span>", run_panel)
        self.assertIn("safety-confirm-strip", run_panel)
        autonomous_panel = run_panel[run_panel.index('id="robot-autonomous-workspace"') :]
        self.assertIn('id="robot-system-confirm"', autonomous_panel)
        self.assertNotIn("双臂已扶稳", autonomous_panel)
        self.assertNotIn('id="robot-system-state"', run_panel)
        self.assertNotIn('class="preflight-status-dot"', run_panel)
        self.assertIn(".safety-confirm-strip", APP_CSS)
        self.assertIn("grid-template-columns: max-content max-content max-content;", APP_CSS)
        self.assertIn("justify-content: space-between;", APP_CSS)
        self.assertIn(".safety-confirm-strip > .switch-row", APP_CSS)
        self.assertIn("justify-content: flex-start;", APP_CSS)
        self.assertNotIn(".preflight-status", APP_CSS)
        self.assertNotIn(".preflight-status-dot", APP_CSS)
        self.assertIn(".safety-confirm-row", APP_CSS)
        self.assertIn(".safety-confirm-row .safety-confirm-label", APP_CSS)
        self.assertIn("color: var(--danger) !important;", APP_CSS)
        self.assertIn("color: var(--danger);", APP_CSS)
        self.assertNotIn("justify-content: flex-end !important;", APP_CSS)
        self.assertIn(".safety-confirm-row .ios-switch input:checked + .ios-switch-track", APP_CSS)
        self.assertIn("background: #2f8f67;", APP_CSS)

    def test_usage_panels_are_card_groups_not_divided_single_cards(self):
        self.assertNotIn('class="panel usage-pane', INDEX_HTML)
        self.assertNotIn("split-line", INDEX_HTML)
        self.assertNotIn(".split-line", APP_CSS)
        self.assertIn("usage-section-card", INDEX_HTML)
        self.assertIn("gap: 14px", APP_CSS)

    def test_usage_run_page_keeps_left_panel_simple_and_moves_flow_to_output(self):
        self.assertIn('data-usage-panel="run">运行</button>', INDEX_HTML)
        self.assertNotIn('data-usage-panel="teach"', INDEX_HTML)
        self.assertIn('id="usage-run-panel" class="usage-pane active"', INDEX_HTML)
        self.assertIn('id="usage-scene-panel" class="usage-pane"', INDEX_HTML)
        task_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="usage-run-panel"') : INDEX_HTML.index(
                '<section id="user-development"'
            )
        ]
        self.assertIn('<div class="section-title">整机状态</div>', task_panel)
        self.assertIn('<div class="section-title">模式选择</div>', task_panel)
        self.assertNotIn('<div class="section-title">1. 整机状态</div>', task_panel)
        self.assertNotIn('<div class="section-title">2. 模式选择</div>', task_panel)
        self.assertIn('<div class="robot-control-module-title">任务输入</div>', task_panel)
        self.assertNotIn('<div class="section-title">任务指令</div>', task_panel)
        self.assertIn('<div class="robot-control-module-title">安全确认</div>', task_panel)
        self.assertNotIn('<div class="robot-control-module-title">对象选择</div>', task_panel)
        self.assertNotIn('<div class="robot-control-module-title">示教流程</div>', task_panel)
        self.assertNotIn('id="task-safety-summary"', task_panel)
        self.assertNotIn('id="task-preflight-state"', task_panel)
        self.assertIn("待刷新", task_panel)
        self.assertNotIn("预检结果", task_panel)
        self.assertNotIn("<span>运行预检</span>", task_panel)
        self.assertNotIn("<span>真机安全</span>", task_panel)
        self.assertNotIn("<span>执行许可</span>", task_panel)
        self.assertNotIn('id="task-execution-state"', task_panel)
        self.assertLess(task_panel.index("整机状态"), task_panel.index("任务输入"))
        self.assertLess(task_panel.index("任务输入"), task_panel.index("安全确认"))
        self.assertNotIn('<div class="section-title">算法运行流程</div>', task_panel)
        self.assertNotIn('id="task-understanding"', task_panel)
        self.assertNotIn('id="skill-step-planning"', task_panel)
        self.assertNotIn('id="plan-review-controls"', task_panel)
        self.assertNotIn('data-action="check-preflight"', task_panel)
        self.assertIn('class="workflow-primary-action" data-action="agent-run"', task_panel)
        self.assertIn("<span>执行任务</span>", task_panel)
        self.assertNotIn("开机后硬件驱动自动就绪；进入所选模式后执行器才具备相应运动能力。", task_panel)
        self.assertNotIn("<span>理解任务</span>", task_panel)
        self.assertNotIn('data-action="check-startup"', task_panel)
        self.assertNotIn('data-action="check-profile-all"', task_panel)
        self.assertNotIn('data-action="check-usage"', task_panel)
        self.assertNotIn('data-action="usage-summary"', task_panel)
        self.assertNotIn('data-action="check-calibration"', task_panel)
        self.assertIn('placeholder="例如：把烧杯移动到托盘上"', INDEX_HTML)
        output_shell = INDEX_HTML[
            INDEX_HTML.index('<aside class="output-shell">') : INDEX_HTML.index('<div class="modal-backdrop"')
        ]
        self.assertIn('<pre id="output"></pre>', output_shell)
        self.assertNotIn('id="interaction-flow"', output_shell)
        self.assertNotIn('id="task-understanding"', output_shell)
        self.assertNotIn('id="task-clarification"', output_shell)
        self.assertNotIn('aria-label="机器人算法运行流程"', output_shell)
        self.assertNotIn('id="skill-step-planning"', output_shell)
        self.assertIn('id="plan-review-controls" hidden', output_shell)
        self.assertIn("Planning 方案校验", output_shell)
        self.assertIn('id="plan-feedback"', output_shell)

    def test_debug_control_page_excludes_recorder_controls(self):
        debug_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="debug"') : INDEX_HTML.index('<aside class="output-shell">')
        ]
        self.assertNotIn('id="robot-teach-workspace"', INDEX_HTML)
        self.assertNotIn('data-action="teach-paths"', debug_panel)
        self.assertNotIn('data-action="teach-setup"', debug_panel)
        self.assertNotIn('data-action="debug-recorder-run"', debug_panel)
        self.assertNotIn("构建示教器", debug_panel)
        self.assertNotIn('debug-recorder-service-prefix', INDEX_HTML)
        self.assertNotIn('servicePrefix: value("debug-recorder-service-prefix")', APP_JS)

    def test_debug_hardware_control_uses_specific_io_channels(self):
        hardware_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="debug-hardware-panel"') : INDEX_HTML.index(
                '<section id="debug-perception-panel"'
            )
        ]
        motion_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="debug-motion-panel"') : INDEX_HTML.index(
                '<aside class="output-shell">'
            )
        ]
        self.assertNotIn('<div class="section-title">运动停止</div>', INDEX_HTML)
        self.assertNotIn("滑轨停止", INDEX_HTML)
        self.assertNotIn("底盘停止", INDEX_HTML)
        self.assertNotIn("debug-tool-stop", APP_JS)
        self.assertIn('<div class="section-title">I/O 监控</div>', hardware_panel)
        self.assertIn('id="debug-io-table"', hardware_panel)
        self.assertIn('data-action="debug-tool-io-monitor"', hardware_panel)
        self.assertIn('<div class="section-title">I/O 操作记录</div>', hardware_panel)
        self.assertIn('data-action="debug-tool-io-history"', hardware_panel)
        self.assertIn("grid-template-columns: repeat(3, minmax(0, 1fr));", APP_CSS)
        self.assertIn('<div class="field-label">IO 通道</div>', hardware_panel)
        self.assertIn('id="debug-tool-hardware-target-dropdown"', hardware_panel)
        self.assertIn('id="debug-tool-hardware-target-menu"', hardware_panel)
        self.assertNotIn('<div class="section-title">手动点动</div>', hardware_panel)
        self.assertNotIn('<div class="section-title">点位管理</div>', hardware_panel)
        self.assertNotIn('data-debug-tool-option="pump"', hardware_panel)
        self.assertNotIn('data-debug-tool-option="valve"', hardware_panel)
        self.assertNotIn('data-debug-tool-option="gripper"', hardware_panel)
        self.assertIn('<div class="section-title">接口状态</div>', motion_panel)
        self.assertNotIn('<div class="section-title">运动接口状态</div>', motion_panel)
        self.assertNotIn('<div class="section-title">运动控制</div>', motion_panel)
        self.assertIn('<div class="section-title">手动点动</div>', motion_panel)
        self.assertIn('class="teach-flow-steps debug-tool-steps"', motion_panel)
        self.assertIn('class="teach-flow-step debug-tool-section"', motion_panel)
        self.assertNotIn('<div class="teach-step-index">1</div>', motion_panel)
        self.assertNotIn('<div class="teach-step-index">2</div>', motion_panel)
        self.assertNotIn('<div class="teach-step-index">3</div>', motion_panel)
        self.assertIn('<div class="teach-step-title">手动移动</div>', motion_panel)
        self.assertIn('<div class="teach-step-title">点位记录</div>', motion_panel)
        self.assertIn('<div class="teach-step-title">点位复用</div>', motion_panel)
        self.assertNotIn('<div class="section-title">点位管理</div>', motion_panel)
        self.assertIn('id="debug-tool-jog-arm-chips"', motion_panel)
        self.assertIn('<input id="debug-tool-jog-arm" type="hidden" value="">', motion_panel)
        self.assertIn('data-debug-tool-option-for="debug-tool-jog-arm" data-debug-tool-option="left"', motion_panel)
        self.assertIn('data-debug-tool-option-for="debug-tool-jog-arm" data-debug-tool-option="right"', motion_panel)
        self.assertNotIn('data-debug-tool-option-for="debug-tool-jog-arm" data-debug-tool-option="right" aria-pressed="true"', motion_panel)
        self.assertNotIn('id="debug-tool-jog-arm-toggle-control"', motion_panel)
        self.assertNotIn('id="debug-tool-jog-arm-toggle"', motion_panel)
        self.assertIn('id="debug-tool-jog-mode-chips"', motion_panel)
        self.assertIn('data-debug-tool-option-for="debug-tool-jog-mode" data-debug-tool-option="joint"', motion_panel)
        self.assertIn('data-debug-tool-option-for="debug-tool-jog-mode" data-debug-tool-option="cartesian"', motion_panel)
        self.assertIn('class="field-grid debug-jog-inline-grid"', motion_panel)
        self.assertIn('id="debug-tool-jog-axis-dropdown"', motion_panel)
        jog_inline = motion_panel[
            motion_panel.index('class="field-grid debug-jog-inline-grid"') : motion_panel.index(
                '<div class="switch-row is-danger">'
            )
        ]
        self.assertIn('id="debug-tool-jog-axis-dropdown"', jog_inline)
        self.assertIn('id="debug-tool-jog-step"', jog_inline)
        self.assertIn('id="debug-tool-jog-speed"', jog_inline)
        self.assertIn('<div class="field-label">步长（°/mm）</div>', jog_inline)
        self.assertIn('<div class="field-label">速度（%）</div>', jog_inline)
        self.assertIn(".debug-jog-inline-grid", APP_CSS)
        self.assertIn(".debug-jog-inline-grid {\n  grid-template-columns: repeat(3, minmax(0, 1fr));\n}", APP_CSS)
        self.assertNotIn(".debug-jog-inline-grid { grid-template-columns: minmax(0, 1fr); }", APP_CSS)
        self.assertNotIn("grid-template-columns: minmax(0, 1.3fr) minmax(0, 0.85fr) minmax(0, 0.85fr);", APP_CSS)
        self.assertIn('data-action="debug-tool-jog"', motion_panel)
        self.assertIn('id="debug-tool-point-record-name"', motion_panel)
        self.assertIn('<div class="field-label">名称</div>', motion_panel)
        self.assertIn('placeholder="自定义点位名称"', motion_panel)
        self.assertIn('id="debug-tool-point-name"', motion_panel)
        self.assertIn('<div class="field-label action-label">已有点位<button class="inline-label-action" data-action="debug-tool-point-refresh" type="button">刷新</button></div>', motion_panel)
        self.assertIn('id="debug-tool-point-name-combo"', motion_panel)
        self.assertIn('id="debug-tool-point-name-button"', motion_panel)
        self.assertIn('id="debug-tool-point-name-menu"', motion_panel)
        self.assertIn('placeholder="手动输入或选择"', motion_panel)
        self.assertNotIn('id="debug-tool-point-arm-toggle-control"', motion_panel)
        self.assertNotIn('id="debug-tool-point-target-chips"', motion_panel)
        self.assertIn('id="debug-tool-jog-confirm"', motion_panel)
        self.assertIn('id="debug-tool-point-confirm"', motion_panel)
        self.assertIn('id="debug-tool-point-move-button" data-action="debug-tool-point-move"', motion_panel)
        self.assertNotIn('id="debug-tool-point-move-button" data-action="debug-tool-point-move" disabled', motion_panel)
        self.assertLess(motion_panel.index('id="debug-tool-point-confirm"'), motion_panel.index('id="debug-tool-point-move-button"'))
        self.assertIn('id="debug-tool-hardware-confirm"', hardware_panel)
        self.assertIn(".ios-switch input:checked + .ios-switch-track", APP_CSS)
        self.assertNotIn(".switch-row.is-danger .ios-switch input:checked + .ios-switch-track", APP_CSS)
        self.assertIn('data-action="debug-tool-point-refresh"', motion_panel)
        self.assertNotIn('<span>刷新点位</span>', motion_panel)
        self.assertIn('data-action="debug-tool-point-save"', motion_panel)
        self.assertIn('data-action="debug-tool-point-move"', motion_panel)
        self.assertIn("loadDebugHardwareTargets", APP_JS)
        self.assertIn('body: JSON.stringify({ command: "debug-interface-items", args: { kind: "hardware" } })', APP_JS)
        self.assertIn('writeOutput("请选择硬件 IO 通道。", "error");', APP_JS)
        self.assertIn('id="debug-tool-hardware-pulse-ms"', hardware_panel)
        self.assertIn('pulseMs: numberValue("debug-tool-hardware-pulse-ms") || 300', APP_JS)
        self.assertIn("function runDebugToolJog", APP_JS)
        self.assertIn("function runDebugToolPointMove", APP_JS)
        self.assertIn("function renderDebugIoMonitor", APP_JS)
        self.assertIn("function runDebugToolIoHistory", APP_JS)
        self.assertIn('return run("debug-tool-jog"', APP_JS)
        self.assertIn('run("debug-tool-point-refresh")', APP_JS)
        self.assertIn('run("debug-tool-point-save"', APP_JS)
        self.assertIn('const name = value("debug-tool-point-record-name");', APP_JS)
        self.assertIn('return run("debug-tool-point-move"', APP_JS)
        self.assertIn('if (!bool("debug-tool-point-confirm"))', APP_JS)
        self.assertIn('confirmed: bool("debug-tool-point-confirm")', APP_JS)
        self.assertNotIn('function syncDebugPointMoveButton', APP_JS)
        self.assertNotIn('event.target.id === "debug-tool-point-confirm"', APP_JS)
        self.assertIn('function renderDebugPointOptions', APP_JS)
        self.assertIn('data-debug-point-option', APP_JS)
        self.assertIn('id === "debug-tool-point-name-button"', APP_JS)
        self.assertIn(".inline-label-action", APP_CSS)
        self.assertIn(".debug-point-combo-menu button.field-dropdown-option:hover", APP_CSS)
        self.assertIn(".teach-flow-step,\n.workflow-step", APP_CSS)
        self.assertIn(".debug-tool-steps", APP_CSS)
        self.assertIn(".debug-tool-section {\n  grid-template-columns: minmax(0, 1fr);\n}", APP_CSS)
        self.assertNotIn(".debug-tool-section + .debug-tool-section", APP_CSS)
        self.assertIn('run("debug-tool-io-monitor")', APP_JS)
        self.assertIn('run("debug-tool-io-history", { lines: 50 })', APP_JS)

        with TemporaryDirectory() as tmp:
            agent_root = Path(tmp) / "agent"
            profile_dir = agent_root / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            (profile_dir / "hardware_io.yaml").write_text(
                json.dumps(
                    {
                        "digital_io": {
                            "topic_name": "/io/out",
                            "command_encoding": "channel_value",
                        },
                        "channels": {
                            "pump_1": {"channel": 2, "kind": "pump", "on_value": 1, "off_value": 0},
                            "pump_2": {"channel": 4, "kind": "pump", "on_value": 1, "off_value": 0},
                            "valve_main": {"channel": 3, "kind": "valve", "open_value": 1, "close_value": 0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=Path(tmp),
                agent_root=agent_root,
                data_root=Path(tmp) / "data",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024,
            )
            payload = _run_console_command(config, {"command": "debug-interface-items", "args": {"kind": "hardware"}})

        items = payload["data"]["items"]
        self.assertEqual([item["id"] for item in items], ["pump_1", "pump_2", "valve_main"])
        self.assertEqual(items[0]["label"], "泵 · pump_1 · DO2")
        self.assertEqual(items[1]["channel"], 4)
        self.assertIn({"value": "pulse_on", "label": "泵点动 300ms"}, items[0]["actions"])
        self.assertIn({"value": "pulse_open", "label": "阀点动 300ms"}, items[2]["actions"])

    def test_debug_hardware_education_tools_return_mock_feedback(self):
        config = _config(mock=True)

        jog = _run_console_command(
            config,
            {
                "command": "debug-tool-jog",
                "args": {"arm": "right", "mode": "joint", "axis": "j1_pos", "step": 5, "speed": 10, "confirmed": True},
            },
        )
        points = _run_console_command(config, {"command": "debug-tool-point-refresh", "args": {}})
        save = _run_console_command(config, {"command": "debug-tool-point-save", "args": {"arm": "right", "name": "pick_ready"}})
        move = _run_console_command(
            config,
            {"command": "debug-tool-point-move", "args": {"arm": "right", "point": "home", "confirmed": True}},
        )
        io = _run_console_command(config, {"command": "debug-tool-io-monitor", "args": {}})

        self.assertTrue(jog["ok"])
        self.assertEqual(jog["data"]["tool"]["name"], "jog")
        self.assertIn("diagnostics", jog["data"])
        self.assertGreaterEqual(len(points["data"]["points"]), 3)
        self.assertEqual(save["data"]["point"]["name"], "pick_ready")
        self.assertEqual(move["data"]["point_move"]["name"], "home")
        self.assertEqual([item["channel"] for item in io["data"]["io"]], [2, 3])
        self.assertIn("actions", io["data"]["io"][0])

    def test_debug_perception_includes_lidar_interface_without_tool_actions(self):
        self.assertIn('data-debug-panel="perception">感知</button>', INDEX_HTML)
        perception_panel = INDEX_HTML[
            INDEX_HTML.index('<section id="debug-perception-panel"') : INDEX_HTML.index(
                '<section id="debug-motion-panel"'
            )
        ]
        self.assertIn('<div class="section-title">接口状态</div>', perception_panel)
        self.assertNotIn('<div class="section-title">感知接口状态</div>', perception_panel)
        self.assertNotIn('<div class="section-title">感知数据</div>', perception_panel)
        self.assertIn('id="debug-interface-perception-dropdown"', perception_panel)
        self.assertIn('data-action="debug-interface-perception"', perception_panel)
        self.assertIn('<div class="section-title">感知可视化</div>', perception_panel)
        self.assertIn('data-action="debug-perception-visual-camera_rgb"', perception_panel)
        self.assertIn('data-action="debug-perception-visual-camera_depth"', perception_panel)
        self.assertIn('data-action="debug-perception-visual-lidar_scan"', perception_panel)
        self.assertIn('data-action="debug-perception-visual-lidar_points"', perception_panel)
        self.assertIn('id="debug-perception-tf-source-combo"', perception_panel)
        self.assertIn('id="debug-perception-tf-source" class="field-input" value=""', perception_panel)
        self.assertIn('id="debug-perception-tf-source-button"', perception_panel)
        self.assertIn('id="debug-perception-tf-source-menu"', perception_panel)
        self.assertIn('id="debug-perception-tf-target-combo"', perception_panel)
        self.assertIn('id="debug-perception-tf-target" class="field-input" value=""', perception_panel)
        self.assertIn('id="debug-perception-tf-target-button"', perception_panel)
        self.assertIn('id="debug-perception-tf-target-menu"', perception_panel)
        self.assertIn('placeholder="手动输入或选择"', perception_panel)
        self.assertIn('<div class="field-label action-label">源 Frame<button class="inline-label-action" data-action="debug-perception-tf-frames" type="button">刷新</button></div>', perception_panel)
        self.assertIn('<div class="field-label action-label">目标 Frame<button class="inline-label-action" data-action="debug-perception-tf-frames" type="button">刷新</button></div>', perception_panel)
        self.assertLess(
            perception_panel.index('id="debug-perception-tf-source-combo"'),
            perception_panel.index('id="debug-perception-tf-target-combo"'),
        )
        self.assertLess(
            perception_panel.index('id="debug-perception-tf-source-combo"'),
            perception_panel.index('data-action="debug-perception-tf"'),
        )
        self.assertNotIn('<span>刷新 Frame</span>', perception_panel)
        self.assertIn('data-action="debug-perception-tf"', perception_panel)
        self.assertIn('data-action="debug-perception-tf-tree"', perception_panel)
        self.assertIn('data-action="debug-perception-tf"><svg class="icon" aria-hidden="true"><use href="#icon-search"></use></svg><span>查看</span></button>', perception_panel)
        self.assertIn('function runDebugPerceptionTf', APP_JS)
        self.assertIn('function runDebugPerceptionTfFrames', APP_JS)
        self.assertIn('function runDebugPerceptionTfTree', APP_JS)
        self.assertIn('function runDebugPerceptionVisual', APP_JS)
        self.assertIn('function renderPerceptionVisualization', APP_JS)
        self.assertIn('function renderTfTreeVisualization', APP_JS)
        self.assertIn('function setDebugTfFrameDropdownOpen', APP_JS)
        self.assertIn('data-debug-tf-frame-for', APP_JS)
        self.assertNotIn('id="debug-tool-foundationpose-action-dropdown"', INDEX_HTML)
        self.assertNotIn('data-action="debug-tool-foundationpose"', INDEX_HTML)
        self.assertNotIn("runDebugToolFoundationPose", APP_JS)
        self.assertNotIn('writeOutput("请选择感知模块动作。", "error");', APP_JS)
        self.assertNotIn('data-debug-tool-option="camera_rgb"', INDEX_HTML)
        self.assertNotIn('data-debug-tool-option="lidar_scan"', INDEX_HTML)

        with TemporaryDirectory() as tmp:
            agent_root = Path(tmp) / "agent"
            profile_dir = agent_root / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            (profile_dir / "ros2_config.yaml").write_text(
                json.dumps(
                    {
                        "frames": {
                            "robot_base_frame": "openarm_body_link0",
                            "camera_frame": "camera_color_optical_frame",
                        },
                        "camera": {
                            "enabled": False,
                            "rgb_topic": "/camera/rgb",
                            "depth_topic": "/camera/depth",
                            "camera_info_topic": "/camera/info",
                        },
                        "lidar": {
                            "enabled": True,
                            "scan_topic": "/front_scan",
                            "point_cloud_topic": "/front_points",
                            "frame": "front_laser",
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=Path(tmp),
                agent_root=agent_root,
                data_root=Path(tmp) / "data",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024,
            )
            payload = _run_console_command(config, {"command": "debug-interface-items", "args": {"kind": "perception"}})
            frames_payload = _run_console_command(config, {"command": "debug-perception-tf-frames", "args": {}})
            tree_payload = _run_console_command(config, {"command": "debug-perception-tf-tree", "args": {}})
            visual_payload = _run_console_command(config, {"command": "debug-perception-visual", "args": {"item": "lidar_scan"}})

        labels = [item["label"] for item in payload["data"]["items"]]
        self.assertEqual(
            labels,
            [
                "深度相机 - 配置",
                "深度相机 - RGB图像",
                "深度相机 - 深度图像",
                "深度相机 - 内参",
                "激光雷达 - 配置",
                "激光雷达 - Scan",
                "激光雷达 - 点云",
                "激光雷达 - Frame",
            ],
        )
        self.assertIn("openarm_body_link0", frames_payload["data"]["frames"])
        self.assertIn("camera_color_optical_frame", frames_payload["data"]["frames"])
        self.assertIn("front_laser", frames_payload["data"]["frames"])
        self.assertIn("frames", tree_payload["data"])
        self.assertEqual(visual_payload["data"]["visualization"]["item"], "lidar_scan")
        self.assertIn("timestamp", visual_payload["data"]["visualization"])
        self.assertIn("frequency_hz", visual_payload["data"]["visualization"])

    def test_debug_status_machine_and_interface_diagnostics_are_exposed(self):
        with TemporaryDirectory() as tmp:
            agent_root = Path(tmp) / "agent"
            profile_dir = agent_root / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            config = ConsoleConfig(
                repo_root=Path(tmp),
                agent_root=agent_root,
                data_root=Path(tmp) / "data",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024,
            )
            machine = _run_console_command(config, {"command": "debug-status-machine", "args": {}})
            interface = _run_console_command(config, {"command": "debug-interface-perception", "args": {"item": "lidar_scan"}})
            report = _run_console_command(config, {"command": "debug-report-generate", "args": {}})
            protocol = _run_console_command(config, {"command": "debug-protocol-view", "args": {}})
            session = _run_console_command(config, {"command": "debug-session-start", "args": {}})
            snapshot = _run_console_command(config, {"command": "debug-session-snapshot", "args": {}})
            sessions = _run_console_command(config, {"command": "debug-session-list", "args": {}})
            replays = _run_console_command(config, {"command": "debug-replay-list", "args": {}})
            replay = _run_console_command(config, {"command": "debug-replay-load", "args": {"id": "tf_missing_camera"}})
            classified = _run_console_command(config, {"command": "debug-error-classify", "args": {}})
            report_exists = Path(report["data"]["report_path"]).exists()

        machine_items = machine["data"]["machine"]
        self.assertEqual([item["name"] for item in machine_items], ["运行模式", "真机使能", "急停", "报警", "速度倍率"])
        self.assertIn("mock / 真机锁定", machine_items[0]["message"])
        self.assertIn("diagnostics", machine["data"])
        self.assertIn("diagnostics", interface["data"])
        self.assertIn("ros2 topic list", interface["data"]["diagnostics"])
        self.assertIn("ros2 topic echo --once <感知 topic>", interface["data"]["diagnostics"])
        self.assertTrue(report_exists)
        self.assertIn("perception", report["data"]["sections"])
        self.assertIn("protocols", protocol["data"])
        self.assertIn("perception_visual", protocol["data"]["protocols"])
        self.assertTrue(session["data"]["session"]["session_id"])
        self.assertTrue(snapshot["data"]["snapshot"]["snapshot_id"])
        self.assertGreaterEqual(len(sessions["data"]["sessions"]), 1)
        self.assertGreaterEqual(len(replays["data"]["replays"]), 1)
        self.assertEqual(replay["data"]["replay"]["id"], "tf_missing_camera")
        self.assertIn("counts", classified["data"])

    def test_output_alignment_is_mode_specific(self):
        self.assertIn('id="workspace" class="workspace" data-mode="usage"', INDEX_HTML)
        self.assertIn('.workspace[data-mode="usage"] .output-shell', APP_CSS)
        self.assertIn('.workspace[data-mode="development"] .output-shell', APP_CSS)
        self.assertIn('.workspace[data-mode="debug"] {', APP_CSS)
        self.assertIn("align-items: stretch", APP_CSS)
        self.assertIn('.workspace[data-mode="debug"] .main', APP_CSS)
        self.assertIn('.workspace[data-mode="debug"] .output-shell', APP_CSS)
        self.assertIn("padding-top: 48px", APP_CSS)
        self.assertIn('$("workspace").dataset.mode = nextMode;', APP_JS)

    def test_usage_show_has_dedicated_user_facing_output(self):
        self.assertIn('if (command === "usage-show" && payload.ok)', APP_JS)
        self.assertIn("formatUsageObject", APP_JS)
        self.assertIn("物体：", APP_JS)
        self.assertIn("物体类型（Roles）：", APP_JS)
        self.assertIn("适用技能（Skills）：", APP_JS)
        self.assertIn("补充说明：", APP_JS)
        self.assertIn("displayCommandResult(command, payload, args)", APP_JS)

    def test_usage_list_has_dedicated_user_facing_output_with_spacing(self):
        self.assertIn('if (command === "usage-list" && payload.ok)', APP_JS)
        self.assertIn("formatUsageObjectList", APP_JS)
        self.assertIn('join("\\n\\n")', APP_JS)
        self.assertIn("物体查询：所有物体", APP_JS)
        self.assertIn("已找到 ${objects.length} 个物体", APP_JS)

    def test_usage_scene_workflow_uses_user_facing_output(self):
        self.assertIn("formatUploadResult", APP_JS)
        self.assertIn("上传中：", APP_JS)
        self.assertIn("上传成功：", APP_JS)
        self.assertIn("formatUsageSaveResult", APP_JS)
        self.assertIn("保存成功：", APP_JS)
        self.assertIn("formatModelResult", APP_JS)
        self.assertIn("formatRunningMessage", APP_JS)
        self.assertIn("建模中：", APP_JS)
        self.assertIn("建模完成：", APP_JS)
        self.assertIn("入库完成：", APP_JS)

    def test_web_assets_are_external_packaged_resources(self):
        import core.gui.web_console as web_console_module
        import core.gui.web_console_assets as assets_module

        controller_source = Path(web_console_module.__file__).read_text(encoding="utf-8")
        static_root = Path(assets_module.__file__).with_name("web_console_static")
        self.assertNotIn("<!doctype html>", controller_source.lower())
        self.assertNotIn("const state = {", controller_source)
        self.assertEqual(INDEX_HTML, (static_root / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(APP_CSS, (static_root / "app.css").read_text(encoding="utf-8"))
        self.assertEqual(APP_JS, (static_root / "app.js").read_text(encoding="utf-8"))
        pyproject = (Path(web_console_module.__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"web_console_static/*.html"', pyproject)
        self.assertIn('"web_console_static/*.css"', pyproject)
        self.assertIn('"web_console_static/*.js"', pyproject)

    def test_usage_run_workflow_uses_user_facing_output(self):
        self.assertIn("formatAgentPlanResult", APP_JS)
        self.assertIn("formatAgentRunResult", APP_JS)
        self.assertNotIn("formatPreflightResult", APP_JS)
        self.assertNotIn("updateTaskPreflightState", APP_JS)
        self.assertNotIn("syncTaskSafetyState", APP_JS)
        self.assertIn('id="plan-review-controls"', INDEX_HTML)
        self.assertIn('id="plan-feedback"', INDEX_HTML)
        self.assertIn('data-action="agent-plan-confirm"', INDEX_HTML)
        self.assertIn('data-action="agent-plan-feedback"', INDEX_HTML)
        self.assertIn('data-action="agent-plan-cancel"', INDEX_HTML)
        self.assertIn('id="plan-review-controls" hidden', INDEX_HTML)
        self.assertNotIn('id="interaction-flow"', INDEX_HTML)
        self.assertNotIn('command === "check-preflight" && state.activeMode === "usage"', APP_JS)
        self.assertIn("规划中", APP_JS)
        self.assertIn("规划完成，请校验", APP_JS)
        self.assertIn("任务执行中（非真机）", APP_JS)
        self.assertIn("真机任务执行中", APP_JS)
        self.assertIn("任务已完成（非真机执行）", APP_JS)
        self.assertIn("真机任务已完成", APP_JS)
        self.assertIn('return run("agent-plan-preview", args)', APP_JS)
        self.assertIn('return run("agent-run-confirmed", args)', APP_JS)
        self.assertIn('command === "agent-run"', APP_JS)
        self.assertIn("const needsConfirmation = payload?.data?.needs_confirmation !== false;", APP_JS)
        self.assertIn("setPlanReviewVisible(!!payload?.ok && needsConfirmation, executable);", APP_JS)
        self.assertIn("showUsagePanel(storedChoice(STORAGE_KEYS.usagePanel, \"run\", VALID_USAGE_PANELS), false);", APP_JS)

    def test_development_skill_page_uses_user_facing_output(self):
        self.assertIn("formatDevelopmentSkillResult", APP_JS)
        self.assertIn("formatDevelopmentCheckResult", APP_JS)
        self.assertIn("保存技能中：", APP_JS)
        self.assertIn("保存成功：", APP_JS)
        self.assertIn("保存失败：", APP_JS)
        self.assertIn("校验技能配置中", APP_JS)
        self.assertIn("技能配置校验通过", APP_JS)
        self.assertIn('command === "development-skill-upsert"', APP_JS)
        self.assertIn('command === "check-profile" && args.profile === "development" && state.activeMode === "development"', APP_JS)

    def test_development_hardware_page_uses_user_facing_output(self):
        self.assertIn("formatHardwareExtensionCheckResult", APP_JS)
        self.assertIn("formatHardwareExtensionDraftResult", APP_JS)
        self.assertIn("formatHardwareExtensionInfoResult", APP_JS)
        self.assertIn("校验硬件配置中：", APP_JS)
        self.assertIn("硬件配置校验完成：", APP_JS)
        self.assertIn("保存硬件扩展中：", APP_JS)
        self.assertIn("硬件扩展已保存：", APP_JS)
        self.assertIn("可能需要修改：", APP_JS)
        self.assertIn("读取硬件扩展参考中", APP_JS)
        self.assertIn("硬件扩展参考：", APP_JS)
        self.assertIn('command === "hardware-extension-check"', APP_JS)
        self.assertIn('command === "hardware-extension-draft"', APP_JS)
        self.assertIn('command === "hardware-extension-info"', APP_JS)

    def test_debug_mode_uses_raw_terminal_output(self):
        self.assertIn("function formatDebugTerminalResult", APP_JS)
        self.assertIn('if (state.activeMode === "debug")', APP_JS)
        self.assertIn('`$ ${debugCommandLabel(command, args, payload)}`', APP_JS)
        self.assertIn('payload.stdout.trimEnd()', APP_JS)
        self.assertIn('payload.stderr.trimEnd()', APP_JS)
        self.assertIn('`[exit ${payload.returncode}]`', APP_JS)
        self.assertIn("const runRaw = (command, args = {}) => run(command, { ...args, rawCommand: raw });", APP_JS)
        self.assertIn('runRaw("ros-list", { kind: tokens[1] })', APP_JS)
        self.assertIn('runRaw("ros-topic-once", { topic })', APP_JS)
        self.assertIn('runRaw("ros-service-type", { name: tokens[3] })', APP_JS)
        self.assertIn('runRaw("ros-action-info", { name: tokens[3] })', APP_JS)
        self.assertIn('runRaw("ros-node-info", { name: tokens[3] })', APP_JS)

    def test_usage_upsert_builds_existing_cli_command(self):
        config = _config()

        spec = _build_command(
            config,
            "usage-upsert",
            {
                "name": "demo_tube",
                "roles": ["movable", "sample_container"],
                "skills": ["pick_up_object"],
                "meshPath": "assets/object_models/demo/object_mesh.ply",
                "pointCloudPath": "assets/object_models/demo/object_clean.ply",
                "description": "demo tube",
            },
        )

        self.assertEqual(spec.argv[:5], [sys.executable, "-m", "open.cli", "usage-edit", "upsert"])
        self.assertIn("--role", spec.argv)
        self.assertIn("movable", spec.argv)
        self.assertIn("--skill", spec.argv)
        self.assertIn("pick_up_object", spec.argv)
        self.assertNotIn("--alias", spec.argv)
        self.assertNotIn("--label", spec.argv)
        self.assertEqual(spec.argv[-1], "--json")

    def test_legacy_teach_record_command_is_removed(self):
        with self.assertRaisesRegex(ValueError, "unknown command"):
            _build_command(_config(), "teach-record", {})

    def test_legacy_teach_run_command_is_removed(self):
        with self.assertRaisesRegex(ValueError, "unknown command"):
            _build_command(_config(), "teach-run", {})

    def test_usage_check_command_is_available_to_run_card(self):
        spec = _build_command(_config(), "check-usage", {})

        self.assertEqual(spec.argv, [sys.executable, "-m", "core.cli", "--usage-check", "--json"])

    def test_hardware_extension_info_reports_user_modifiable_targets(self):
        config = _config()

        payload = _run_console_command(
            config,
            {"command": "hardware-extension-info", "args": {"item": "provider"}},
        )

        self.assertTrue(payload["ok"])
        extension = payload["data"]["hardware_extension"]
        self.assertEqual(extension["label"], "外设适配")
        self.assertTrue(extension["path"].endswith("agent/open/examples/external_scale_provider/external_scale_provider.py"))
        self.assertTrue(extension["protocol"].endswith("agent/open/interfaces/provider_protocol.py"))
        self.assertTrue(extension["readme"].endswith("agent/open/README.md"))
        self.assertIn("外部设备或服务", extension["purpose"])

    def test_hardware_extension_draft_collects_user_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = ConsoleConfig(
                repo_root=root,
                agent_root=root / "agent",
                data_root=root / "outputs" / "web_console",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024 * 1024,
            )

            payload = _run_console_command(
                config,
                {
                    "command": "hardware-extension-draft",
                    "args": {
                        "name": "scale_01",
                        "hardwareType": "external_device",
                        "integration": "provider",
                        "connection": '{"port":"/dev/ttyUSB0"}',
                        "capability": '{"provider":"external_scale_provider","operations":["weigh"]}',
                        "newCoreAction": True,
                    },
                },
            )
            check = _run_console_command(
                config,
                {
                    "command": "hardware-extension-check",
                    "args": {
                        "name": "scale_01",
                        "hardwareType": "external_device",
                        "integration": "provider",
                        "connection": '{"port":"/dev/ttyUSB0"}',
                        "capability": '{"provider":"external_scale_provider","operations":["weigh"]}',
                        "newCoreAction": True,
                    },
                },
            )

            draft_path = Path(payload["data"]["draft_path"])
            self.assertTrue(payload["ok"])
            self.assertTrue(check["ok"])
            self.assertTrue(draft_path.exists())

        extension = payload["data"]["hardware_extension"]
        self.assertEqual(extension["name"], "scale_01")
        self.assertEqual(extension["integration_label"], "Provider 适配")
        self.assertIn("development_profile.yaml", extension["affected_files"])
        self.assertTrue(extension["needs_adapter_code"])
        self.assertTrue(extension["core_required"])
        self.assertEqual(extension["connection"], {"port": "/dev/ttyUSB0"})
        self.assertIn("external_scale_provider.py", extension["example"])
        self.assertIn("provider_protocol.py", extension["protocol"])
        self.assertIn("需研发团队更新 core", extension["next_steps"][0])
        self.assertIn("checks", check["data"])
        self.assertIn("适配代码", [item["name"] for item in check["data"]["checks"]])

    def test_development_skill_items_load_existing_skills(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_dir = root / "agent" / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            (profile_dir / "development_profile.yaml").write_text(
                json.dumps(
                    {
                        "skills": {
                            "open_cap": {
                                "description": "Open a cap.",
                                "owner": "arm",
                                "target": {"roles_any": ["closure"]},
                                "execution": {"action_template": "twist_control"},
                                "teaching": {"required": True, "phases": ["approach", "twist"]},
                                "args": {"angle_deg": {"type": "number", "required": False}},
                                "default_args": {"angle_deg": 90},
                                "unsupported_requests": ["torque-limited cap opening"],
                            }
                        },
                        "skill_bank": {
                            "cross_scene_skills": {
                                "inspect_object": {
                                    "description": "Inspect an object.",
                                    "target": {"roles_any": ["inspectable"]},
                                    "args": {"duration_s": {"type": "number", "required": False}},
                                }
                            },
                            "domain_skill_banks": {
                                "lab": {
                                    "skills": {
                                        "press_button": {
                                            "description": "Press a button.",
                                            "target": {"roles_any": ["pressable"]},
                                        }
                                    }
                                }
                            },
                        },
                        "skill_action_bindings": {
                            "inspect_object": {"owner": "camera", "action_template": "observe"},
                            "press_button": {
                                "owner": "arm",
                                "action_template": "press",
                                "teaching": {"default_phases": ["press_approach_pose", "press_pose"]},
                            },
                            "read_scale": {"owner": "external_device", "action_template": "scale_read"},
                        },
                        "skill_preview_templates": {
                            "scan_barcode": "Scan barcode from {target}.",
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=root,
                agent_root=root / "agent",
                data_root=root / "outputs" / "web_console",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024 * 1024,
            )

            payload = _run_console_command(config, {"command": "development-skill-items", "args": {}})

        self.assertTrue(payload["ok"])
        skills_by_name = {item["name"]: item for item in payload["data"]["skills"]}
        self.assertEqual(
            sorted(skills_by_name),
            ["inspect_object", "open_cap", "press_button", "read_scale", "scan_barcode"],
        )
        item = skills_by_name["open_cap"]
        self.assertEqual(item["name"], "open_cap")
        self.assertEqual(item["actionTemplate"], "twist_control")
        self.assertEqual(item["roles"], ["closure"])
        self.assertEqual(item["phases"], ["approach", "twist"])
        self.assertEqual(item["defaultArgs"], {"angle_deg": 90})
        self.assertEqual(skills_by_name["inspect_object"]["actionTemplate"], "observe")
        self.assertEqual(skills_by_name["inspect_object"]["roles"], ["inspectable"])
        self.assertEqual(skills_by_name["press_button"]["actionTemplate"], "press")
        self.assertEqual(skills_by_name["press_button"]["phases"], ["press_approach_pose", "press_pose"])
        self.assertEqual(skills_by_name["read_scale"]["owner"], "external_device")
        self.assertEqual(skills_by_name["scan_barcode"]["name"], "scan_barcode")

    def test_mock_mode_development_skill_items_prefers_profile_skills(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_dir = root / "agent" / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            (profile_dir / "development_profile.yaml").write_text(
                json.dumps(
                    {
                        "skills": {
                            "profile_only_skill": {
                                "description": "Profile-backed skill.",
                                "owner": "arm",
                                "target": {"roles_any": ["movable"]},
                                "execution": {"action_template": "move_object"},
                                "teaching": {"required": False},
                                "args": {},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=root,
                agent_root=root / "agent",
                data_root=root / "outputs" / "web_console",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024 * 1024,
                mock=True,
            )

            payload = _run_console_command(config, {"command": "development-skill-items", "args": {}})

        self.assertTrue(payload["ok"])
        self.assertEqual([item["name"] for item in payload["data"]["skills"]], ["profile_only_skill"])

    def test_real_robot_command_is_disabled_unless_server_allows_it(self):
        config = _config(allow_real=False)

        with self.assertRaises(ValueError):
            _build_command(
                config,
                "agent-run",
                {
                    "instruction": "把烧杯移动到托盘上",
                    "real": True,
                    "confirmed": True,
                },
            )

    def test_real_robot_command_requires_confirmation(self):
        config = _config(allow_real=True)

        with self.assertRaises(ValueError):
            _build_command(
                config,
                "agent-run",
                {
                    "instruction": "把烧杯移动到托盘上",
                    "real": True,
                    "confirmed": False,
                },
            )

    def test_model_reconstruct_defaults_output_under_outputs(self):
        config = _config()
        spec = _build_command(
            config,
            "model-reconstruct",
            {
                "objectName": "cup_001",
                "video": "/tmp/cup.mov",
            },
        )

        self.assertIn("perception.offline_object_modeling", spec.argv)
        self.assertIn("--output-dir", spec.argv)
        output_dir = spec.argv[spec.argv.index("--output-dir") + 1]
        self.assertTrue(output_dir.endswith("outputs/object_modeling/cup_001"))

    def test_options_payload_reads_roles_and_skills_from_profiles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_dir = root / "agent" / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            (profile_dir / "usage_profile.yaml").write_text(
                json.dumps(
                    {
                        "object_registry": {
                            "objects": [
                                {
                                    "name": "demo",
                                    "roles": ["movable"],
                                    "skills": [
                                        "move_object",
                                        "custom_teach",
                                        "forced_teach",
                                        "observe_liquid_level",
                                    ],
                                },
                                {
                                    "name": "auto_only_object",
                                    "roles": ["movable"],
                                    "skills": ["move_object"],
                                },
                                {
                                    "name": "no_skill_object",
                                    "roles": ["fixture"],
                                    "skills": [],
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            (profile_dir / "development_profile.yaml").write_text(
                json.dumps(
                    {
                        "skill_bank": {
                            "cross_scene_skills": {
                                "move_object": {
                                    "target": {"roles_any": ["movable"]},
                                    "args": {
                                        "destination": {"roles_any": ["surface"]},
                                        "placement_relation": {
                                            "type": "enum",
                                            "required": False,
                                            "values": ["near", "on_top"],
                                        },
                                    },
                                },
                                "custom_teach": {
                                    "target": {"roles_any": ["movable"]},
                                    "args": {},
                                },
                                "forced_teach": {
                                    "target": {"roles_any": ["movable"]},
                                    "args": {},
                                },
                                "observe_liquid_level": {
                                    "target": {"roles_any": ["liquid_container"]},
                                    "args": {},
                                },
                            },
                            "domain_skill_banks": {
                                "chemistry": {
                                    "skills": {
                                        "transfer_liquid": {
                                            "target": {"roles_any": ["liquid_container"]}
                                        }
                                    }
                                }
                            },
                        },
                        "skill_action_bindings": {
                            "move_object": {
                                "action_template": "move_object",
                                "operation_parameters": {"enabled": True},
                                "teaching": {"default_phases": ["auto_planned_pose"]},
                            },
                            "custom_teach": {
                                "action_template": "twist_control",
                                "teaching": {"default_phases": ["custom_pose"]},
                            },
                            "forced_teach": {
                                "action_template": "press",
                                "operation_parameters": {"enabled": True},
                                "teaching": {"required": True, "default_phases": ["press_pose"]},
                            },
                            "observe_liquid_level": {
                                "action_template": "observe",
                                "teaching": {"required": False, "default_phases": ["observe_pose"]},
                            },
                            "transfer_liquid": {"action_template": "transfer_liquid"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=root,
                agent_root=root / "agent",
                data_root=root / "outputs" / "web_console",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024 * 1024,
            )

            payload = _options_payload(config)

        self.assertTrue(payload["ok"])
        self.assertIn("movable", payload["roles"])
        self.assertIn("surface", payload["roles"])
        self.assertIn("liquid_container", payload["roles"])
        self.assertIn("move_object", payload["skills"])
        self.assertIn("custom_teach", payload["skills"])
        self.assertIn("forced_teach", payload["skills"])
        self.assertIn("observe_liquid_level", payload["skills"])
        self.assertIn("transfer_liquid", payload["skills"])
        self.assertEqual(payload["objects"], ["auto_only_object", "demo", "no_skill_object"])
        self.assertNotIn("teachObjects", payload)
        self.assertIn("move_object", payload["actionTemplates"])
        self.assertIn("observe", payload["actionTemplates"])
        self.assertIn("press", payload["actionTemplates"])
        self.assertIn("transfer_liquid", payload["actionTemplates"])
        self.assertIn("twist_control", payload["actionTemplates"])
        self.assertIn("move_object", payload["actionTemplateArgSchemas"])
        self.assertIn("placement_relation", payload["actionTemplateArgSchemas"]["move_object"])

    def test_development_skill_upsert_writes_profile(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_dir = root / "agent" / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            profile_path = profile_dir / "development_profile.yaml"
            profile_path.write_text(
                json.dumps(
                    {
                        "skill_bank": {"cross_scene_skills": {}},
                        "skill_action_bindings": {},
                        "skill_preview_templates": {},
                        "capabilities": {
                            "operation_parameter_planner": {
                                "generates": ["twist_control"],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=root,
                agent_root=root / "agent",
                data_root=root / "outputs" / "web_console",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024 * 1024,
            )

            result = _run_console_command(
                config,
                {
                    "command": "development-skill-upsert",
                    "args": {
                        "name": "open_screw_cap",
                        "description": "Open a screw cap.",
                        "owner": "arm",
                        "actionTemplate": "twist_control",
                        "roles": ["closure"],
                        "phases": ["twist_approach_pose", "twist_pose"],
                        "argsSchema": {"angle_deg": {"type": "number", "required": False}},
                        "defaultArgs": {"angle_deg": 90},
                        "unsupportedRequests": ["torque-limited opening"],
                        "skipValidate": True,
                    },
                },
            )
            saved = json.loads(profile_path.read_text(encoding="utf-8"))

        self.assertTrue(result["ok"])
        skill = saved["skills"]["open_screw_cap"]
        self.assertEqual(skill["target"]["roles_any"], ["closure"])
        self.assertEqual(skill["execution"]["action_template"], "twist_control")
        self.assertNotIn("implemented", skill["execution"])
        self.assertNotIn("operation_parameters", skill["execution"])
        self.assertEqual(skill["default_args"]["angle_deg"], 90)
        self.assertEqual(skill["teaching"]["phases"], ["twist_approach_pose", "twist_pose"])
        self.assertNotIn("preview", skill)
        normalized = normalize_development_profile(saved)
        self.assertEqual(normalized["skill_action_bindings"]["open_screw_cap"]["action_template"], "twist_control")
        self.assertEqual(
            normalized["skill_action_bindings"]["open_screw_cap"]["operation_parameters"]["kind"],
            "twist_control",
        )
        self.assertEqual(
            normalized["skill_action_bindings"]["open_screw_cap"]["default_args"]["angle_deg"],
            90,
        )
        self.assertNotIn("open_screw_cap", saved["skill_bank"]["cross_scene_skills"])
        self.assertNotIn("open_screw_cap", saved["skill_action_bindings"])
        self.assertNotIn("open_screw_cap", saved["skill_preview_templates"])

    def test_development_skill_upsert_enforces_conditional_required_fields(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_dir = root / "agent" / "open" / "profiles"
            profile_dir.mkdir(parents=True)
            (profile_dir / "development_profile.yaml").write_text(
                json.dumps({"skills": {}}),
                encoding="utf-8",
            )
            config = ConsoleConfig(
                repo_root=root,
                agent_root=root / "agent",
                data_root=root / "outputs" / "web_console",
                host="127.0.0.1",
                port=8765,
                token=None,
                allow_real=False,
                max_upload_bytes=1024 * 1024,
            )

            base_args = {
                "name": "open_screw_cap",
                "description": "Open a screw cap.",
                "owner": "arm",
                "actionTemplate": "twist_control",
                "roles": ["closure"],
                "phases": ["twist_pose"],
                "argsSchema": {},
                "skipValidate": True,
            }

            missing_args_schema = dict(base_args, argsSchema="")
            result = _run_console_command(
                config,
                {"command": "development-skill-upsert", "args": missing_args_schema},
            )
            self.assertFalse(result["ok"])
            self.assertIn("argsSchema is required", result["message"])

            missing_phases = dict(base_args, phases=[])
            result = _run_console_command(
                config,
                {"command": "development-skill-upsert", "args": missing_phases},
            )
            self.assertFalse(result["ok"])
            self.assertIn("phases are required", result["message"])

            no_target_roles = dict(base_args, roles=[], targetOptional=False)
            result = _run_console_command(
                config,
                {"command": "development-skill-upsert", "args": no_target_roles},
            )
            self.assertFalse(result["ok"])
            self.assertIn("roles are required", result["message"])

            no_teaching = dict(base_args, phases=["ignored_pose"], noTeaching=True, targetOptional=True, roles=[])
            result = _run_console_command(
                config,
                {"command": "development-skill-upsert", "args": no_teaching},
            )
            saved = json.loads((profile_dir / "development_profile.yaml").read_text(encoding="utf-8"))

        self.assertTrue(result["ok"])
        skill = saved["skills"]["open_screw_cap"]
        self.assertEqual(skill["target"], {"optional": True, "any_world_object": True})
        self.assertEqual(skill["teaching"], {"required": False})

    def test_mock_mode_development_skill_save_does_not_write_profile(self):
        config = _config(mock=True)

        payload = _run_console_command(
            config,
            {
                "command": "development-skill-upsert",
                "args": {
                    "name": "open_screw_cap",
                    "description": "Open a screw cap.",
                    "actionTemplate": "twist_control",
                    "roles": ["closure"],
                },
            },
        )

        self.assertTrue(payload["ok"])
        self.assertTrue(payload["mock"])
        self.assertFalse(payload["data"]["changed"])


def _config(*, allow_real: bool = False, mock: bool = False) -> ConsoleConfig:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        return ConsoleConfig(
            repo_root=root,
            agent_root=root / "agent",
            data_root=root / "outputs" / "web_console",
            host="127.0.0.1",
            port=8765,
            token=None,
            allow_real=allow_real,
            max_upload_bytes=1024 * 1024,
            mock=mock,
        )


if __name__ == "__main__":
    unittest.main()
