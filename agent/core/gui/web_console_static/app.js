const state = {
  activeMode: "usage",
  token: localStorage.getItem("robotConsoleToken") || "",
  objects: [],
  actionTemplateArgSchemas: {},
  debugInterfaceItems: {},
  debugInterfaceItemsLoaded: {},
  debugInterfaceItemsLoading: {},
  debugHardwareTargets: [],
  debugHardwareTargetsLoaded: false,
  debugHardwareTargetsLoading: false,
  debugPoints: [],
  debugPointsLoaded: false,
  debugPointsLoading: false,
  developmentSkills: [],
  developmentSkillsLoaded: false,
  developmentSkillsLoading: false,
  developmentDrafts: [],
  developmentValidation: {
    skill: false,
    hardware: false,
  },
  debugTfFrames: [],
  pendingRun: null,
  debugVisualExpanded: false,
  outputExpanded: false,
  debugTerminalExpanded: false,
  robotModeSelectionDirty: false,
};

const ALL_OBJECTS_OPTION = "所有物体";
const DEV_NO_TARGET_OPTION = "不针对具体物体";
const DEV_TEACHING_FIELD_IDS = [
  "dev-skill-phases",
];
let pendingDeleteObjectName = "";

const $ = (id) => document.getElementById(id);
const modeText = {
  usage: "使用模式",
  development: "开发模式",
  debug: "调试模式",
};
const devSkillOwnerText = {
  arm: "机械臂",
  camera: "相机",
  linear_slide: "直线滑轨",
  mobile_base: "移动底盘",
  external_device: "外部设备",
  external_service: "外部服务",
};
const devHardwareTypeText = {
  arm: "机械臂",
  gripper: "夹爪",
  io_device: "泵 / 阀 / IO",
  camera: "相机",
  linear_slide: "直线滑轨",
  mobile_base: "移动底盘",
  navigation: "导航",
  external_device: "外部设备",
  perception: "感知设备",
};
const devHardwareIntegrationText = {
  ros: "现有 ROS 接口",
  digital_io: "数字 IO",
  executor: "Executor 适配",
  provider: "Provider 适配",
  perception_provider: "Perception Provider",
  calibration_only: "仅配置标定",
};
const debugReplayText = {
  perception_rgb_ok: "RGB 图像正常",
  tf_missing_camera: "相机 TF 断链",
  io_duplicate_do: "I/O 通道重复",
};
const devSkillPresetText = {
  pick_up_object: "抓取",
  place_held_object: "放置",
  observe: "观察",
  press: "按压",
  twist_control: "旋盖 / 旋钮",
  transfer_liquid: "倒液 / 转液",
  weigh: "称重",
  pump_control: "泵控制",
};
const devHardwarePresetText = {
  gripper: "夹爪",
  pump: "泵",
  valve: "阀",
  camera: "深度相机",
  lidar: "激光雷达",
  scale: "电子秤",
  linear_slide: "直线滑轨",
};
const DEV_SKILL_PRESETS = {
  pick_up_object: {
    name: "pick_up_object",
    description: "抓取指定物体。",
    owner: "arm",
    actionTemplate: "pick_up_object",
    roles: ["movable"],
    noTeaching: true,
    phases: [],
    argsSchema: {},
    defaultArgs: {},
    preconditions: [],
    unsupportedRequests: [],
  },
  place_held_object: {
    name: "place_held_object",
    description: "将当前持有物体放置到目标位置。",
    owner: "arm",
    actionTemplate: "place_held_object",
    roles: ["place_target", "surface"],
    noTeaching: true,
    phases: [],
    argsSchema: {},
    defaultArgs: {},
    preconditions: [{"type":"robot_holding","arg":"held"}],
    unsupportedRequests: [],
  },
  observe: {
    name: "observe",
    description: "观察目标物体或区域并返回感知结果。",
    owner: "camera",
    actionTemplate: "observe",
    roles: [],
    targetOptional: true,
    noTeaching: true,
    phases: [],
    argsSchema: {},
    defaultArgs: {},
    preconditions: [],
    unsupportedRequests: [],
  },
  press: {
    name: "press",
    description: "对按钮、开关或表面执行按压动作。",
    owner: "arm",
    actionTemplate: "press",
    roles: ["button", "switch"],
    noTeaching: false,
    phases: ["press_approach_pose", "press_pose", "press_retract_pose"],
    argsSchema: {"force_n":{"type":"number","required":false}},
    defaultArgs: {"force_n": 5},
    preconditions: [],
    unsupportedRequests: [],
  },
  twist_control: {
    name: "twist_control",
    description: "围绕目标轴线旋转，用于旋盖或旋钮。",
    owner: "arm",
    actionTemplate: "twist_control",
    roles: ["closure"],
    noTeaching: false,
    phases: ["twist_approach_pose", "twist_pose", "twist_retract_pose"],
    argsSchema: {"angle_deg":{"type":"number","required":false}},
    defaultArgs: {"angle_deg": 90},
    preconditions: [],
    unsupportedRequests: ["torque-limited cap opening"],
  },
  transfer_liquid: {
    name: "transfer_liquid",
    description: "在容器之间转移液体。",
    owner: "arm",
    actionTemplate: "transfer_liquid",
    roles: ["liquid_container"],
    noTeaching: false,
    phases: ["transfer_approach_pose", "pour_pose", "transfer_retract_pose"],
    argsSchema: {"volume_ml":{"type":"number","required":false}},
    defaultArgs: {},
    preconditions: [],
    unsupportedRequests: [],
  },
  weigh: {
    name: "weigh",
    description: "读取外部电子秤或称重服务的数值。",
    owner: "external_device",
    actionTemplate: "weigh",
    roles: [],
    targetOptional: true,
    noTeaching: true,
    phases: [],
    argsSchema: {},
    defaultArgs: {},
    preconditions: [],
    unsupportedRequests: [],
  },
  pump_control: {
    name: "pump_control",
    description: "控制泵或阀执行定量/定时动作。",
    owner: "external_device",
    actionTemplate: "pump_control",
    roles: ["liquid_container"],
    noTeaching: true,
    phases: [],
    argsSchema: {"duration_ms":{"type":"number","required":false}},
    defaultArgs: {"duration_ms": 300},
    preconditions: [],
    unsupportedRequests: [],
  },
};
const DEV_HARDWARE_PRESETS = {
  gripper: {
    name: "openarm_grippers",
    hardwareType: "gripper",
    integration: "ros",
    connection: {
      "left_action": "/left_gripper_controller/gripper_cmd",
      "right_action": "/right_gripper_controller/gripper_cmd"
    },
    safety: {"requires_confirmation": true},
    calibration: {
      "left_tcp": "openarm_left_hand_tcp",
      "right_tcp": "openarm_right_hand_tcp"
    },
    capability: {"control_set": "arm", "operations": ["open", "close", "set_position"]},
    newCoreAction: false,
  },
  pump: {
    name: "pump_1",
    hardwareType: "io_device",
    integration: "digital_io",
    connection: {"channel": 2, "on_value": 1, "off_value": 0},
    safety: {"max_pulse_ms": 5000},
    calibration: {},
    capability: {"operations": ["on", "off", "pulse_on"]},
    newCoreAction: false,
  },
  valve: {
    name: "valve_1",
    hardwareType: "io_device",
    integration: "digital_io",
    connection: {"channel": 3, "open_value": 1, "close_value": 0},
    safety: {"max_pulse_ms": 5000},
    calibration: {},
    capability: {"operations": ["open", "close", "pulse_open"]},
    newCoreAction: false,
  },
  camera: {
    name: "depth_camera_1",
    hardwareType: "camera",
    integration: "perception_provider",
    connection: {"rgb_topic": "/camera/color/image_raw", "depth_topic": "/camera/depth/image_rect_raw", "camera_info_topic": "/camera/color/camera_info"},
    safety: {},
    calibration: {"parent_frame": "openarm_body_link0", "child_frame": "camera_link"},
    capability: {"operations": ["capture_rgb", "capture_depth", "camera_intrinsics"]},
    newCoreAction: false,
  },
  lidar: {
    name: "lidar_1",
    hardwareType: "perception",
    integration: "ros",
    connection: {"scan_topic": "/scan", "point_cloud_topic": "/points"},
    safety: {},
    calibration: {"frame": "laser_frame"},
    capability: {"operations": ["scan", "point_cloud", "frame"]},
    newCoreAction: false,
  },
  scale: {
    name: "scale_1",
    hardwareType: "external_device",
    integration: "provider",
    connection: {"port": "/dev/ttyUSB0"},
    safety: {},
    calibration: {},
    capability: {"provider": "external_scale_provider", "operations": ["weigh"]},
    newCoreAction: true,
  },
  linear_slide: {
    name: "linear_slide_1",
    hardwareType: "linear_slide",
    integration: "executor",
    connection: {"service_name": "/linear_slide/move"},
    safety: {"max_relative_translation_m": 0.05},
    calibration: {"axis": "x", "parent_frame": "openarm_body_link0"},
    capability: {"operations": ["move_relative", "home"]},
    newCoreAction: true,
  },
};
const debugCheckText = {
  "check-startup": "启动就绪检查",
  "check-preflight": "运行依赖检查",
  "check-profile-all": "全量配置检查",
  "check-calibration": "标定检查",
  "check-smoke": "接口检查",
  "check-run-all": "完整检查",
};
const debugRosAllText = {
  topic: "查看全部",
  service: "查看全部",
  action: "查看全部",
  node: "查看全部",
};
const debugStatusTargetText = {
  all: "全部",
  agent: "Agent",
  ros: "ROS",
  recorder: "示教器",
  perception: "感知模块",
  profiles: "配置文件",
};
const debugLogLinesText = {
  20: "最近 20 条",
  50: "最近 50 条",
  100: "最近 100 条",
  200: "最近 200 条",
};
const debugToolArmText = {
  right: "右臂",
  left: "左臂",
};
const debugToolJogModeText = {
  joint: "关节",
  cartesian: "笛卡尔",
};
const debugToolJogAxisText = {
  j1_pos: "J1 +",
  j1_neg: "J1 -",
  j2_pos: "J2 +",
  j2_neg: "J2 -",
  j3_pos: "J3 +",
  j3_neg: "J3 -",
  j4_pos: "J4 +",
  j4_neg: "J4 -",
  j5_pos: "J5 +",
  j5_neg: "J5 -",
  j6_pos: "J6 +",
  j6_neg: "J6 -",
  j7_pos: "J7 +",
  j7_neg: "J7 -",
  x_pos: "X +",
  x_neg: "X -",
  y_pos: "Y +",
  y_neg: "Y -",
  z_pos: "Z +",
  z_neg: "Z -",
  roll_pos: "Roll +",
  roll_neg: "Roll -",
  pitch_pos: "Pitch +",
  pitch_neg: "Pitch -",
  yaw_pos: "Yaw +",
  yaw_neg: "Yaw -",
};
const debugToolDropdownText = {
  "debug-tool-jog-arm": debugToolArmText,
  "debug-tool-jog-mode": debugToolJogModeText,
  "debug-tool-jog-axis": debugToolJogAxisText,
  "debug-tool-hardware-target": {},
  "debug-tool-hardware-action": {},
};
const debugToolDropdownIds = [
  "debug-tool-jog-arm",
  "debug-tool-jog-mode",
  "debug-tool-jog-axis",
  "debug-tool-hardware-target",
  "debug-tool-hardware-action",
];
const STORAGE_KEYS = {
  activeMode: "robotConsoleActiveMode",
  usagePanel: "robotConsoleUsagePanel",
  developmentPanel: "robotConsoleDevelopmentPanel",
  debugPanel: "robotConsoleDebugPanel",
  developmentDrafts: "robotConsoleDevelopmentDrafts",
};
const VALID_MODES = new Set(["usage", "development", "debug"]);
const VALID_USAGE_PANELS = new Set(["scene", "run"]);
const VALID_DEVELOPMENT_PANELS = new Set(["skill", "hardware"]);
const DEBUG_PANEL_ALIASES = {
  status: "diagnostic",
  tool: "hardware",
};
const VALID_DEBUG_PANELS = new Set(["diagnostic", "interface", "hardware", "perception", "motion", "task"]);

function selectedValues(id) {
  return [...($(id)?.querySelectorAll("input:checked") || [])].map((input) => input.value);
}

function value(id) {
  return ($(id)?.value || "").trim();
}

function numberValue(id) {
  const raw = value(id);
  if (!raw) return null;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : null;
}

function bool(id) {
  return !!$(id)?.checked;
}

function listValue(id) {
  return value(id)
    .split(/[\n,]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function defaultModelOutputDir() {
  const objectName = value("object-name");
  return value("model-output") || (objectName ? `outputs/object_modeling/${objectName}` : "");
}

function queryObjectName() {
  return value("object-query");
}

function updateMultiSummary(containerId, summaryId, placeholder) {
  const selected = selectedValues(containerId);
  const summary = $(summaryId);
  if (!summary) return;
  if (!selected.length) {
    summary.textContent = placeholder;
    summary.classList.add("is-placeholder");
  } else if (selected.length <= 2) {
    summary.textContent = selected.join(", ");
    summary.classList.remove("is-placeholder");
  } else {
    summary.textContent = `已选 ${selected.length} 项`;
    summary.classList.remove("is-placeholder");
  }
}

function renderMultiOptions(containerId, summaryId, values, placeholder) {
  const container = $(containerId);
  if (!container) return;
  container.textContent = "";
  if (!values.length) {
    const empty = document.createElement("div");
    empty.className = "multi-option";
    empty.textContent = "暂无选项";
    container.appendChild(empty);
    updateMultiSummary(containerId, summaryId, placeholder);
    return;
  }
  values.forEach((value) => {
    const label = document.createElement("label");
    label.className = "multi-option";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = value;
    input.addEventListener("change", () => {
      if (containerId === "dev-skill-roles-options") {
        syncDevSkillRolesSelection(input);
      }
      updateMultiSummary(containerId, summaryId, placeholder);
      if (containerId === "object-roles-options" || containerId === "object-skills-options") {
        renderObjectSupplementFields(false);
      }
    });
    label.appendChild(input);
    label.appendChild(document.createTextNode(value));
    container.appendChild(label);
  });
  updateMultiSummary(containerId, summaryId, placeholder);
}

function renderFieldDropdownOptions(menuId, datasetKey, values, selected, emptyText) {
  const menu = $(menuId);
  if (!menu) return;
  menu.textContent = "";
  if (!values.length) {
    const empty = document.createElement("div");
    empty.className = "field-dropdown-empty";
    empty.textContent = emptyText;
    menu.appendChild(empty);
    return;
  }
  values.forEach((value) => {
    const option = document.createElement("button");
    option.className = "field-dropdown-option";
    option.type = "button";
    option.role = "option";
    option.textContent = value;
    option.dataset[datasetKey] = value;
    option.setAttribute("aria-selected", value === selected ? "true" : "false");
    menu.appendChild(option);
  });
}

function renderObjectQueryOptions(objects) {
  state.objects = Array.isArray(objects) ? objects.filter(Boolean) : [];
  const current = value("object-query");
  const selected = state.objects.includes(current) ? current : "";
  renderFieldDropdownOptions("object-query-menu", "objectQueryOption", state.objects, selected, "暂无物体");
  if (value("object-query-mode") === "single") {
    selectObjectQuery(selected);
  } else {
    selectObjectQueryMode("all");
  }
}

function renderDevSkillTemplateOptions(actionTemplates) {
  const values = Array.isArray(actionTemplates) ? actionTemplates.filter(Boolean) : [];
  const current = value("dev-skill-template");
  const selected = values.includes(current) ? current : "";
  renderFieldDropdownOptions("dev-skill-template-menu", "devSkillTemplateOption", values, selected, "暂无动作模版");
  selectDevSkillTemplate(selected, false);
}

async function loadOptionLists() {
  const payload = await api("/api/options");
  if (!payload.ok) {
    writeOutput(payload, "error");
    return;
  }
  renderMultiOptions("object-roles-options", "object-roles-summary", payload.roles || [], "选择");
  renderMultiOptions("object-skills-options", "object-skills-summary", payload.skills || [], "选择");
  const devSkillRoles = [
    DEV_NO_TARGET_OPTION,
    ...(payload.roles || []).filter((role) => role !== DEV_NO_TARGET_OPTION),
  ];
  renderMultiOptions("dev-skill-roles-options", "dev-skill-roles-summary", devSkillRoles, "选择");
  state.actionTemplateArgSchemas = payload.actionTemplateArgSchemas || {};
  renderDevSkillTemplateOptions(payload.actionTemplates || []);
  renderObjectQueryOptions(payload.objects || []);
}

function syncDevSkillArgsFromTemplate() {
  const template = value("dev-skill-template");
  const schema = state.actionTemplateArgSchemas[template];
  const input = $("dev-skill-args");
  if (!input || !schema) return;
  const current = input.value.trim();
  if (current && current !== "{}") return;
  input.value = JSON.stringify(schema, null, 2);
}

function syncDevSkillRolesSelection(changedInput) {
  const inputs = [...($("dev-skill-roles-options")?.querySelectorAll("input") || [])];
  if (!changedInput?.checked) return;
  if (changedInput.value === DEV_NO_TARGET_OPTION) {
    inputs.forEach((input) => {
      if (input.value !== DEV_NO_TARGET_OPTION) input.checked = false;
    });
    return;
  }
  inputs.forEach((input) => {
    if (input.value === DEV_NO_TARGET_OPTION) input.checked = false;
  });
}

function devSkillRoleSelections() {
  return selectedValues("dev-skill-roles-options");
}

function devSkillTargetOptional() {
  return devSkillRoleSelections().includes(DEV_NO_TARGET_OPTION);
}

function devSkillSelectedRoles() {
  return devSkillRoleSelections().filter((role) => role !== DEV_NO_TARGET_OPTION);
}

function devSkillNeedsTeaching() {
  return bool("dev-skill-needs-teaching");
}

function syncDevSkillTeachingState() {
  const needsTeaching = devSkillNeedsTeaching();
  const container = $("dev-skill-teaching-fields");
  if (container) {
    container.classList.toggle("is-disabled", !needsTeaching);
    container.setAttribute("aria-disabled", needsTeaching ? "false" : "true");
  }
  DEV_TEACHING_FIELD_IDS.forEach((id) => {
    const input = $(id);
    if (input) input.disabled = !needsTeaching;
  });
}

function setOutputState(state = "neutral") {
  const panel = document.querySelector(".output-panel");
  if (!panel) return;
  panel.classList.remove("is-running", "is-success", "is-error");
  if (state !== "neutral") panel.classList.add(`is-${state}`);
}

function setHeaderRobotStatus(id, stateValue, title) {
  const element = $(id);
  if (!element) return;
  element.dataset.state = stateValue;
  element.title = title;
}

function updateHeaderRobotStatus(payload) {
  const data = payload?.data || {};
  if (!payload?.ok) {
    setHeaderRobotStatus("status-machine", "error", "真机未连接或状态读取失败");
    setHeaderRobotStatus("status-enabled", "error", "使能状态读取失败");
    return;
  }
  const machineReady = !!data.drivers_ready;
  const enabled = !!data.enabled && ["teach", "autonomous"].includes(data.mode);
  setHeaderRobotStatus(
    "status-machine",
    machineReady ? "active" : "idle",
    machineReady ? "真机已上电，硬件驱动已就绪" : "真机驱动未就绪",
  );
  setHeaderRobotStatus(
    "status-enabled",
    enabled ? "active" : "idle",
    enabled ? "机器人已使能" : "机器人未使能",
  );
}

async function loadHeaderRobotStatus() {
  try {
    const payload = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: "robot-system-status", args: {} }),
    });
    updateHeaderRobotStatus(payload);
    updateRobotHardwareStatus(payload);
  } catch {
    const failedPayload = { ok: false };
    updateHeaderRobotStatus(failedPayload);
    updateRobotHardwareStatus(failedPayload);
  }
}

function outputTimestamp() {
  return new Date().toLocaleTimeString("zh-CN", { hour12: false });
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function escapeRegExp(value) {
  return String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

const OUTPUT_KEYWORDS = [
  "系统提示",
  "查询结果",
  "查询条件",
  "查询完成",
  "查询中",
  "物体查询",
  "物体录入",
  "录入成功",
  "保存成功",
  "保存失败",
  "上传成功",
  "上传失败",
  "上传中",
  "建模中",
  "建模完成",
  "建模失败",
  "入库中",
  "入库完成",
  "入库失败",
  "识别位姿中",
  "位姿识别完成",
  "录制中",
  "动作录制完成",
  "记录示教点中",
  "已记录当前示教点",
  "保存示教数据中",
  "示教数据已保存",
  "运行预检中",
  "运行预检通过",
  "任务执行中",
  "任务已完成",
  "规划中",
  "规划完成",
  "检查结果",
  "需要关注",
  "关键信息",
  "下一步",
  "物体ID",
  "配置检查",
];
const OUTPUT_KEYWORD_PATTERN = new RegExp(OUTPUT_KEYWORDS.map((keyword) => escapeRegExp(escapeHtml(keyword))).join("|"), "g");

function highlightOutputKeywords(line) {
  return escapeHtml(line).replace(OUTPUT_KEYWORD_PATTERN, '<span class="output-keyword">$&</span>');
}

function formatInteractiveOutput(payload, outputState = "neutral") {
  let text = typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
  if (!text) return "";
  if (["running", "error"].includes(outputState) && !text.startsWith("系统提示")) {
    text = `系统提示：${text}`;
  }
  const time = outputTimestamp();
  return text.split("\n").map((line) => {
    if (!line.trim()) return '<span class="output-spacer" aria-hidden="true"></span>';
    return [
      '<span class="output-line">',
      `<span class="output-time">[${escapeHtml(time)}]</span>`,
      `<span class="output-message">${highlightOutputKeywords(line)}</span>`,
      "</span>",
    ].join("");
  }).join("");
}

function writeOutput(payload, outputState = "neutral") {
  setOutputState(outputState);
  const output = $("output");
  if (state.activeMode === "debug") {
    output.textContent = typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
    return;
  }
  output.innerHTML = formatInteractiveOutput(payload, outputState);
}

function clearRightPanelDisplay() {
  setOutputState("neutral");
  const output = $("output");
  if (output) output.textContent = "";
  clearDebugVisualization();
  clearPendingPlanReview();
}

function debugStatusTime() {
  return new Date().toLocaleTimeString("zh-CN", { hour12: false });
}

function setDebugCardStatus(id, text, ok = true) {
  const el = $(id);
  if (!el) return;
  el.textContent = `${text} · ${debugStatusTime()}`;
  el.classList.toggle("is-ok", ok);
  el.classList.toggle("is-error", !ok);
}

function updateDebugCardStatus(command, payload) {
  const ok = payload?.ok !== false;
  const data = payload?.data || {};
  const failText = payload?.message || "失败";
  if (command === "debug-live-overview") return setDebugCardStatus("debug-live-overview-status", ok ? "已刷新" : failText, ok);
  if (command === "debug-report-generate") return setDebugCardStatus("debug-report-status", ok ? `已生成 ${data.session_id || ""}`.trim() : failText, ok);
  if (["debug-session-start", "debug-session-snapshot", "debug-session-list"].includes(command)) return setDebugCardStatus("debug-session-status", ok ? "已更新" : failText, ok);
  if (["debug-protocol-view", "debug-replay-list", "debug-replay-load", "debug-error-classify"].includes(command)) return setDebugCardStatus("debug-replay-status", ok ? "已更新" : failText, ok);
  if (command === "debug-tool-io-monitor") return setDebugCardStatus("debug-io-monitor-status", ok ? `已刷新 ${Array.isArray(data.io) ? data.io.length : 0} 路` : failText, ok);
  if (command === "debug-tool-hardware") return setDebugCardStatus("debug-hardware-control-status", ok ? "已执行" : failText, ok);
  if (command === "debug-tool-io-history") return setDebugCardStatus("debug-io-history-status", ok ? `已查看 ${Array.isArray(data.history) ? data.history.length : 0} 条` : failText, ok);
  if (command === "debug-interface-perception") return setDebugCardStatus("debug-interface-perception-status", ok ? "已查看" : failText, ok);
  if (["debug-perception-tf", "debug-perception-tf-tree", "debug-perception-tf-frames"].includes(command)) return setDebugCardStatus("debug-tf-status", ok ? "已更新" : failText, ok);
  if (command === "debug-perception-visual") return setDebugCardStatus("debug-perception-visual-status", ok ? "已查看" : failText, ok);
  if (command === "debug-motion-state") return setDebugCardStatus("debug-motion-state-status", ok ? "已刷新" : failText, ok);
  if (command === "debug-tool-jog") return setDebugCardStatus("debug-jog-status", ok ? "已点动" : failText, ok);
  if (command === "debug-tool-point-save") return setDebugCardStatus("debug-point-save-status", ok ? "已记录" : failText, ok);
  if (command === "debug-tool-point-move") return setDebugCardStatus("debug-point-move-status", ok ? "已执行" : failText, ok);
}

function clearDebugVisualization() {
  const body = $("debug-visual-body");
  if (!body) return;
  body.innerHTML = '<div class="debug-visual-empty">点击感知、TF、运动、I/O 或任务链路调试后，这里显示图像/图形化结果。</div>';
  $("debug-visual-panel")?.classList.remove("is-error");
}

function setDebugVisualization(html) {
  const body = $("debug-visual-body");
  if (!body) return;
  body.innerHTML = html;
  $("debug-visual-panel")?.classList.remove("is-error");
}

function setDebugVisualizationError(command, payload) {
  const message = payload?.message || "命令失败";
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">调试异常</div>
        <div class="debug-viz-meta">${debugVizChip("命令", command)}${debugVizChip("状态", "failed")}</div>
      </div>
      <div class="debug-viz-preview">
        <div>
          <div>${escapeHtml(message)}</div>
          <div class="debug-timeline-step-text">查看下方调试终端获得原始错误和下一步诊断信息。</div>
        </div>
      </div>
    </div>
  `);
  $("debug-visual-panel")?.classList.add("is-error");
}

function updateRightPanelLayout() {
  const shell = document.querySelector(".output-shell");
  const visualPanel = $("debug-visual-panel");
  if (!shell) return;
  const isDebug = state.activeMode === "debug";
  shell.classList.toggle("is-output-expanded", !isDebug && state.outputExpanded);
  shell.classList.toggle("is-visual-expanded", isDebug && state.debugVisualExpanded);
  shell.classList.toggle("is-terminal-expanded", isDebug && state.debugTerminalExpanded);
  visualPanel?.classList.toggle("is-expanded", isDebug && state.debugVisualExpanded);

  const visualLabel = $("toggle-debug-visual")?.querySelector("span");
  if (visualLabel) visualLabel.textContent = isDebug && state.debugVisualExpanded ? "收起" : "展开";
  const outputLabel = $("toggle-output-window")?.querySelector("span");
  if (outputLabel) outputLabel.textContent = (isDebug ? state.debugTerminalExpanded : state.outputExpanded) ? "收起" : "展开";
}

function toggleDebugVisualization() {
  state.debugVisualExpanded = !state.debugVisualExpanded;
  if (state.debugVisualExpanded) state.debugTerminalExpanded = false;
  updateRightPanelLayout();
}

function toggleOutputWindow() {
  if (state.activeMode === "debug") {
    state.debugTerminalExpanded = !state.debugTerminalExpanded;
    if (state.debugTerminalExpanded) state.debugVisualExpanded = false;
  } else {
    state.outputExpanded = !state.outputExpanded;
  }
  updateRightPanelLayout();
}

function debugVizChip(label, value) {
  const text = value === undefined || value === null || value === "" ? "-" : String(value);
  return `<span class="debug-viz-chip">${escapeHtml(label)}：${escapeHtml(text)}</span>`;
}

function renderDebugVisualization(command, payload, args = {}) {
  if (state.activeMode !== "debug" || !payload) return;
  if (payload.ok === false) return setDebugVisualizationError(command, payload);
  const data = payload.data || {};
  const renderer = debugVisualizationRenderers[command];
  if (renderer) return renderer(command, data, args);
  return renderGenericDebugVisualization(command, payload, args);
}

function debugVizValue(value) {
  if (value === undefined || value === null || value === "") return "-";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function debugVizRow(left, middle, right) {
  return `<div class="debug-viz-row"><span>${escapeHtml(debugVizValue(left))}</span><span class="debug-viz-arrow">${escapeHtml(debugVizValue(middle))}</span><span>${escapeHtml(debugVizValue(right))}</span></div>`;
}

function debugRowsFromItems(items, middleFallback = "·") {
  if (!Array.isArray(items)) return [];
  return items.map((item, index) => {
    if (!item || typeof item !== "object") return debugVizRow(index + 1, middleFallback, item);
    const left = item.name || item.label || item.id || item.topic || item.service || item.action || item.command || item.path || `#${index + 1}`;
    const middle = item.status || item.kind || item.type || item.state || item.result || item.count || middleFallback;
    const right = item.message || item.detail || item.value || item.description || item.latest_message || item.timestamp || item.item || "";
    return debugVizRow(left, middle, right);
  });
}

function firstDebugArray(data, keys) {
  for (const key of keys) {
    if (Array.isArray(data?.[key])) return { key, items: data[key] };
  }
  return { key: "", items: [] };
}

function renderGenericDebugVisualization(command, payload, args = {}) {
  const data = payload?.data || {};
  const summaryRows = debugCommandSummary(command, payload).map((line, index) => debugVizRow(index + 1, "摘要", line));
  const { key, items } = firstDebugArray(data, [
    "overview",
    "connections",
    "interfaces",
    "checks",
    "safety",
    "runtime",
    "machine",
    "logs",
    "items",
    "frames",
    "diagnostics",
    "errors",
    "motion",
    "io",
    "history",
  ]);
  const itemRows = debugRowsFromItems(items, key || "·");
  const tfRows = data.tf && typeof data.tf === "object"
    ? [debugVizRow(`${data.tf.source || "-"} -> ${data.tf.target || "-"}`, data.tf.status || "TF", data.tf.message || "")]
    : [];
  const diagnosticRows = Array.isArray(data.diagnostics) && key !== "diagnostics"
    ? data.diagnostics.map((item, index) => debugVizRow(index + 1, "诊断", item))
    : [];
  const rows = [...summaryRows, ...tfRows, ...itemRows, ...diagnosticRows].join("");
  const meta = [
    debugVizChip("状态", payload?.ok === false ? "failed" : "ok"),
    debugVizChip("命令", command),
    key ? debugVizChip("字段", key) : "",
  ].join("");
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">调试结果</div>
        <div class="debug-viz-meta">${meta}</div>
      </div>
      <div class="debug-viz-grid">${rows || debugVizRow("结果", "data", JSON.stringify(data || args || {}, null, 2))}</div>
    </div>
  `);
}

function renderPerceptionVisualization(data) {
  const item = data.visualization || {};
  const type = String(item.type || "");
  const previewClass = type.includes("depth") ? "is-depth" : type.includes("scan") ? "is-lidar" : type.includes("point") ? "is-points" : "";
  const title = item.label || "感知可视化";
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">${escapeHtml(title)}</div>
        <div class="debug-viz-meta">
          ${debugVizChip("状态", item.status)}
          ${debugVizChip("类型", item.type)}
        </div>
      </div>
      <div class="debug-viz-preview ${previewClass}">
        <div>
          <div>${escapeHtml(typeLabel(type))}</div>
          <div class="debug-timeline-step-text">${escapeHtml(item.topic || item.message || "等待真实数据流接入")}</div>
        </div>
      </div>
      <div class="debug-viz-meta" style="margin-top: 8px;">
        ${debugVizChip("topic", item.topic)}
        ${debugVizChip("frame", item.frame_id)}
        ${debugVizChip("时间", item.timestamp)}
        ${debugVizChip("频率", item.frequency_hz === null ? "待接入" : item.frequency_hz)}
        ${debugVizChip("延迟", item.latency_ms === null ? "待接入" : item.latency_ms)}
      </div>
    </div>
  `);
}

function typeLabel(type) {
  return {
    rgb_image: "RGB 图像预览",
    depth_image: "深度图像预览",
    laser_scan: "激光雷达 Scan 预览",
    point_cloud: "点云预览",
  }[type] || "数据预览";
}

function renderTfTreeVisualization(data) {
  const edges = Array.isArray(data.edges) ? data.edges.slice(0, 9) : [];
  const frames = Array.isArray(data.frames) ? data.frames : [];
  const svgHeight = Math.max(180, 42 + edges.length * 34);
  const edgeSvg = edges.length ? edges.map((edge, index) => {
    const y = 34 + index * 34;
    const parent = escapeHtml(edge.parent || "-");
    const child = escapeHtml(edge.child || "-");
    return `
      <line x1="150" y1="${y}" x2="270" y2="${y}" stroke="#c7c7cc" stroke-width="1.4" marker-end="url(#tfArrow)" />
      <rect x="18" y="${y - 12}" width="124" height="24" rx="6" fill="#f5f5f7" stroke="#d2d2d7" />
      <text x="80" y="${y + 4}" text-anchor="middle" font-size="10" fill="#324155">${parent}</text>
      <rect x="278" y="${y - 12}" width="124" height="24" rx="5" fill="#fff" stroke="#cbd8e6" />
      <text x="340" y="${y + 4}" text-anchor="middle" font-size="10" fill="#101820">${child}</text>
    `;
  }).join("") : `<text x="210" y="92" text-anchor="middle" font-size="12" fill="#667386">暂无可推断 TF 边，先刷新 Frame 或检查配置</text>`;
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">TF 树</div>
        <div class="debug-viz-meta">
          ${debugVizChip("Frame", frames.length)}
          ${debugVizChip("边", Array.isArray(data.edges) ? data.edges.length : 0)}
          ${debugVizChip("来源", data.source)}
        </div>
      </div>
      <svg class="debug-tf-svg" viewBox="0 0 420 ${svgHeight}" role="img" aria-label="TF 树">
        <defs>
          <marker id="tfArrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill="#c7c7cc"></path>
          </marker>
        </defs>
        ${edgeSvg}
      </svg>
    </div>
  `);
}

function renderTaskTraceVisualization(data) {
  const stages = Array.isArray(data.stages) ? data.stages : [];
  const cards = stages.map((stage) => `
    <div class="debug-timeline-step">
      <div class="debug-timeline-step-title">${escapeHtml(stage.stage || "-")}</div>
      <div class="debug-timeline-step-text">输入：${escapeHtml(stage.input || "-")}</div>
      <div class="debug-timeline-step-text">输出：${escapeHtml(stage.output || "-")}</div>
      <div class="debug-viz-chip">${escapeHtml(stage.provider || "-")}</div>
    </div>
  `).join("");
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">任务链路</div>
        <div class="debug-viz-meta">${debugVizChip("任务", data.instruction)}</div>
      </div>
      <div class="debug-timeline">${cards}</div>
    </div>
  `);
}

function renderMotionVisualization(command, data) {
  const items = Array.isArray(data.motion) ? data.motion : [];
  const point = data.point || data.point_move || {};
  const rows = items.map((item) => `
    <div class="debug-viz-row"><span>${escapeHtml(item.name || "-")}</span><span class="debug-viz-arrow">·</span><span>${escapeHtml(item.message || item.status || "-")}</span></div>
  `).join("");
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">运动调试</div>
        <div class="debug-viz-meta">
          ${debugVizChip("命令", command)}
          ${debugVizChip("点位", point.name)}
          ${debugVizChip("机械臂", point.arm)}
        </div>
      </div>
      <div class="debug-viz-grid">${rows || '<div class="debug-visual-empty">暂无运动状态数据。</div>'}</div>
    </div>
  `);
}

function renderIoVisualization(command, data) {
  const rows = Array.isArray(data.io) ? data.io : [];
  const history = Array.isArray(data.history) ? data.history : [];
  const target = data.target || {};
  const content = rows.length ? rows.map((item) => `
    <div class="debug-viz-row"><span>${escapeHtml(item.label || item.id || "-")}</span><span class="debug-viz-arrow">DO${escapeHtml(item.channel ?? "-")}</span><span>${escapeHtml(item.state || "-")}</span></div>
  `).join("") : history.length ? history.slice(-6).map((item) => `
    <div class="debug-viz-row"><span>${escapeHtml(item.time || "-")}</span><span class="debug-viz-arrow">${item.ok ? "OK" : "FAIL"}</span><span>${escapeHtml(item.command || "-")}</span></div>
  `).join("") : `<div class="debug-viz-row"><span>${escapeHtml(target.label || "I/O")}</span><span class="debug-viz-arrow">${escapeHtml(data.action || command)}</span><span>${escapeHtml(data.tool || "无记录")}</span></div>`;
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">I/O 调试</div>
        <div class="debug-viz-meta">${debugVizChip("命令", command)}${debugVizChip("记录", history.length || rows.length || "-")}</div>
      </div>
      <div class="debug-viz-grid">${content}</div>
    </div>
  `);
}

function renderReportVisualization(data) {
  const sections = Array.isArray(data.sections) ? data.sections : [];
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">调试报告</div>
        <div class="debug-viz-meta">${debugVizChip("模块", sections.length)}</div>
      </div>
      <div class="debug-viz-preview">
        <div>
          <div>报告已生成</div>
          <div class="debug-timeline-step-text">${escapeHtml(data.report_path || "-")}</div>
        </div>
      </div>
    </div>
  `);
}

function renderSessionVisualization(command, data) {
  const session = data.session || data.snapshot || {};
  const sessions = Array.isArray(data.sessions) ? data.sessions : [];
  const rows = sessions.length ? sessions.slice(0, 6).map((item) => `
    <div class="debug-viz-row"><span>${escapeHtml(item.session_id || "-")}</span><span class="debug-viz-arrow">${escapeHtml(item.snapshot_count ?? 0)} 快照</span><span>${escapeHtml(item.started_at || "-")}</span></div>
  `).join("") : `
    <div class="debug-viz-row"><span>${escapeHtml(session.session_id || "-")}</span><span class="debug-viz-arrow">${escapeHtml(session.snapshot_id || command)}</span><span>${escapeHtml(session.path || "-")}</span></div>
  `;
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">调试 Session</div>
        <div class="debug-viz-meta">${debugVizChip("命令", command)}${debugVizChip("数量", sessions.length || 1)}</div>
      </div>
      <div class="debug-viz-grid">${rows}</div>
    </div>
  `);
}

function renderProtocolVisualization(data) {
  const protocols = data.protocols || {};
  const rows = Object.entries(protocols).map(([key, spec]) => `
    <div class="debug-viz-row"><span>${escapeHtml(key)}</span><span class="debug-viz-arrow">·</span><span>${escapeHtml(spec.purpose || "-")}</span></div>
  `).join("");
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">调试数据协议</div>
        <div class="debug-viz-meta">${debugVizChip("版本", data.version)}${debugVizChip("协议", Object.keys(protocols).length)}</div>
      </div>
      <div class="debug-viz-grid">${rows}</div>
    </div>
  `);
}

function renderReplayListVisualization(data) {
  const replays = Array.isArray(data.replays) ? data.replays : [];
  const rows = replays.map((item) => `
    <div class="debug-viz-row"><span>${escapeHtml(item.label || item.id)}</span><span class="debug-viz-arrow">${escapeHtml(item.command || "-")}</span><span>${escapeHtml(item.id || "-")}</span></div>
  `).join("");
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">Replay 样例</div>
        <div class="debug-viz-meta">${debugVizChip("数量", replays.length)}</div>
      </div>
      <div class="debug-viz-grid">${rows || '<div class="debug-visual-empty">暂无 replay 样例。</div>'}</div>
    </div>
  `);
}

function renderReplayVisualization(data) {
  const replay = data.replay || {};
  const nestedPayload = { ok: true, data: replay.payload || {} };
  renderDebugVisualization(replay.command || "", nestedPayload, {});
}

function renderErrorClassificationVisualization(data) {
  const counts = data.counts || {};
  const errors = Array.isArray(data.errors) ? data.errors : Array.isArray(data.classified) ? data.classified : [];
  const rows = Object.entries(counts).map(([key, count]) => `
    <div class="debug-viz-row"><span>${escapeHtml(key)}</span><span class="debug-viz-arrow">·</span><span>${escapeHtml(count)}</span></div>
  `).join("") || errors.slice(0, 6).map((item) => {
    const c = item.classification || {};
    return `<div class="debug-viz-row"><span>${escapeHtml(c.label || item.command || "-")}</span><span class="debug-viz-arrow">${escapeHtml(item.count ?? "")}</span><span>${escapeHtml(item.latest_message || item.message || "-")}</span></div>`;
  }).join("");
  setDebugVisualization(`
    <div class="debug-viz">
      <div class="debug-viz-head">
        <div class="debug-viz-title">异常分类</div>
        <div class="debug-viz-meta">${debugVizChip("异常", errors.length)}${debugVizChip("分类", Object.keys(counts).length || "-")}</div>
      </div>
      <div class="debug-viz-grid">${rows || '<div class="debug-visual-empty">暂无失败记录。</div>'}</div>
    </div>
  `);
}

const debugVisualizationRenderers = {
  "debug-replay-load": (_command, data) => renderReplayVisualization(data),
  "debug-perception-visual": (_command, data) => renderPerceptionVisualization(data),
  "debug-perception-tf-tree": (_command, data) => renderTfTreeVisualization(data),
  "debug-task-trace": (_command, data) => renderTaskTraceVisualization(data),
  "debug-motion-state": renderMotionVisualization,
  "debug-tool-point-save": renderMotionVisualization,
  "debug-tool-point-move": renderMotionVisualization,
  "debug-tool-io-monitor": renderIoVisualization,
  "debug-tool-io-history": renderIoVisualization,
  "debug-tool-hardware": renderIoVisualization,
  "debug-report-generate": (_command, data) => renderReportVisualization(data),
  "debug-session-start": renderSessionVisualization,
  "debug-session-snapshot": renderSessionVisualization,
  "debug-session-list": renderSessionVisualization,
  "debug-protocol-view": (_command, data) => renderProtocolVisualization(data),
  "debug-replay-list": (_command, data) => renderReplayListVisualization(data),
  "debug-error-classify": (_command, data) => renderErrorClassificationVisualization(data),
  "debug-error-aggregate": (_command, data) => renderErrorClassificationVisualization(data),
};

function formatList(values) {
  return Array.isArray(values) && values.length ? values.join(", ") : "-";
}

function formatObjectMetadataLines(metadata) {
  const lines = [];
  if (!metadata || typeof metadata !== "object") return lines;
  if (metadata.description) lines.push(`补充说明：${metadata.description}`);
  if (metadata.computed_size && typeof metadata.computed_size === "object") {
    const size = metadata.computed_size;
    lines.push(`估计尺寸：长 ${size.x ?? "-"} m，宽 ${size.y ?? "-"} m，高 ${size.z ?? "-"} m`);
  }
  if (metadata.grasp_strategy) lines.push(`抓取方式：${metadata.grasp_strategy}`);
  if (metadata.capacity_ml !== undefined) lines.push(`容量：${metadata.capacity_ml} mL`);
  if (metadata.closure) lines.push(`盖子类型：${metadata.closure}`);
  if (metadata.dispense_mode) lines.push(`转液方式：${metadata.dispense_mode}`);
  const known = new Set(["description", "computed_size", "grasp_strategy", "capacity_ml", "closure", "dispense_mode"]);
  const extraMetadata = Object.fromEntries(
    Object.entries(metadata).filter(([key]) => !known.has(key))
  );
  if (Object.keys(extraMetadata).length) {
    lines.push("其它信息：");
    lines.push(JSON.stringify(extraMetadata, null, 2));
  }
  return lines;
}

function formatUsageObject(payload) {
  const object = payload?.data?.object || payload?.object;
  if (!object) return null;
  return formatUsageObjectItem(object);
}

function formatUsageObjectItem(object, index = null) {
  const title = index === null ? `物体：${object.name || "-"}` : `${index}. ${object.name || "-"}`;
  const lines = [
    title,
    `物体类型（Roles）：${formatList(object.roles)}`,
    `适用技能（Skills）：${formatList(object.skills)}`,
  ];
  const metadata = object.metadata && typeof object.metadata === "object" ? object.metadata : {};
  lines.push(...formatObjectMetadataLines(metadata));
  if (object.mesh_path) lines.push(`模型文件：${object.mesh_path}`);
  if (object.point_cloud_path) lines.push(`点云文件：${object.point_cloud_path}`);
  return lines.join("\n");
}

function formatUsageObjectList(payload) {
  const objects = payload?.data?.details?.objects || payload?.details?.objects || [];
  if (!Array.isArray(objects)) return null;
  if (!objects.length) return "物体查询：所有物体\n\n当前场景还没有录入物体。\n\n下一步：在左侧“物体录入”填写名称、Roles 和 Skills，然后点击“保存”。";
  const lines = ["物体查询：所有物体", `已找到 ${objects.length} 个物体：`];
  lines.push(...objects.map((object, index) => formatUsageObjectItem(object, index + 1)));
  return lines.join("\n\n");
}

function commandArg(argv, flag) {
  if (!Array.isArray(argv)) return "";
  const index = argv.indexOf(flag);
  return index >= 0 ? argv[index + 1] || "" : "";
}

function firstUsefulCommandOutput(payload) {
  const parts = [payload?.stderr, payload?.stdout, payload?.data?.message, payload?.message]
    .filter((part) => typeof part === "string" && part.trim());
  if (!parts.length) return "";
  const text = parts[0].trim().split("\n").filter(Boolean).slice(0, 8).join("\n");
  return text.length > 900 ? `${text.slice(0, 900)}...` : text;
}

function formatCommandFailure(title, payload, fallback = "请检查左侧输入和命令输出后重试。") {
  const lines = [`${title}：${payload?.message || "命令执行失败"}`];
  const useful = firstUsefulCommandOutput(payload);
  if (useful && useful !== payload?.message) {
    lines.push("", "关键信息：", useful);
  }
  lines.push("", "下一步：", fallback);
  return lines.join("\n");
}

function formatUploadResult(file, payload) {
  if (!payload?.ok) {
    return formatCommandFailure("上传失败", payload, "重新选择文件后再点击“上传”。");
  }
  const lines = [
    `上传成功：${file?.name || "文件"}`,
    "",
    "保存位置：",
    payload.path || "-",
  ];
  if (payload.size !== undefined) lines.push("", `文件大小：${payload.size} bytes`);
  if (/\.(mp4|mov|avi|mkv)$/i.test(file?.name || "")) {
    lines.push("", "下一步：", "点击“建模”生成物体模型。");
  } else {
    lines.push("", "下一步：", "如需建模，请上传物体视频；图片素材已保存，可用于后续检查或补充资料。");
  }
  return lines.join("\n");
}

function formatUsageSaveResult(args, payload) {
  const data = payload?.data || payload || {};
  const object = data.object || {};
  const lines = [
    `保存成功：${args.name || data.object_name || object.name || "-"}`,
    "",
    "基本信息：",
    `- 物体类型（Roles）：${formatList(args.roles || object.roles)}`,
    `- 适用技能（Skills）：${formatList(args.skills || object.skills)}`,
  ];
  const metadataLines = formatObjectMetadataLines(object.metadata || args.metadata);
  if (metadataLines.length) lines.push(...metadataLines.map((line) => `- ${line}`));
  if (data.path) lines.push("", "配置文件：", data.path);
  if (data.validation) {
    lines.push("", `配置检查：${data.validation.ok ? "通过" : "未通过，请查看检查输出。"}`);
  }
  lines.push("", "下一步：", "根据下方建议补充尺寸、抓取方式等信息；如果信息已经完整，可以继续物体建模或进入示教。");
  return lines.join("\n");
}

function formatModelResult(command, payload, args = {}) {
  if (!payload?.ok) {
    const title = command === "model-install" ? "入库失败" : "建模失败";
    const fallback = command === "model-install"
      ? "先确认“建模”已完成，且输出目录中存在可入库的模型文件。"
      : "先确认已上传物体视频，并填写了物体名称。";
    return formatCommandFailure(title, payload, fallback);
  }
  if (command === "model-reconstruct") {
    const objectName = args.objectName || commandArg(payload.argv, "--object-name") || "-";
    const outputDir = args.outputDir || commandArg(payload.argv, "--output-dir") || "-";
    const lines = [
      `建模完成：${objectName}`,
      "",
      "输出目录：",
      outputDir,
      "",
      "生成内容：",
      "- 物体模型和点云文件",
      "- 建模过程输出",
      "- 可用于入库的模型数据",
      "",
      "下一步：",
      "检查模型质量后，点击“入库”。",
    ];
    const useful = firstUsefulCommandOutput(payload);
    if (useful) lines.push("", "命令摘要：", useful);
    return lines.join("\n");
  }
  const data = payload?.data || {};
  const objectName = args.objectName || data.object_name || commandArg(payload.argv, "--object-name") || "-";
  const assetRoot = commandArg(payload.argv, "--asset-root") || "";
  const usageProfile = commandArg(payload.argv, "--update-usage-profile") || data.path || "";
  const lines = [
    `入库完成：${objectName}`,
    "",
    "模型已安装到：",
    assetRoot ? `${assetRoot}/${objectName}` : "agent/assets/object_models",
  ];
  if (usageProfile) lines.push("", "usage profile 已更新：", usageProfile);
  lines.push("", "下一步：", "可以在“物体查询”里查看该物体，或进入“示教”录制动作。");
  return lines.join("\n");
}

function statusText(status) {
  const text = {
    ok: "通过",
    skipped: "跳过",
    warn: "需注意",
    fail: "失败",
    error: "错误",
    missing: "缺失",
    timeout: "超时",
    configured: "已配置",
  };
  return text[status] || status || "-";
}

function summarizeChecks(checks) {
  const counts = {};
  checks.forEach((check) => {
    const status = check.status || "-";
    counts[status] = (counts[status] || 0) + 1;
  });
  const order = ["ok", "warn", "skipped", "fail", "error", "missing", "timeout"];
  return order
    .filter((status) => counts[status])
    .map((status) => `${statusText(status)} ${counts[status]} 项`)
    .join("，") || "无检查项";
}

function importantChecks(checks) {
  const priority = new Set(["fail", "error", "missing", "timeout", "warn", "skipped"]);
  return checks.filter((check) => priority.has(check.status)).slice(0, 6);
}

function formatRobotSystemResult(payload) {
  if (!payload?.ok) {
    return formatCommandFailure("整机控制失败", payload, "确认管理服务已启动、CAN0/CAN1/CAN2 已启用，并检查现场安全后重试。");
  }
  const data = payload.data || {};
  const modeLabels = { disabled: "未使能", teach: "示教", autonomous: "自主控制", fault: "模式冲突" };
  const componentLabels = {
    base: "底盘",
    lidar: "激光雷达",
    lidar_tf: "雷达坐标",
    scan: "二维扫描",
    camera: "深度相机",
    camera_mount_tf: "D435安装外参",
    control_authority: "OpenArm机器级控制权威",
    base_to_body_tf: "底盘到机械臂坐标",
    nav2: "Nav2",
    agent: "机器人任务节点",
    base_gate: "底盘控制门",
    slide: "升降轨",
  };
  const running = Object.entries(data.components || {})
    .filter(([, item]) => item?.running)
    .map(([name, item]) => `${componentLabels[name] || name}${item.managed ? "" : "（外部启动）"}`);
  const selfCheck = data.power_on_self_check;
  const lines = [
    ...(selfCheck ? [
      `上电自检：${selfCheck.ok ? "通过" : selfCheck.applicable ? "未通过" : "当前不适用"}`,
      selfCheck.summary || "",
      "",
    ] : []),
    `整机状态：${modeLabels[data.mode] || data.mode || "未知"}`,
    `驱动就绪：${data.drivers_ready ? "是" : "否"}`,
    `机器人使能：${data.enabled ? "是" : "否"}`,
    `运行就绪：${data.runtime_ready ? "是" : "否"}`,
      `自动抓取就绪：${data.grasp_ready ? "是" : "否"}`,
      `D435安装TF：${data.camera_tf_ready ? "就绪" : "未就绪"}`,
  ];
  if (Array.isArray(selfCheck?.checks)) {
    lines.push(
      "",
      "上电检查项：",
      ...selfCheck.checks.map((item) => `- ${item.ok ? "通过" : "失败"}｜${item.name}：${item.detail || ""}`),
    );
  }
  if (data.ros_runtime) {
    lines.push(
      `OpenArm受控意图：${data.ros_runtime.control_authority_intent_ready ? "就绪" : "未就绪"}`,
      `Nav2：${data.ros_runtime.nav2_active && data.ros_runtime.nav2_behavior_actions_ready ? "已激活" : data.ros_runtime.nav2_active ? "相对运动接口未就绪" : data.ros_runtime.nav2_action_ready ? "等待初始位姿" : "未就绪"}`,
      `任务节点：${data.ros_runtime.agent_ready ? "就绪" : "未就绪"}`,
    );
  }
  if (data.capabilities) {
    const labels = {
      arm: "机械臂/夹爪",
      base: "移动底盘",
      slide: "升降轨",
      camera: "深度相机",
      lidar: "激光雷达",
      navigation: "导航",
      digital_io: "外部数字 IO",
    };
    lines.push(
      "",
      "硬件能力：",
      ...Object.entries(data.capabilities).map(([name, item]) =>
        `- ${labels[name] || name}：进程${item?.process_ready ? "就绪" : "未就绪"}，接口${item?.interface_ready ? "就绪" : "未就绪"}`
      ),
    );
  }
  if (running.length) lines.push("", "正在运行：", ...running.map((item) => `- ${item}`));
  if (data.calibration_reason) lines.push("", "相机外参：", data.calibration_reason);
  if (data.foundationpose?.base_url) {
    lines.push("", `感知服务器：${data.foundationpose.base_url}${data.foundationpose.enabled ? "（已启用）" : "（未启用）"}`);
  }
  if (Array.isArray(data.warnings) && data.warnings.length) {
    lines.push("", "注意：", ...data.warnings.map((item) => `- ${item}`));
  }
  if (data.message) lines.push("", data.message);
  return lines.join("\n");
}

function updateRobotSystemState(payload) {
  const data = payload?.data || {};
  updateHeaderRobotStatus(payload);
  updateRobotHardwareStatus(payload);
  if (!state.robotModeSelectionDirty && ["teach", "autonomous"].includes(data.mode)) {
    selectRobotSystemMode(data.mode, false);
  }
}

function syncRobotModeWorkspace() {
  const autonomousWorkspace = $("robot-autonomous-workspace");
  if (autonomousWorkspace) autonomousWorkspace.hidden = false;
}

function setRobotSystemModeDropdownOpen(open) {
  const dropdown = $("robot-system-mode-dropdown");
  const button = $("robot-system-mode-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectRobotSystemMode(_mode, markDirty = true) {
  const input = $("robot-system-mode");
  const button = $("robot-system-mode-button");
  if (input) input.value = "autonomous";
  if (button) button.textContent = "自主控制";
  document.querySelectorAll("[data-robot-system-mode-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.robotSystemModeOption === "autonomous" ? "true" : "false");
  });
  if (markDirty) state.robotModeSelectionDirty = true;
  syncRobotModeWorkspace();
}

function setRobotHardwareStatus(id, text, state) {
  const element = $(id);
  if (!element) return;
  element.textContent = text;
  element.dataset.state = state;
}

function updateRobotHardwareStatus(payload) {
  const data = payload?.data || {};
  const components = data.components || {};
  const rosRuntime = data.ros_runtime || {};
  const capabilities = data.capabilities || {};
  const connected = !!payload?.ok;
  const running = (name) => !!components[name]?.running;
  const capability = (name, field, fallback = false) => {
    const value = capabilities[name]?.[field];
    return typeof value === "boolean" ? value : fallback;
  };
  const armDriverFallback = running("control_authority");
  const armDriver = capability("arm", "process_ready", armDriverFallback);
  const armOnline = capability(
    "arm",
    "interface_ready",
    armDriver && (rosRuntime.arm_hardware_inactive || rosRuntime.arm_hardware_active),
  );
  const armEnabled = !!rosRuntime.arm_hardware_active;
  const baseDriver = capability("base", "process_ready", running("base"));
  const baseOnline = capability("base", "interface_ready", !!rosRuntime.base_odometry_ready);
  const baseGateReady = running("base_gate") && !!components.base?.command_gated;
  const cameraDriver = capability("camera", "process_ready", running("camera"));
  const cameraReady = capability("camera", "interface_ready", !!rosRuntime.camera_rgbd_ready);
  const lidarDriver = capability("lidar", "process_ready", running("lidar") && running("scan"));
  const lidarReady = capability("lidar", "interface_ready", !!rosRuntime.lidar_ready);
  const slideDriver = capability("slide", "process_ready", running("slide"));
  const slideReady = capability(
    "slide",
    "interface_ready",
    !!rosRuntime.slide_action_ready && !!rosRuntime.slide_stop_service_ready && !!rosRuntime.slide_status_service_ready,
  );
  const ioReady = capability("digital_io", "interface_ready", !!rosRuntime.digital_io_command_ready);

  const setBoolean = (id, ok, yes, no) => setRobotHardwareStatus(id, ok ? yes : no, ok ? "ok" : "error");
  setBoolean("robot-hardware-ipc-power", connected, "在线", "未连接");
  setBoolean("robot-hardware-ipc-driver", connected, "管理服务就绪", "管理服务未连接");
  setBoolean("robot-hardware-arm-power", armOnline, "通信正常", "未确认");
  setBoolean("robot-hardware-arm-driver", armDriver, "就绪", "未就绪");
  setRobotHardwareStatus("robot-hardware-arm-enabled", armEnabled ? "已使能" : "未使能", armEnabled ? "ok" : "neutral");
  setBoolean("robot-hardware-gripper-power", armOnline, "通信正常", "未确认");
  setBoolean("robot-hardware-gripper-driver", armDriver, "就绪", "未就绪");
  setRobotHardwareStatus("robot-hardware-gripper-enabled", armEnabled ? "已使能" : "未使能", armEnabled ? "ok" : "neutral");
  setBoolean("robot-hardware-base-power", baseOnline, "通信正常", "未确认");
  setBoolean("robot-hardware-base-driver", baseDriver, "就绪", "未就绪");
  setRobotHardwareStatus("robot-hardware-base-enabled", baseGateReady ? "命令门就绪" : "命令门未就绪", baseGateReady ? "ok" : "neutral");
  setBoolean("robot-hardware-camera-power", cameraReady, "在线", "未确认");
  setBoolean("robot-hardware-camera-driver", cameraDriver, "就绪", "未就绪");
  setRobotHardwareStatus("robot-hardware-camera-enabled", cameraReady ? "采集中" : "未采集", cameraReady ? "ok" : "neutral");
  setBoolean("robot-hardware-lidar-power", lidarReady, "在线", "未确认");
  setBoolean("robot-hardware-lidar-driver", lidarDriver, "就绪", "未就绪");
  setRobotHardwareStatus("robot-hardware-lidar-enabled", lidarReady ? "采集中" : "未采集", lidarReady ? "ok" : "neutral");
  setBoolean("robot-hardware-slide-power", slideReady, "通信正常", "未确认");
  setBoolean("robot-hardware-slide-driver", slideDriver, "就绪", "未就绪");
  setRobotHardwareStatus("robot-hardware-slide-enabled", slideReady ? "可控制" : "不可控制", slideReady ? "ok" : "neutral");
  setBoolean("robot-hardware-io-power", ioReady, "接收端在线", "未确认");
  setBoolean("robot-hardware-io-driver", ioReady, "接口就绪", "未就绪");
  setRobotHardwareStatus("robot-hardware-io-enabled", ioReady ? "可控制" : "不可控制", ioReady ? "ok" : "neutral");
}

function formatAgentRunResult(payload, args = {}) {
  const data = payload?.data || {};
  if (!payload?.ok) {
    const lines = [`任务执行失败：${data.message || payload?.message || "命令执行失败"}`];
    if (data.plan_preview) lines.push("", "计划摘要：", data.plan_preview);
    const feedback = Array.isArray(data.user_feedback) ? data.user_feedback : [];
    if (feedback.length) {
      lines.push("", "反馈：");
      feedback.slice(0, 5).forEach((item) => {
        lines.push(`- ${item.message || JSON.stringify(item)}`);
      });
    } else {
      const useful = firstUsefulCommandOutput(payload);
      if (useful && useful !== payload?.message) lines.push("", "关键信息：", useful);
    }
    lines.push("", "下一步：", "检查任务指令、物体信息、预检结果和现场状态后重试。");
    return lines.join("\n");
  }

  const executed = Array.isArray(data.executed) ? data.executed : [];
  const lines = [
    args.real ? "真机任务已完成" : "任务已完成（非真机执行）",
    "",
    "任务指令：",
    args.instruction || "-",
  ];
  if (data.plan_preview) lines.push("", "计划摘要：", data.plan_preview);
  if (executed.length) lines.push("", `执行步骤：${executed.length} 步`);
  if (data.data_log_path) lines.push("", "数据记录：", data.data_log_path);
  if (data.message) lines.push("", "结果：", data.message);
  lines.push("", "下一步：", args.real ? "确认现场状态；如需继续操作，先重新预检。" : "确认计划和结果无误后，可切换真机执行并确认现场安全。");
  return lines.join("\n");
}

function formatAgentPlanResult(payload, args = {}) {
  const data = payload?.data || {};
  if (!payload?.ok || !data.plan_preview) {
    return formatCommandFailure("规划失败", payload, "检查任务指令、物体信息和运行预检结果后重试。");
  }
  const executable = data.executable !== false;
  const lines = [
    executable ? "规划完成，请校验" : "规划需要反馈",
    "",
    "任务指令：",
    args.instruction || "-",
    "",
    "计划预览：",
    data.plan_preview,
  ];
  const feedback = Array.isArray(data.user_feedback) ? data.user_feedback : [];
  if (feedback.length) {
    lines.push("", "已参考反馈：");
    feedback.slice(-3).forEach((item) => {
      lines.push(`- ${item.feedback || item.message || JSON.stringify(item)}`);
    });
  }
  lines.push(
    "",
    "下一步：",
    executable
      ? "确认计划正确后点击“确认执行”；如果不对，在反馈框写修改意见并点击“提交反馈”。"
      : "在反馈框写清楚希望如何修改，再点击“提交反馈”。"
  );
  return lines.join("\n");
}

function profileReportsFromPayload(payload) {
  const data = payload?.data || payload || {};
  const profiles = data.profiles || data.data?.profiles || [];
  return Array.isArray(profiles) ? profiles : [];
}

function developmentChecksFromPayload(payload) {
  const reports = profileReportsFromPayload(payload);
  const development = reports.find((report) => report.profile === "development") || reports[0] || {};
  return Array.isArray(development.checks) ? development.checks : [];
}

function formatCheckList(checks) {
  const attention = importantChecks(checks);
  const lines = [`- ${summarizeChecks(checks)}`];
  if (attention.length) {
    lines.push("", "需要关注：");
    attention.forEach((check) => {
      lines.push(`- ${check.name || "-"}：${statusText(check.status)}；${check.message || ""}`);
      if (check.user_action) lines.push(`  建议：${check.user_action}`);
    });
  }
  return lines;
}

function formatDevelopmentSkillResult(payload, args = {}) {
  const data = payload?.data || payload || {};
  const skill = data.skill || args.name || "-";
  const lines = [];
  if (!payload?.ok) {
    lines.push(`保存失败：${skill}`, "", data.message || payload?.message || "技能配置未保存。");
    lines.push("", ...formatDevelopmentSkillChangePreview(args));
    if (data.message && data.message.includes("rolled back")) {
      lines.push("", "已回滚：本次修改没有写入 development_profile.yaml。");
    }
    const validation = data.validation;
    const checks = developmentChecksFromPayload(validation);
    if (checks.length) {
      lines.push("", "检查结果：", ...formatCheckList(checks));
    } else {
      const useful = firstUsefulCommandOutput(payload);
      if (useful && useful !== payload?.message) lines.push("", "关键信息：", useful);
    }
    lines.push("", "下一步：", "根据失败信息修改左侧技能字段后重新保存。");
    return lines.join("\n");
  }

  lines.push(`保存成功：${skill}`, "", "已写入：", data.path || "agent/open/profiles/development_profile.yaml");
  lines.push("", ...formatDevelopmentSkillChangePreview(args));
  const checks = developmentChecksFromPayload(data.validation);
  if (checks.length) {
    const ok = data.validation?.ok !== false;
    lines.push("", `配置检查：${ok ? "通过" : "未通过"}`, ...formatCheckList(checks));
  }
  lines.push("", "下一步：", "可以点击“校验”复核，或回到使用模式为物体选择该技能。");
  return lines.join("\n");
}

function formatDevelopmentCheckResult(payload) {
  const checks = developmentChecksFromPayload(payload);
  if (!payload?.ok && !checks.length) {
    return formatCommandFailure("技能配置校验失败", payload, "根据关键信息修复 development_profile.yaml 后重新校验。");
  }
  const lines = [
    payload?.ok ? "技能配置校验通过" : "技能配置校验完成，但仍有问题",
    "",
    "检查结果：",
    ...formatCheckList(checks),
    "",
    "下一步：",
    payload?.ok ? "校验通过，保存按钮已解锁。可以继续保存，或按建议补充配置后重新校验。" : "保存按钮保持锁定。处理需要关注的检查项后重新点击“校验”。",
  ];
  return lines.join("\n");
}

function formatHardwareExtensionDraftResult(payload, args = {}) {
  const data = payload?.data || payload || {};
  const extension = data.hardware_extension || {};
  const name = extension.name || args.name || "-";
  if (!payload?.ok) {
    return formatCommandFailure(`保存失败：${name}`, payload, "检查硬件名称、硬件类型、接入方式和 JSON 字段后重新保存。");
  }
  const affectedFiles = Array.isArray(extension.affected_files) ? extension.affected_files : [];
  const notes = Array.isArray(extension.notes) ? extension.notes : [];
  const nextSteps = Array.isArray(extension.next_steps) ? extension.next_steps : [];
  const checklist = [
    `配置文件：${affectedFiles.length ? affectedFiles.join(", ") : "无需额外配置文件"}`,
    `适配代码：${extension.needs_adapter_code ? "需要新增或修改 executor/provider" : "不需要"}`,
    `底层动作能力：${extension.core_required ? "需要新增 action template / executor router" : "不需要"}`,
    `连接信息：${args.connection?.trim() ? "已填写" : "未填写，可按需补充"}`,
    `安全限制：${args.safety?.trim() ? "已填写" : "未填写，可按需补充"}`,
    `标定信息：${args.calibration?.trim() ? "已填写" : "未填写，可按需补充"}`,
  ];
  const lines = [
    `硬件扩展已保存：${name}`,
    "",
    "保存位置：",
    data.draft_path || "-",
    "",
    "接入信息：",
    `- 硬件类型：${devHardwareTypeText[extension.hardware_type] || extension.hardware_type || "-"}`,
    `- 接入方式：${extension.integration_label || devHardwareIntegrationText[extension.integration] || extension.integration || "-"}`,
    `- 需要适配代码：${extension.needs_adapter_code ? "是" : "否"}`,
    `- 需要新增底层动作能力：${extension.core_required ? "是" : "否"}`,
    "",
    "开发检查清单：",
    ...checklist.map((item) => `- ${item}`),
  ];
  if (affectedFiles.length) {
    lines.push("", "可能需要修改：");
    affectedFiles.forEach((file) => lines.push(`- ${file}`));
  }
  if (extension.example) lines.push("", "参考实现：", extension.example);
  if (extension.protocol) lines.push("", "接口协议：", extension.protocol);
  if (notes.length) {
    lines.push("", "注意事项：");
    notes.forEach((note) => lines.push(`- ${note}`));
  }
  if (nextSteps.length) {
    lines.push("", "下一步：");
    nextSteps.forEach((step) => lines.push(`- ${step}`));
  }
  return lines.join("\n");
}

function formatHardwareExtensionCheckResult(payload, args = {}) {
  const data = payload?.data || payload || {};
  const extension = data.hardware_extension || {};
  const checks = Array.isArray(data.checks) ? data.checks : [];
  const nextSteps = Array.isArray(data.next_steps) ? data.next_steps : [];
  const name = extension.name || args.name || "-";
  if (!payload?.ok && !checks.length) {
    return formatCommandFailure(`硬件配置校验失败：${name}`, payload, "检查硬件名称、硬件类型、接入方式和 JSON 字段后重新校验。");
  }
  const lines = [
    payload?.ok ? `硬件配置校验完成：${name}` : `硬件配置校验完成，但仍有问题：${name}`,
    "",
    "检查结果：",
    ...formatCheckList(checks),
    "",
    "接入信息：",
    `- 硬件类型：${devHardwareTypeText[extension.hardware_type] || extension.hardware_type || "-"}`,
    `- 接入方式：${extension.integration_label || devHardwareIntegrationText[extension.integration] || extension.integration || "-"}`,
    `- 需要适配代码：${extension.needs_adapter_code ? "是" : "否"}`,
    `- 需要新增底层动作能力：${extension.core_required ? "是" : "否"}`,
  ];
  if (nextSteps.length) {
    lines.push("", "下一步：");
    nextSteps.forEach((step) => lines.push(`- ${step}`));
    lines.push(payload?.ok ? "- 校验通过，保存按钮已解锁。" : "- 保存按钮保持锁定。处理问题后重新点击“校验”。");
  } else {
    lines.push("", "下一步：", payload?.ok ? "校验通过，保存按钮已解锁。确认字段无误后点击“保存”。" : "保存按钮保持锁定。处理问题后重新点击“校验”。");
  }
  return lines.join("\n");
}

function formatHardwareExtensionInfoResult(payload) {
  const data = payload?.data || payload || {};
  const extension = data.hardware_extension || {};
  if (!payload?.ok) {
    return formatCommandFailure("硬件扩展信息读取失败", payload, "确认要查看的硬件扩展项后重试。");
  }
  const lines = [
    `硬件扩展参考：${extension.label || extension.item || "-"}`,
    "",
    "用途：",
    extension.purpose || "-",
    "",
    "位置：",
    extension.path || "-",
  ];
  if (extension.protocol) lines.push("", "接口协议：", extension.protocol);
  if (extension.example_command) lines.push("", "示例命令：", extension.example_command);
  if (extension.readme) lines.push("", "接入说明：", extension.readme);
  return lines.join("\n");
}

function setHidden(id, hidden) {
  const element = $(id);
  if (element) element.hidden = hidden;
}

function passiveObjectRoles(roles) {
  const activeRoles = new Set(["movable", "liquid_container", "liquid_source", "liquid_dispenser", "dropper", "tool", "configurable", "closure", "rotary_control", "button", "switch", "slider", "slide_control", "touch_target", "touch_surface"]);
  const passiveRoles = new Set(["fixture", "surface", "place_target", "tube_holder", "insert_target", "dump_target", "navigation_target"]);
  const hasPassive = roles.some((role) => passiveRoles.has(role));
  const hasActive = roles.some((role) => activeRoles.has(role));
  return hasPassive && !hasActive;
}

function renderObjectSupplementFields(forceVisible = false) {
  const supplementField = $("object-supplement-field");
  const visible = forceVisible || (supplementField && !supplementField.hidden);
  if (!visible) return;
  const roles = selectedValues("object-roles-options");
  const skills = selectedValues("object-skills-options");
  const roleSet = new Set(roles);
  const skillSet = new Set(skills);
  const needsSize = skillSet.has("pick_up_object") || skillSet.has("move_object") || skillSet.has("transfer_liquid") || roleSet.has("movable") || roleSet.has("liquid_container") || roleSet.has("place_target") || roleSet.has("insert_target");
  const needsGrasp = skillSet.has("pick_up_object") || skillSet.has("move_object") || roleSet.has("movable");
  const needsLiquid = skillSet.has("transfer_liquid") || skillSet.has("twist_control") || roleSet.has("liquid_container") || roleSet.has("liquid_source") || roleSet.has("dropper") || roleSet.has("closure");
  setHidden("object-supplement-structured", false);
  setHidden("object-size-fields", !needsSize);
  setHidden("object-grasp-field", !needsGrasp);
  setHidden("object-liquid-fields", !needsLiquid);
}

function validateUsageArgs(args) {
  if (!args.name) return "请填写物体名称。";
  if (!args.roles.length) return "请至少选择一个 role。";
  if (!args.skills.length && !passiveObjectRoles(args.roles)) {
    return "请至少选择一个 skill；纯放置/固定物体可只选择 surface、fixture、place_target 等 role。";
  }
  const sizeValues = ["object-size-x", "object-size-y", "object-size-z"].map((id) => value(id));
  const hasAnySize = sizeValues.some(Boolean);
  const hasAllSize = sizeValues.every(Boolean);
  if (hasAnySize && !hasAllSize) return "估计尺寸请完整填写长、宽、高。";
  if (hasAllSize && sizeValues.some((_, index) => numberValue(["object-size-x", "object-size-y", "object-size-z"][index]) === null)) {
    return "估计尺寸必须是数字。";
  }
  if (value("object-capacity-ml") && numberValue("object-capacity-ml") === null) {
    return "容量必须是数字。";
  }
  return "";
}

function objectSupplementMetadata() {
  const metadata = {};
  const supplement = value("object-supplement");
  if (supplement) metadata.description = supplement;
  const sizeX = numberValue("object-size-x");
  const sizeY = numberValue("object-size-y");
  const sizeZ = numberValue("object-size-z");
  if (sizeX !== null && sizeY !== null && sizeZ !== null) {
    metadata.computed_size = { x: sizeX, y: sizeY, z: sizeZ };
  }
  const graspStrategy = value("object-grasp-strategy");
  if (graspStrategy) metadata.grasp_strategy = graspStrategy;
  const capacityMl = numberValue("object-capacity-ml");
  if (capacityMl !== null) metadata.capacity_ml = capacityMl;
  const closure = value("object-closure");
  if (closure) metadata.closure = closure;
  const dispenseMode = value("object-dispense-mode");
  if (dispenseMode) metadata.dispense_mode = dispenseMode;
  return metadata;
}

function objectSupplementSuggestions(skills, roles) {
  const skillSet = new Set(Array.isArray(skills) ? skills : []);
  const roleSet = new Set(Array.isArray(roles) ? roles : []);
  const lines = ["补充信息建议"];
  if (skillSet.has("pick_up_object") || skillSet.has("move_object")) {
    lines.push("", "抓取/移动：", "- 估计尺寸：长、宽、高分别是多少？", "- 抓取方式：普通夹取、抓把手、夹瓶口，还是其他？", "- 是否易碎、是否装有液体、是否有明显重心偏移？");
  }
  if (skillSet.has("transfer_liquid")) {
    lines.push("", "转液：", "- 容量是多少 mL？", "- 转液方式：普通倾倒、滴瓶、泵、阀门？", "- 是否有盖子或滴管头？开口大概多大？");
  }
  if (skillSet.has("twist_control")) {
    lines.push("", "旋转/开盖：", "- 控制件类型：螺旋盖、旋钮、阀门、锁扣？", "- 默认旋转角度是多少？目标状态是打开、关闭、锁定还是解锁？");
  }
  if (skillSet.has("insert_object") || roleSet.has("insert_target")) {
    lines.push("", "插入/承载：", "- 插入深度或孔位高度大概是多少？", "- 插入后是否需要把物体留在目标里？");
  }
  if (roleSet.has("surface") || roleSet.has("place_target") || roleSet.has("fixture")) {
    lines.push("", "放置目标：", "- 可放置区域在哪里？表面是否平整？是否有孔位、槽位或边界？");
  }
  if (lines.length === 1) {
    lines.push("", "- 可以补充外观、尺寸、材质、用途，或真实执行时需要注意的限制。");
  }
  lines.push("", "把有用信息写到左侧“补充信息”里，再点一次保存。");
  return lines.join("\n");
}

function showObjectSupplementPrompt(args, payload) {
  if (!payload?.ok) return;
  const field = $("object-supplement-field");
  const input = $("object-supplement");
  if (field) field.hidden = false;
  renderObjectSupplementFields(true);
  const suggestions = objectSupplementSuggestions(args.skills, args.roles);
  if (input && !input.value.trim()) input.placeholder = suggestions;
  writeOutput(`${formatUsageSaveResult(args, payload)}\n\n${suggestions}`, "success");
}

function debugCommandLabel(command, args = {}, payload = null) {
  if (args.rawCommand) return args.rawCommand;
  if (Array.isArray(payload?.argv) && payload.argv.length) return payload.argv.join(" ");
  const cleanArgs = Object.fromEntries(Object.entries(args || {}).filter(([key]) => key !== "rawCommand"));
  const suffix = Object.keys(cleanArgs).length ? ` ${JSON.stringify(cleanArgs)}` : "";
  return `${command}${suffix}`;
}

function formatDebugTerminalResult(command, payload, args = {}) {
  const lines = [`$ ${debugCommandLabel(command, args, payload)}`];
  const summary = debugCommandSummary(command, payload);
  if (summary.length) {
    lines.push("摘要:", ...summary.map((line) => `- ${line}`), "");
  }
  const stdout = typeof payload?.stdout === "string" ? payload.stdout.trimEnd() : "";
  const stderr = typeof payload?.stderr === "string" ? payload.stderr.trimEnd() : "";
  if (stdout) lines.push(stdout);
  if (stderr) lines.push("stderr:", stderr);
  if (!stdout && !stderr) {
    if (payload?.data !== undefined) {
      lines.push(JSON.stringify(payload.data, null, 2));
    } else {
      lines.push(JSON.stringify(payload, null, 2));
    }
  }
  if (payload?.returncode !== undefined && payload.returncode !== null) {
    lines.push("", `[exit ${payload.returncode}]`);
  } else {
    lines.push("", `[${payload?.ok === false ? "failed" : "ok"}] ${payload?.message || ""}`.trim());
  }
  return lines.join("\n");
}

function debugCommandSummary(command, payload) {
  const data = payload?.data || {};
  if (payload?.ok === false) return [payload?.message || "命令失败"];
  if (command === "debug-perception-visual" && data.visualization) {
    return [
      `${data.visualization.label || "感知数据"}：${data.visualization.status || "-"}`,
      `topic=${data.visualization.topic || "-"}`,
    ];
  }
  if (command === "debug-perception-tf-tree") {
    return [`Frame ${Array.isArray(data.frames) ? data.frames.length : 0} 个`, `TF 边 ${Array.isArray(data.edges) ? data.edges.length : 0} 条`];
  }
  if (command === "debug-motion-state") {
    return [`运动状态项 ${Array.isArray(data.motion) ? data.motion.length : 0} 个`];
  }
  if (command === "debug-tool-io-monitor") {
    return [`I/O 通道 ${Array.isArray(data.io) ? data.io.length : 0} 个`];
  }
  if (command === "debug-task-trace") {
    return [`任务链路阶段 ${Array.isArray(data.stages) ? data.stages.length : 0} 个`];
  }
  if (command === "debug-report-generate") {
    return [`报告：${data.report_path || "-"}`];
  }
  return [];
}

function displayCommandResult(command, payload, args = {}) {
  updateDebugCardStatus(command, payload);
  if (state.activeMode === "debug") {
    renderDebugVisualization(command, payload, args);
    const text = formatDebugTerminalResult(command, payload, args);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command.startsWith("robot-system-")) {
    if (payload?.ok !== false && ["robot-system-start", "robot-system-stop", "robot-system-switch"].includes(command)) {
      state.robotModeSelectionDirty = false;
    }
    updateRobotSystemState(payload);
    writeOutput(formatRobotSystemResult(payload), payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "usage-show" && payload.ok) {
    const text = formatUsageObject(payload);
    if (text) {
      writeOutput(`查询结果：\n${text}`, "success");
      return;
    }
  }
  if (command === "usage-list" && payload.ok) {
    const text = formatUsageObjectList(payload);
    if (text) {
      writeOutput(`查询结果：\n${text}`, "success");
      return;
    }
  }
  if (command === "usage-upsert") {
    const text = payload.ok
      ? formatUsageSaveResult(args, payload)
      : formatCommandFailure("保存失败", payload, "检查物体名称、Roles、Skills 和配置校验结果后再重试。");
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "model-reconstruct" || command === "model-install") {
    const text = formatModelResult(command, payload, args);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "agent-run") {
    const text = formatAgentRunResult(payload, args);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "agent-plan-preview") {
    const text = formatAgentPlanResult(payload, args);
    const executable = payload?.data?.executable !== false;
    const needsConfirmation = payload?.data?.needs_confirmation !== false;
    state.pendingRun = payload?.ok && needsConfirmation ? { ...args } : null;
    setPlanReviewVisible(!!payload?.ok && needsConfirmation, executable);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "agent-run-confirmed") {
    clearPendingPlanReview();
    const text = formatAgentRunResult(payload, args);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "development-skill-upsert") {
    const text = formatDevelopmentSkillResult(payload, args);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "check-profile" && args.profile === "development" && state.activeMode === "development") {
    const text = formatDevelopmentCheckResult(payload);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "hardware-extension-draft") {
    const text = formatHardwareExtensionDraftResult(payload, args);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "hardware-extension-check") {
    const text = formatHardwareExtensionCheckResult(payload, args);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  if (command === "hardware-extension-info") {
    const text = formatHardwareExtensionInfoResult(payload);
    writeOutput(text, payload?.ok === false ? "error" : "success");
    return;
  }
  writeOutput(payload, payload?.ok === false ? "error" : "success");
}

async function api(path, options = {}) {
  const headers = options.headers || {};
  if (state.token) headers["X-Robot-Token"] = state.token;
  const response = await fetch(path, { ...options, headers });
  const text = await response.text();
  try {
    return JSON.parse(text);
  } catch {
    return { ok: response.ok, message: text };
  }
}

function formatRunningMessage(command, args = {}) {
  if (state.activeMode === "debug") {
    return [`$ ${debugCommandLabel(command, args)}`, "running..."].join("\n");
  }
  if (command === "usage-list") return "查询中：所有物体";
  if (command === "usage-show") return `查询中：${args.name || "物体"}`;
  if (command === "usage-upsert") return `保存中：${args.name || "物体"}`;
  if (command.startsWith("robot-system-")) {
    const labels = {
      "robot-system-status": "正在执行上电自检",
      "robot-system-start": "正在使能机器人",
      "robot-system-stop": "正在失能机器人",
      "robot-system-switch": "正在切换控制模式",
      "robot-system-nav-initialize": "正在设置导航初始位姿",
    };
    return `${labels[command] || "正在执行整机命令"}...`;
  }
  if (command === "model-reconstruct") {
    return [
      `建模中：${args.objectName || "物体"}`,
      "",
      "正在生成物体模型，完成后这里会显示输出目录和下一步。",
    ].join("\n");
  }
  if (command === "model-install") {
    return [
      `入库中：${args.objectName || "物体"}`,
      "",
      "正在安装模型并更新 usage profile，完成后这里会显示安装位置和下一步。",
    ].join("\n");
  }
  if (command === "agent-run") {
    return [
      "规划中",
      "",
      "正在解析任务并生成计划。",
    ].join("\n");
  }
  if (command === "agent-plan-preview") {
    return [
      args.feedback ? "根据反馈重新规划中" : "规划中",
      "",
      "正在解析任务并生成计划。",
    ].join("\n");
  }
  if (command === "agent-run-confirmed") {
    return [
      args.real ? "真机任务执行中" : "任务执行中（非真机）",
      "",
      "正在解析任务、生成计划并执行；完成后这里会显示计划摘要和结果。",
    ].join("\n");
  }
  if (command === "development-skill-upsert") {
    return [
      `保存技能中：${args.name || "技能"}`,
      "",
      "正在写入 development_profile.yaml 并运行技能配置校验。",
    ].join("\n");
  }
  if (command === "check-profile" && args.profile === "development" && state.activeMode === "development") {
    return [
      "校验技能配置中",
      "",
      "正在检查 development profile、技能声明、Recipe 和 Action Binding。",
    ].join("\n");
  }
  if (command === "hardware-extension-draft") {
    return [
      `保存硬件扩展中：${args.name || "硬件"}`,
      "",
      "正在整理接入方式、影响文件、适配代码要求和下一步。",
    ].join("\n");
  }
  if (command === "hardware-extension-check") {
    return [
      `校验硬件配置中：${args.name || "硬件"}`,
      "",
      "正在检查扩展字段、接入方式、外部能力和需要补充的配置。",
    ].join("\n");
  }
  if (command === "hardware-extension-info") {
    return [
      "读取硬件扩展参考中",
      "",
      "正在查看相关 profile、协议文件和接入说明。",
    ].join("\n");
  }
  return `运行中: ${command}`;
}

async function run(command, args = {}) {
  writeOutput(formatRunningMessage(command, args), "running");
  try {
    const payload = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command, args }),
    });
    displayCommandResult(command, payload, args);
    return payload;
  } catch (error) {
    writeOutput(String(error), "error");
    return { ok: false, message: String(error) };
  }
}

function runDebugCommand() {
  const raw = value("debug-command");
  if (!raw) {
    writeOutput("请输入调试命令。", "error");
    return;
  }
  const runRaw = (command, args = {}) => run(command, { ...args, rawCommand: raw });
  const tokens = raw.split(/\s+/).filter(Boolean);
  if (tokens[0] === "ros2") {
    if (tokens.length === 3 && ["topic", "service", "action", "node"].includes(tokens[1]) && tokens[2] === "list") {
      return runRaw("ros-list", { kind: tokens[1] });
    }
    if (tokens[1] === "topic" && tokens[2] === "echo" && tokens.includes("--once")) {
      const topic = tokens.find((token) => token.startsWith("/") && token !== "--once");
      if (topic) return runRaw("ros-topic-once", { topic });
    }
    if (tokens[1] === "control" && tokens[2] === "list_controllers") return runRaw("ros-control-list");
    if (tokens[1] === "service" && tokens[2] === "type" && tokens[3]) return runRaw("ros-service-type", { name: tokens[3] });
    if (tokens[1] === "action" && tokens[2] === "info" && tokens[3]) return runRaw("ros-action-info", { name: tokens[3] });
    if (tokens[1] === "node" && tokens[2] === "info" && tokens[3]) return runRaw("ros-node-info", { name: tokens[3] });
  }
  if (tokens[0] === "robot-agent") {
    if (tokens.includes("--startup-check")) return runRaw("check-startup");
    if (tokens.includes("--preflight")) return runRaw("check-preflight");
    if (tokens.includes("--calibration-check")) return runRaw("check-calibration");
    if (tokens.includes("--usage-check")) return runRaw("check-usage");
    if (tokens.includes("--usage-summary")) return runRaw("usage-summary");
    const profileIndex = tokens.indexOf("--profile-check");
    if (profileIndex >= 0) return runRaw("check-profile", { profile: tokens[profileIndex + 1] || "all" });
  }
  if (tokens[0] === "python3" && tokens[1] === "-m") {
    if (tokens[2] === "open.tools.run_checks") return runRaw("check-run-all");
    if (tokens[2] === "open.tools.smoke_test") return runRaw("check-smoke");
    if (tokens[2] === "open.tools.validate_profiles") {
      const profileIndex = tokens.indexOf("--profile");
      return runRaw("check-profile", { profile: tokens[profileIndex + 1] || "all" });
    }
  }
  writeOutput("不支持这条命令。请使用 ROS 查询、robot-agent 检查或 open.tools 检查命令。", "error");
}

function storedChoice(key, fallback, validValues) {
  const stored = localStorage.getItem(key);
  return validValues.has(stored) ? stored : fallback;
}

function readJsonStorage(key, fallback) {
  try {
    const parsed = JSON.parse(localStorage.getItem(key) || "");
    return parsed ?? fallback;
  } catch {
    return fallback;
  }
}

function writeJsonStorage(key, value) {
  localStorage.setItem(key, JSON.stringify(value));
}

function showUsagePanel(name, persist = true) {
  const panelName = VALID_USAGE_PANELS.has(name) ? name : "run";
  const previousPanel = document.querySelector("[data-usage-panel].active")?.dataset.usagePanel;
  document.querySelectorAll("[data-usage-panel]").forEach((button) => {
    button.classList.toggle("active", button.dataset.usagePanel === panelName);
  });
  document.querySelectorAll(".usage-pane").forEach((panel) => panel.classList.remove("active"));
  const panel = $(`usage-${panelName}-panel`);
  if (panel) panel.classList.add("active");
  if (persist && previousPanel && previousPanel !== panelName) clearRightPanelDisplay();
  if (persist) localStorage.setItem(STORAGE_KEYS.usagePanel, panelName);
}

function showDevelopmentPanel(name, persist = true) {
  const panelName = VALID_DEVELOPMENT_PANELS.has(name) ? name : "skill";
  const previousPanel = document.querySelector("[data-development-panel].active")?.dataset.developmentPanel;
  document.querySelectorAll("[data-development-panel]").forEach((button) => {
    button.classList.toggle("active", button.dataset.developmentPanel === panelName);
  });
  document.querySelectorAll(".development-pane").forEach((panel) => panel.classList.remove("active"));
  const panel = $(`development-${panelName}-panel`);
  if (panel) panel.classList.add("active");
  if (persist && previousPanel && previousPanel !== panelName) clearRightPanelDisplay();
  if (persist) localStorage.setItem(STORAGE_KEYS.developmentPanel, panelName);
}

function showDebugPanel(name, persist = true) {
  const requested = DEBUG_PANEL_ALIASES[name] || name;
  const panelName = VALID_DEBUG_PANELS.has(requested) ? requested : "diagnostic";
  const previousPanel = document.querySelector("[data-debug-panel].active")?.dataset.debugPanel;
  document.querySelectorAll("[data-debug-panel]").forEach((button) => {
    button.classList.toggle("active", button.dataset.debugPanel === panelName);
  });
  document.querySelectorAll(".debug-pane").forEach((panel) => panel.classList.remove("active"));
  const panel = $(`debug-${panelName}-panel`);
  if (panel) panel.classList.add("active");
  if (persist && previousPanel && previousPanel !== panelName) clearRightPanelDisplay();
  if (persist) localStorage.setItem(STORAGE_KEYS.debugPanel, panelName);
  if (state.activeMode === "debug" && ["interface", "perception", "motion"].includes(panelName)) {
    ensureDebugInterfaceItemsLoaded(panelName);
  }
}

function setModeDropdownOpen(open) {
  const dropdown = $("mode-dropdown");
  const button = $("mode-dropdown-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function updateModeDropdown(mode) {
  const button = $("mode-dropdown-button");
  if (button) button.textContent = modeText[mode] || modeText.usage;
  document.querySelectorAll("[data-mode-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.modeOption === mode ? "true" : "false");
  });
}

function showMode(mode, persist = true) {
  const nextMode = VALID_MODES.has(mode) ? mode : "usage";
  const previousMode = state.activeMode;
  state.activeMode = nextMode;
  $("workspace").dataset.mode = nextMode;
  const outputTitle = $("output-title");
  if (outputTitle) outputTitle.textContent = nextMode === "debug" ? "调试终端" : "交互窗口";
  updateRightPanelLayout();
  if (persist && previousMode !== nextMode) clearRightPanelDisplay();
  updateModeDropdown(nextMode);
  document.querySelectorAll(".view").forEach((view) => view.classList.remove("active"));
  if (nextMode === "debug") {
    $("debug").classList.add("active");
  } else if (nextMode === "development") {
    $("user-development").classList.add("active");
  } else {
    $("user-usage").classList.add("active");
  }
  if (nextMode === "debug") {
    const activeDebugPanel = document.querySelector("[data-debug-panel].active")?.dataset.debugPanel;
    if (["interface", "perception", "motion"].includes(activeDebugPanel)) {
      ensureDebugInterfaceItemsLoaded(activeDebugPanel);
    }
  }
  if (persist) localStorage.setItem(STORAGE_KEYS.activeMode, nextMode);
}

function closeOpenMultiSelects(target) {
  document.querySelectorAll("details.multi-select[open]").forEach((menu) => {
    if (!menu.contains(target)) menu.open = false;
  });
}

function setObjectQueryDropdownOpen(open) {
  const dropdown = $("object-query-dropdown");
  const button = $("object-query-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectObjectQuery(objectName) {
  const input = $("object-query");
  const button = $("object-query-button");
  if (input) input.value = objectName;
  if (button) {
    button.textContent = objectName || "选择";
    button.classList.toggle("is-placeholder", !objectName);
  }
  document.querySelectorAll("[data-object-query-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.objectQueryOption === objectName ? "true" : "false");
  });
}

function selectObjectQueryMode(mode) {
  const nextMode = mode === "single" ? "single" : "all";
  const input = $("object-query-mode");
  const dropdown = $("object-query-dropdown");
  const button = $("object-query-button");
  if (input) input.value = nextMode;
  document.querySelectorAll("[data-object-query-mode]").forEach((option) => {
    const active = option.dataset.objectQueryMode === nextMode;
    option.classList.toggle("active", active);
    option.setAttribute("aria-pressed", active ? "true" : "false");
  });
  if (dropdown) dropdown.classList.toggle("is-disabled", nextMode === "all");
  if (button) button.disabled = nextMode === "all";
  if (nextMode === "all") {
    setObjectQueryDropdownOpen(false);
    selectObjectQuery(ALL_OBJECTS_OPTION);
  } else if (value("object-query") === ALL_OBJECTS_OPTION) {
    selectObjectQuery("");
  }
}

function selectDevSkillCreateMode(mode) {
  const nextMode = mode === "template" ? "template" : "manual";
  const input = $("dev-skill-create-mode");
  const presetControl = $("dev-skill-preset-control");
  if (input) input.value = nextMode;
  document.querySelectorAll("[data-dev-skill-create-mode]").forEach((option) => {
    const active = option.dataset.devSkillCreateMode === nextMode;
    option.classList.toggle("active", active);
    option.setAttribute("aria-pressed", active ? "true" : "false");
  });
  if (presetControl) presetControl.hidden = nextMode !== "template";
  if (nextMode !== "template") setDevSkillPresetDropdownOpen(false);
}

function selectDevHardwareCreateMode(mode) {
  const nextMode = mode === "template" ? "template" : "manual";
  const input = $("dev-hardware-create-mode");
  const presetControl = $("dev-hardware-preset-control");
  if (input) input.value = nextMode;
  document.querySelectorAll("[data-dev-hardware-create-mode]").forEach((option) => {
    const active = option.dataset.devHardwareCreateMode === nextMode;
    option.classList.toggle("active", active);
    option.setAttribute("aria-pressed", active ? "true" : "false");
  });
  if (presetControl) presetControl.hidden = nextMode !== "template";
  if (nextMode !== "template") setDevHardwarePresetDropdownOpen(false);
}

function setDevSkillOwnerDropdownOpen(open) {
  const dropdown = $("dev-skill-owner-dropdown");
  const button = $("dev-skill-owner-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDevSkillOwner(owner) {
  const input = $("dev-skill-owner");
  const button = $("dev-skill-owner-button");
  if (input) input.value = owner;
  if (button) {
    button.textContent = devSkillOwnerText[owner] || "选择";
    button.classList.toggle("is-placeholder", !owner);
  }
  document.querySelectorAll("[data-dev-skill-owner-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.devSkillOwnerOption === owner ? "true" : "false");
  });
}

function setDevSkillTemplateDropdownOpen(open) {
  const dropdown = $("dev-skill-template-dropdown");
  const button = $("dev-skill-template-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDevSkillTemplate(template, syncArgs = true) {
  const input = $("dev-skill-template");
  const button = $("dev-skill-template-button");
  if (input) input.value = template;
  if (button) {
    button.textContent = template || "选择";
    button.classList.toggle("is-placeholder", !template);
  }
  document.querySelectorAll("[data-dev-skill-template-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.devSkillTemplateOption === template ? "true" : "false");
  });
  if (syncArgs) syncDevSkillArgsFromTemplate();
}

function setDevSkillPresetDropdownOpen(open) {
  const dropdown = $("dev-skill-preset-dropdown");
  const button = $("dev-skill-preset-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDevSkillPreset(preset) {
  const input = $("dev-skill-preset");
  const button = $("dev-skill-preset-button");
  if (input) input.value = preset;
  if (button) {
    button.textContent = devSkillPresetText[preset] || "选择模版";
    button.classList.toggle("is-placeholder", !preset);
  }
  document.querySelectorAll("[data-dev-skill-preset-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.devSkillPresetOption === preset ? "true" : "false");
  });
}

function setDevSkillExistingDropdownOpen(open) {
  const dropdown = $("dev-skill-existing-dropdown");
  const button = $("dev-skill-existing-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDevSkillExisting(skillName) {
  const input = $("dev-skill-existing");
  const button = $("dev-skill-existing-button");
  if (input) input.value = skillName;
  if (button) {
    button.textContent = skillName || "选择";
    button.classList.toggle("is-placeholder", !skillName);
  }
  document.querySelectorAll("[data-dev-skill-existing-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.devSkillExistingOption === skillName ? "true" : "false");
  });
}

function renderDevelopmentSkillOptions(selected = "") {
  const menu = $("dev-skill-existing-menu");
  const button = $("dev-skill-existing-button");
  if (!menu || !button) return;
  menu.textContent = "";
  if (!state.developmentSkills.length) {
    const empty = document.createElement("div");
    empty.className = "field-dropdown-empty";
    empty.textContent = "暂无技能";
    menu.appendChild(empty);
    button.textContent = "暂无技能";
    button.classList.add("is-placeholder");
    return;
  }
  state.developmentSkills.forEach((skill) => {
    const option = document.createElement("button");
    option.className = "field-dropdown-option";
    option.type = "button";
    option.setAttribute("role", "option");
    option.dataset.devSkillExistingOption = skill.name;
    option.setAttribute("aria-selected", skill.name === selected ? "true" : "false");
    option.textContent = skill.name;
    menu.appendChild(option);
  });
  selectDevSkillExisting(state.developmentSkills.some((skill) => skill.name === selected) ? selected : "");
}

async function loadDevelopmentSkills(force = false) {
  if (!force && (state.developmentSkillsLoaded || state.developmentSkillsLoading)) return;
  state.developmentSkillsLoading = true;
  try {
    const payload = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: "development-skill-items", args: {} }),
    });
    const skills = Array.isArray(payload?.data?.skills) ? payload.data.skills : [];
    state.developmentSkills = skills.filter((skill) => skill?.name);
    state.developmentSkillsLoaded = true;
    renderDevelopmentSkillOptions(value("dev-skill-existing"));
    return payload;
  } finally {
    state.developmentSkillsLoading = false;
  }
}

function jsonText(value, fallback = "{}") {
  if (value === undefined || value === null || value === "") return fallback;
  return JSON.stringify(value, null, 2);
}

function tryParseJsonText(raw, fallback = {}) {
  if (raw === undefined || raw === null || raw === "") return fallback;
  if (typeof raw !== "string") return raw;
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function skillFormItemFromArgs(args = {}) {
  return {
    name: args.name || "",
    description: args.description || "",
    owner: args.owner || "",
    actionTemplate: args.actionTemplate || "",
    roles: Array.isArray(args.roles) ? args.roles : [],
    targetOptional: !!args.targetOptional,
    noTeaching: !!args.noTeaching,
    phases: Array.isArray(args.phases) ? args.phases : [],
    argsSchema: tryParseJsonText(args.argsSchema, {}),
    defaultArgs: tryParseJsonText(args.defaultArgs, {}),
    preconditions: tryParseJsonText(args.preconditions, ""),
    unsupportedRequests: Array.isArray(args.unsupportedRequests) ? args.unsupportedRequests : [],
  };
}

function hardwareFormItemFromArgs(args = {}) {
  return {
    name: args.name || "",
    hardwareType: args.hardwareType || "",
    integration: args.integration || "",
    connection: tryParseJsonText(args.connection, {}),
    safety: tryParseJsonText(args.safety, {}),
    calibration: tryParseJsonText(args.calibration, {}),
    capability: tryParseJsonText(args.capability, {}),
    newCoreAction: !!args.newCoreAction,
  };
}

function compactJson(value) {
  if (value === undefined || value === null || value === "") return "-";
  if (Array.isArray(value)) return value.length ? value.join(", ") : "-";
  if (typeof value === "object") return Object.keys(value).length ? JSON.stringify(value) : "{}";
  return String(value);
}

function developmentSkillSummaryLines(skill) {
  const item = skillFormItemFromArgs(skill || {});
  return [
    `名称：${item.name || "-"}`,
    `描述：${item.description || "-"}`,
    `执行主体：${devSkillOwnerText[item.owner] || item.owner || "-"}`,
    `动作模版：${item.actionTemplate || "-"}`,
    `适用物体类型：${item.targetOptional ? "不针对具体物体" : formatList(item.roles)}`,
    `需要示教：${item.noTeaching ? "否" : "是"}`,
    `示教点：${formatList(item.phases)}`,
    `参数：${compactJson(item.argsSchema)}`,
    `默认参数：${compactJson(item.defaultArgs)}`,
    `前置条件：${compactJson(item.preconditions)}`,
    `不支持请求：${formatList(item.unsupportedRequests)}`,
  ];
}

function formatDevelopmentSkillPreview(skill) {
  return [
    `技能预览：${skill?.name || "-"}`,
    "",
    ...developmentSkillSummaryLines(skill),
    "",
    "下一步：",
    "确认后点击“载入编辑”，或选择其它技能继续预览。",
  ].join("\n");
}

function normalizedComparableSkill(item) {
  const skill = skillFormItemFromArgs(item || {});
  return {
    name: skill.name,
    description: skill.description,
    owner: skill.owner,
    actionTemplate: skill.actionTemplate,
    roles: skill.targetOptional ? ["不针对具体物体"] : skill.roles,
    noTeaching: skill.noTeaching,
    phases: skill.noTeaching ? [] : skill.phases,
    argsSchema: skill.argsSchema,
    defaultArgs: skill.defaultArgs,
    preconditions: skill.preconditions || "",
    unsupportedRequests: skill.unsupportedRequests,
  };
}

function sameComparableValue(left, right) {
  return JSON.stringify(left ?? "") === JSON.stringify(right ?? "");
}

function formatDevelopmentSkillChangePreview(args = {}) {
  const current = normalizedComparableSkill(skillFormItemFromArgs(args));
  const existing = state.developmentSkills.find((skill) => skill.name === args.name);
  const lines = [
    "保存前变更对比：",
    `- 类型：${existing ? "覆盖现有技能" : "新增技能"}`,
    `- 技能：${args.name || "-"}`,
  ];
  if (!existing) {
    lines.push("- 变化：将新增一条技能配置");
    return lines;
  }
  const previous = normalizedComparableSkill(existing);
  const fieldLabels = {
    description: "描述",
    owner: "执行主体",
    actionTemplate: "动作模版",
    roles: "适用物体类型",
    noTeaching: "是否需要示教",
    phases: "示教点",
    argsSchema: "参数",
    defaultArgs: "默认参数",
    preconditions: "前置条件",
    unsupportedRequests: "不支持请求",
  };
  const changed = Object.keys(fieldLabels).filter((key) => !sameComparableValue(previous[key], current[key]));
  if (!changed.length) {
    lines.push("- 变化：未检测到字段变化");
    return lines;
  }
  lines.push("- 变化字段：");
  changed.forEach((key) => {
    lines.push(`  - ${fieldLabels[key]}：${compactJson(previous[key])} -> ${compactJson(current[key])}`);
  });
  return lines;
}

function setDevSkillRoles(roles = [], targetOptional = false) {
  const selected = new Set(Array.isArray(roles) ? roles : []);
  if (targetOptional) selected.add(DEV_NO_TARGET_OPTION);
  document.querySelectorAll("#dev-skill-roles-options input").forEach((input) => {
    input.checked = selected.has(input.value);
  });
  updateMultiSummary("dev-skill-roles-options", "dev-skill-roles-summary", "选择");
}

function applyDevSkillForm(skill) {
  if (!skill) return;
  if ($("dev-skill-name")) $("dev-skill-name").value = skill.name || "";
  if ($("dev-skill-description")) $("dev-skill-description").value = skill.description || "";
  selectDevSkillOwner(skill.owner || "");
  selectDevSkillTemplate(skill.actionTemplate || "", false);
  setDevSkillRoles(skill.roles || [], !!skill.targetOptional);
  const needsTeaching = !skill.noTeaching;
  const teachingToggle = $("dev-skill-needs-teaching");
  if (teachingToggle) teachingToggle.checked = needsTeaching;
  syncDevSkillTeachingState();
  if ($("dev-skill-phases")) $("dev-skill-phases").value = Array.isArray(skill.phases) ? skill.phases.join(", ") : "";
  const templateSchema = state.actionTemplateArgSchemas[skill.actionTemplate] || {};
  if ($("dev-skill-args")) $("dev-skill-args").value = jsonText(Object.keys(skill.argsSchema || {}).length ? skill.argsSchema : templateSchema);
  if ($("dev-skill-default-args")) $("dev-skill-default-args").value = jsonText(skill.defaultArgs || {});
  if ($("dev-skill-preconditions")) $("dev-skill-preconditions").value = jsonText(skill.preconditions, "");
  if ($("dev-skill-unsupported")) $("dev-skill-unsupported").value = Array.isArray(skill.unsupportedRequests) ? skill.unsupportedRequests.join("\n") : "";
  markDevelopmentDirty("skill");
}

function clearDevSkillForm(message = "已清空技能编辑内容。") {
  ["dev-skill-name", "dev-skill-description", "dev-skill-phases", "dev-skill-args", "dev-skill-default-args", "dev-skill-preconditions", "dev-skill-unsupported"].forEach((id) => {
    const element = $(id);
    if (element) element.value = "";
  });
  selectDevSkillPreset("");
  selectDevSkillOwner("");
  selectDevSkillTemplate("", false);
  setDevSkillRoles([], false);
  const teachingToggle = $("dev-skill-needs-teaching");
  if (teachingToggle) teachingToggle.checked = false;
  syncDevSkillTeachingState();
  markDevelopmentDirty("skill");
  writeOutput(message, "success");
}

function previewSelectedDevelopmentSkill() {
  const skillName = value("dev-skill-existing");
  const skill = state.developmentSkills.find((item) => item.name === skillName);
  if (!skill) {
    writeOutput("请选择现有技能。", "error");
    return;
  }
  writeOutput(formatDevelopmentSkillPreview(skill), "success");
}

function applyDevSkillPreset() {
  selectDevSkillCreateMode("template");
  const preset = value("dev-skill-preset");
  const skill = DEV_SKILL_PRESETS[preset];
  if (!skill) {
    writeOutput("请选择技能模板。", "error");
    return;
  }
  applyDevSkillForm(skill);
  writeOutput(`已应用技能模板：${devSkillPresetText[preset] || preset}`, "success");
}

function loadSelectedDevelopmentSkill() {
  const skillName = value("dev-skill-existing");
  const skill = state.developmentSkills.find((item) => item.name === skillName);
  if (!skill) {
    writeOutput("请选择现有技能。", "error");
    return;
  }
  applyDevSkillForm(skill);
  writeOutput(`已载入技能：${skillName}`, "success");
}

function setDevHardwareTypeDropdownOpen(open) {
  const dropdown = $("dev-hardware-type-dropdown");
  const button = $("dev-hardware-type-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDevHardwareType(type) {
  const input = $("dev-hardware-type");
  const button = $("dev-hardware-type-button");
  if (input) input.value = type;
  if (button) {
    button.textContent = devHardwareTypeText[type] || "选择";
    button.classList.toggle("is-placeholder", !type);
  }
  document.querySelectorAll("[data-dev-hardware-type-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.devHardwareTypeOption === type ? "true" : "false");
  });
}

function setDevHardwareIntegrationDropdownOpen(open) {
  const dropdown = $("dev-hardware-integration-dropdown");
  const button = $("dev-hardware-integration-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDevHardwareIntegration(integration) {
  const input = $("dev-hardware-integration");
  const button = $("dev-hardware-integration-button");
  if (input) input.value = integration;
  if (button) {
    button.textContent = devHardwareIntegrationText[integration] || "选择";
    button.classList.toggle("is-placeholder", !integration);
  }
  document.querySelectorAll("[data-dev-hardware-integration-option]").forEach((option) => {
    option.setAttribute(
      "aria-selected",
      option.dataset.devHardwareIntegrationOption === integration ? "true" : "false"
    );
  });
}

function setDevHardwarePresetDropdownOpen(open) {
  const dropdown = $("dev-hardware-preset-dropdown");
  const button = $("dev-hardware-preset-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDevHardwarePreset(preset) {
  const input = $("dev-hardware-preset");
  const button = $("dev-hardware-preset-button");
  if (input) input.value = preset;
  if (button) {
    button.textContent = devHardwarePresetText[preset] || "选择模版";
    button.classList.toggle("is-placeholder", !preset);
  }
  document.querySelectorAll("[data-dev-hardware-preset-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.devHardwarePresetOption === preset ? "true" : "false");
  });
}

function applyDevHardwareForm(hardware) {
  if (!hardware) return;
  if ($("dev-hardware-name")) $("dev-hardware-name").value = hardware.name || "";
  selectDevHardwareType(hardware.hardwareType || "");
  selectDevHardwareIntegration(hardware.integration || "");
  if ($("dev-hardware-connection")) $("dev-hardware-connection").value = jsonText(hardware.connection || {});
  if ($("dev-hardware-safety")) $("dev-hardware-safety").value = jsonText(hardware.safety || {});
  if ($("dev-hardware-calibration")) $("dev-hardware-calibration").value = jsonText(hardware.calibration || {});
  if ($("dev-hardware-capability")) $("dev-hardware-capability").value = jsonText(hardware.capability || {});
  if ($("dev-hardware-new-core-action")) $("dev-hardware-new-core-action").checked = !!hardware.newCoreAction;
  markDevelopmentDirty("hardware");
}

function clearDevHardwareForm(message = "已清空硬件扩展内容。") {
  ["dev-hardware-name", "dev-hardware-connection", "dev-hardware-safety", "dev-hardware-calibration", "dev-hardware-capability"].forEach((id) => {
    const element = $(id);
    if (element) element.value = "";
  });
  selectDevHardwarePreset("");
  selectDevHardwareType("");
  selectDevHardwareIntegration("");
  const coreAction = $("dev-hardware-new-core-action");
  if (coreAction) coreAction.checked = false;
  markDevelopmentDirty("hardware");
  writeOutput(message, "success");
}

function setDevelopmentSaveEnabled(kind, enabled) {
  state.developmentValidation[kind] = !!enabled;
  const button = kind === "hardware" ? $("dev-hardware-save-button") : $("dev-skill-save-button");
  if (button) button.disabled = !enabled;
}

function markDevelopmentDirty(kind) {
  setDevelopmentSaveEnabled(kind, false);
}

function developmentDraftKindText(kind) {
  return kind === "hardware" ? "硬件" : "技能";
}

function loadDevelopmentDrafts() {
  const items = readJsonStorage(STORAGE_KEYS.developmentDrafts, []);
  state.developmentDrafts = Array.isArray(items) ? items.filter((item) => item && item.kind && item.name) : [];
}

function saveDevelopmentDrafts() {
  writeJsonStorage(STORAGE_KEYS.developmentDrafts, state.developmentDrafts.slice(0, 8));
}

function upsertDevelopmentDraft(draft) {
  if (!draft?.kind || !draft?.name) return;
  const next = {
    ...draft,
    id: `${draft.kind}:${draft.name}:${Date.now()}`,
    updatedAt: new Date().toLocaleString(),
  };
  state.developmentDrafts = [
    next,
    ...state.developmentDrafts.filter((item) => !(item.kind === next.kind && item.name === next.name)),
  ].slice(0, 8);
  saveDevelopmentDrafts();
  renderDevelopmentDraftLists();
}

function renderDevelopmentDraftList(kind, containerId) {
  const container = $(containerId);
  if (!container) return;
  container.textContent = "";
  const items = state.developmentDrafts.filter((item) => item.kind === kind);
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "development-draft-empty";
    empty.textContent = "暂无保存记录";
    container.appendChild(empty);
    return;
  }
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "development-draft-row";
    const text = document.createElement("div");
    const title = document.createElement("div");
    title.className = "development-draft-title";
    title.textContent = item.name;
    const meta = document.createElement("div");
    meta.className = "development-draft-meta";
    meta.textContent = `${developmentDraftKindText(item.kind)} · ${item.status || "已保存"} · ${item.updatedAt || ""}`;
    text.append(title, meta);
    const button = document.createElement("button");
    button.className = "small ghost";
    button.type = "button";
    button.dataset.developmentDraftLoad = item.id;
    button.textContent = "载入";
    row.append(text, button);
    container.appendChild(row);
  });
}

function renderDevelopmentDraftLists() {
  renderDevelopmentDraftList("skill", "dev-skill-draft-list");
  renderDevelopmentDraftList("hardware", "dev-hardware-draft-list");
}

function loadDevelopmentDraft(id) {
  const draft = state.developmentDrafts.find((item) => item.id === id);
  if (!draft) {
    writeOutput("保存记录不存在，请刷新后重试。", "error");
    return;
  }
  if (draft.kind === "skill") {
    showDevelopmentPanel("skill");
    applyDevSkillForm(draft.form);
    writeOutput(`已载入技能保存记录：${draft.name}`, "success");
    return;
  }
  if (draft.kind === "hardware") {
    showDevelopmentPanel("hardware");
    applyDevHardwareForm(draft.form);
    writeOutput(`已载入硬件保存记录：${draft.name}`, "success");
  }
}

function applyDevHardwarePreset() {
  selectDevHardwareCreateMode("template");
  const preset = value("dev-hardware-preset");
  const hardware = DEV_HARDWARE_PRESETS[preset];
  if (!hardware) {
    writeOutput("请选择硬件模板。", "error");
    return;
  }
  applyDevHardwareForm(hardware);
  writeOutput(`已应用硬件模板：${devHardwarePresetText[preset] || preset}`, "success");
}

function setDebugCheckDropdownOpen(open) {
  const dropdown = $("debug-check-dropdown");
  const button = $("debug-check-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDebugCheck(check) {
  const input = $("debug-check");
  const button = $("debug-check-button");
  if (input) input.value = check;
  if (button) {
    button.textContent = debugCheckText[check] || "选择";
    button.classList.toggle("is-placeholder", !check);
  }
  document.querySelectorAll("[data-debug-check-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.debugCheckOption === check ? "true" : "false");
  });
}

async function selectDebugRosKind(kind) {
  const input = $("debug-ros-kind");
  if (input) input.value = kind;
  document.querySelectorAll("[data-debug-ros-kind-option]").forEach((option) => {
    const active = option.dataset.debugRosKindOption === kind;
    option.setAttribute("aria-selected", active ? "true" : "false");
    option.setAttribute("aria-pressed", active ? "true" : "false");
    option.classList.toggle("active", active);
  });
  setHidden("debug-ros-item-control", !kind);
  await loadDebugRosItems(kind);
}

function setDebugRosItemDropdownOpen(open) {
  const dropdown = $("debug-ros-item-dropdown");
  const button = $("debug-ros-item-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDebugRosItem(item) {
  const input = $("debug-ros-item");
  const button = $("debug-ros-item-button");
  if (input) input.value = item;
  if (button) {
    const kind = value("debug-ros-kind");
    button.textContent = item === "__all__" ? (debugRosAllText[kind] || "查看全部") : (item || "选择");
    button.classList.toggle("is-placeholder", !item);
  }
  document.querySelectorAll("[data-debug-ros-item-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.debugRosItemOption === item ? "true" : "false");
  });
}

async function loadDebugRosItems(kind) {
  const menu = $("debug-ros-item-menu");
  const button = $("debug-ros-item-button");
  if (!menu || !button) return;
  menu.innerHTML = "";
  selectDebugRosItem("");
  if (!kind) {
    button.textContent = "先选择类型";
    button.classList.add("is-placeholder");
    return;
  }
  button.textContent = "读取中...";
  button.classList.add("is-placeholder");
  const payload = await api("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ command: "debug-ros-items", args: { kind } }),
  });
  const items = Array.isArray(payload?.data?.items) ? payload.data.items : [];
  const values = ["__all__", ...items];
  values.forEach((item) => {
    const option = document.createElement("button");
    option.className = "field-dropdown-option";
    option.type = "button";
    option.setAttribute("role", "option");
    option.dataset.debugRosItemOption = item;
    option.setAttribute("aria-selected", "false");
    option.textContent = item === "__all__" ? (debugRosAllText[kind] || "查看全部") : item;
    menu.appendChild(option);
  });
  selectDebugRosItem("__all__");
}

function setDebugInterfaceDropdownOpen(kind, open) {
  const dropdown = $(`debug-interface-${kind}-dropdown`);
  const button = $(`debug-interface-${kind}-button`);
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function debugInterfaceItemLabel(kind, item) {
  if (item === "__all__") return "查看全部";
  const items = state.debugInterfaceItems[kind] || [];
  const found = items.find((entry) => entry.id === item);
  return found?.label || item || "选择";
}

function selectDebugInterfaceItem(kind, item) {
  const input = $(`debug-interface-${kind}-item`);
  const button = $(`debug-interface-${kind}-button`);
  if (input) input.value = item;
  if (button) {
    button.textContent = debugInterfaceItemLabel(kind, item);
    button.classList.toggle("is-placeholder", !item);
  }
  document.querySelectorAll(`[data-debug-interface-kind="${kind}"]`).forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.debugInterfaceItemOption === item ? "true" : "false");
  });
}

async function loadDebugInterfaceItems(kind) {
  if (state.debugInterfaceItemsLoaded[kind]) return;
  if (state.debugInterfaceItemsLoading[kind]) return;
  const menu = $(`debug-interface-${kind}-menu`);
  const button = $(`debug-interface-${kind}-button`);
  if (!menu || !button) return;
  state.debugInterfaceItemsLoading[kind] = true;
  menu.innerHTML = "";
  state.debugInterfaceItems[kind] = [];
  selectDebugInterfaceItem(kind, "");
  button.textContent = "读取中...";
  button.classList.add("is-placeholder");
  let payload;
  try {
    payload = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: "debug-interface-items", args: { kind } }),
    });
  } finally {
    state.debugInterfaceItemsLoading[kind] = false;
  }
  const rawItems = Array.isArray(payload?.data?.items) ? payload.data.items : [];
  const items = rawItems
    .map((item) => {
      if (typeof item === "string") return { id: item, label: item };
      return { id: String(item?.id || ""), label: String(item?.label || item?.id || "") };
    })
    .filter((item) => item.id);
  state.debugInterfaceItems[kind] = items;
  state.debugInterfaceItemsLoaded[kind] = true;
  items.forEach((item) => {
    const option = document.createElement("button");
    option.className = "field-dropdown-option";
    option.type = "button";
    option.setAttribute("role", "option");
    option.dataset.debugInterfaceKind = kind;
    option.dataset.debugInterfaceItemOption = item.id;
    option.setAttribute("aria-selected", "false");
    option.textContent = item.label;
    menu.appendChild(option);
  });
  button.textContent = "选择";
  button.classList.add("is-placeholder");
}

function ensureDebugInterfaceItemsLoaded(panelName = "interface") {
  const kindsByPanel = {
    interface: ["agent", "http"],
    perception: ["perception"],
    motion: ["motion"],
  };
  (kindsByPanel[panelName] || []).forEach((kind) => loadDebugInterfaceItems(kind));
}

function setDebugStatusTargetDropdownOpen(open) {
  const dropdown = $("debug-status-target-dropdown");
  const button = $("debug-status-target-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDebugStatusTarget(target) {
  const input = $("debug-status-target");
  const button = $("debug-status-target-button");
  const value = debugStatusTargetText[target] ? target : "";
  if (input) input.value = value;
  if (button) {
    button.textContent = debugStatusTargetText[value] || "选择";
    button.classList.toggle("is-placeholder", !value);
  }
  document.querySelectorAll("[data-debug-status-target-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.debugStatusTargetOption === value ? "true" : "false");
  });
}

function setDebugLogLinesDropdownOpen(open) {
  const dropdown = $("debug-log-lines-dropdown");
  const button = $("debug-log-lines-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDebugLogLines(lines) {
  const input = $("debug-log-lines");
  const button = $("debug-log-lines-button");
  const value = debugLogLinesText[lines] ? String(lines) : "50";
  if (input) input.value = value;
  if (button) {
    button.textContent = debugLogLinesText[value] || "最近 50 条";
    button.classList.toggle("is-placeholder", !value);
  }
  document.querySelectorAll("[data-debug-log-lines-option]").forEach((option) => {
    const active = option.dataset.debugLogLinesOption === value;
    option.setAttribute("aria-selected", active ? "true" : "false");
    option.setAttribute("aria-pressed", active ? "true" : "false");
    option.classList.toggle("active", active);
  });
}

function setDebugReplayDropdownOpen(open) {
  const dropdown = $("debug-replay-dropdown");
  const button = $("debug-replay-button");
  if (!dropdown || !button) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDebugReplay(id) {
  const input = $("debug-replay-id");
  const button = $("debug-replay-button");
  const value = debugReplayText[id] ? id : "";
  if (input) input.value = value;
  if (button) {
    button.textContent = debugReplayText[value] || "选择";
    button.classList.toggle("is-placeholder", !value);
  }
  document.querySelectorAll("[data-debug-replay-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.debugReplayOption === value ? "true" : "false");
  });
}

function setDebugToolDropdownOpen(inputId, open) {
  const dropdown = $(`${inputId}-dropdown`);
  const button = $(`${inputId}-button`);
  if (!dropdown || !button) return;
  if (inputId === "debug-tool-hardware-action" && !value("debug-tool-hardware-target")) return;
  dropdown.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

async function loadDebugHardwareTargets() {
  if (state.debugHardwareTargetsLoaded || state.debugHardwareTargetsLoading) return;
  const menu = $("debug-tool-hardware-target-menu");
  const button = $("debug-tool-hardware-target-button");
  if (!menu || !button) return;
  state.debugHardwareTargetsLoading = true;
  menu.textContent = "";
  button.textContent = "读取中...";
  button.classList.add("is-placeholder");
  let payload;
  try {
    payload = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: "debug-interface-items", args: { kind: "hardware" } }),
    });
  } finally {
    state.debugHardwareTargetsLoading = false;
  }
  const items = (Array.isArray(payload?.data?.items) ? payload.data.items : [])
    .map((item) => ({
      id: String(item?.id || ""),
      label: String(item?.label || item?.id || ""),
      kind: String(item?.kind || "io"),
      channel: item?.channel,
      actions: Array.isArray(item?.actions) ? item.actions : [],
    }))
    .filter((item) => item.id && item.actions.length);
  state.debugHardwareTargets = items;
  state.debugHardwareTargetsLoaded = true;
  renderDebugHardwareTargetOptions(value("debug-tool-hardware-target"));
  renderDebugIoMonitor(items.map((item) => ({
    id: item.id,
    label: item.label,
    channel: item.channel,
    state: "CONFIGURED",
  })));
}

function debugHardwareTargetById(target) {
  return state.debugHardwareTargets.find((item) => item.id === target) || null;
}

function renderDebugHardwareTargetOptions(selected = "") {
  const menu = $("debug-tool-hardware-target-menu");
  const button = $("debug-tool-hardware-target-button");
  if (!menu || !button) return;
  menu.textContent = "";
  state.debugHardwareTargets.forEach((item) => {
    const option = document.createElement("button");
    option.className = "field-dropdown-option";
    option.type = "button";
    option.setAttribute("role", "option");
    option.dataset.debugToolOptionFor = "debug-tool-hardware-target";
    option.dataset.debugToolOption = item.id;
    option.setAttribute("aria-selected", item.id === selected ? "true" : "false");
    option.textContent = item.label;
    menu.appendChild(option);
  });
  debugToolDropdownText["debug-tool-hardware-target"] = Object.fromEntries(
    state.debugHardwareTargets.map((item) => [item.id, item.label])
  );
  const valid = state.debugHardwareTargets.some((item) => item.id === selected);
  selectDebugToolOption("debug-tool-hardware-target", valid ? selected : "");
}

function renderDebugHardwareActionOptions(target, selected = "") {
  const menu = $("debug-tool-hardware-action-menu");
  const button = $("debug-tool-hardware-action-button");
  if (!menu || !button) return;
  menu.textContent = "";
  const item = debugHardwareTargetById(target);
  const options = item?.actions || [];
  if (!options.length) {
    const empty = document.createElement("div");
    empty.className = "field-dropdown-empty";
    empty.textContent = "先选择通道";
    menu.appendChild(empty);
    if ($("debug-tool-hardware-action")) $("debug-tool-hardware-action").value = "";
    button.textContent = "先选择通道";
    button.classList.add("is-placeholder");
    return;
  }
  options.forEach((item) => {
    const option = document.createElement("button");
    option.className = "field-dropdown-option";
    option.type = "button";
    option.setAttribute("role", "option");
    option.dataset.debugToolOptionFor = "debug-tool-hardware-action";
    option.dataset.debugToolOption = item.value;
    option.setAttribute("aria-selected", item.value === selected ? "true" : "false");
    option.textContent = item.label;
    menu.appendChild(option);
  });
  debugToolDropdownText["debug-tool-hardware-action"] = Object.fromEntries(options.map((item) => [item.value, item.label]));
  selectDebugToolOption("debug-tool-hardware-action", options.some((item) => item.value === selected) ? selected : "");
}

function updateDebugPointsFromPayload(payload) {
  const points = Array.isArray(payload?.data?.points) ? payload.data.points : [];
  state.debugPoints = points
    .map((point) => ({
      name: String(point?.name || ""),
      arm: String(point?.arm || ""),
      pose: point?.pose || {},
    }))
    .filter((point) => point.name);
  state.debugPointsLoaded = true;
  renderDebugPointOptions();
}

async function loadDebugPoints() {
  if (state.debugPointsLoaded || state.debugPointsLoading) return;
  state.debugPointsLoading = true;
  try {
    const payload = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: "debug-tool-point-refresh", args: {} }),
    });
    updateDebugPointsFromPayload(payload);
  } finally {
    state.debugPointsLoading = false;
  }
}

function renderDebugPointOptions() {
  const menu = $("debug-tool-point-name-menu");
  if (!menu) return;
  const selected = value("debug-tool-point-name");
  menu.textContent = "";
  if (!state.debugPoints.length) {
    const empty = document.createElement("div");
    empty.className = "field-dropdown-empty";
    empty.textContent = "暂无点位";
    menu.appendChild(empty);
    return;
  }
  state.debugPoints.forEach((point) => {
    const option = document.createElement("button");
    option.className = "field-dropdown-option";
    option.type = "button";
    option.role = "option";
    option.dataset.debugPointOption = point.name;
    option.setAttribute("aria-selected", point.name === selected ? "true" : "false");
    option.textContent = point.arm ? `${point.name}（${debugToolArmText[point.arm] || point.arm}）` : point.name;
    menu.appendChild(option);
  });
}

function setDebugPointDropdownOpen(open) {
  const combo = $("debug-tool-point-name-combo");
  const button = $("debug-tool-point-name-button");
  if (!combo || !button) return;
  combo.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function selectDebugPoint(pointName) {
  const input = $("debug-tool-point-name");
  if (input) input.value = pointName;
  document.querySelectorAll("[data-debug-point-option]").forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.debugPointOption === pointName ? "true" : "false");
  });
}

function renderDebugIoMonitor(items = []) {
  const table = $("debug-io-table");
  if (!table) return;
  table.textContent = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "debug-io-empty";
    empty.textContent = "暂无 IO 配置或状态。";
    table.appendChild(empty);
    return;
  }
  const header = document.createElement("div");
  header.className = "debug-io-row is-header";
  ["名称", "通道", "状态"].forEach((text) => {
    const cell = document.createElement("div");
    cell.className = "debug-io-cell";
    cell.textContent = text;
    header.appendChild(cell);
  });
  table.appendChild(header);
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "debug-io-row";
    const actionLabels = Array.isArray(item.actions) ? item.actions.map((action) => action.label || action.value).filter(Boolean) : [];
    const statusText = item.state || "UNKNOWN";
    [item.label || item.id || "-", item.channel !== undefined ? `DO${item.channel}` : "-", statusText].forEach((text, index) => {
      const cell = document.createElement("div");
      cell.className = "debug-io-cell";
      cell.textContent = String(text);
      if (index === 2 && actionLabels.length) {
        cell.title = `可用动作：${actionLabels.join("、")}`;
      }
      row.appendChild(cell);
    });
    table.appendChild(row);
  });
}

function statusClass(status) {
  return `is-${String(status || "").toLowerCase()}`;
}

function renderDebugSummaryList(containerId, items = [], emptyText = "暂无数据。") {
  const container = $(containerId);
  if (!container) return;
  container.textContent = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "debug-summary-empty";
    empty.textContent = emptyText;
    container.appendChild(empty);
    return;
  }
  const header = document.createElement("div");
  header.className = "debug-summary-row is-header";
  ["名称", "状态", "信息"].forEach((text) => {
    const cell = document.createElement("div");
    cell.className = "debug-summary-cell";
    cell.textContent = text;
    header.appendChild(cell);
  });
  container.appendChild(header);
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "debug-summary-row";
    const name = document.createElement("div");
    name.className = "debug-summary-cell";
    name.textContent = String(item?.name || "-");
    const status = document.createElement("div");
    status.className = "debug-summary-cell";
    const pill = document.createElement("span");
    pill.className = `debug-status-pill ${statusClass(item?.status)}`;
    pill.textContent = statusText(item?.status);
    status.appendChild(pill);
    const message = document.createElement("div");
    message.className = "debug-summary-cell";
    message.textContent = String(item?.message || "");
    row.append(name, status, message);
    container.appendChild(row);
  });
}

function renderDebugErrorAggregate(errors = [], checkedEntries = 0, failureCount = 0) {
  const container = $("debug-error-aggregate-list");
  if (!container) return;
  container.textContent = "";
  if (!errors.length) {
    const empty = document.createElement("div");
    empty.className = "debug-summary-empty";
    empty.textContent = checkedEntries ? `最近 ${checkedEntries} 条命令中没有失败记录。` : "暂无命令历史。";
    container.appendChild(empty);
    return;
  }
  const header = document.createElement("div");
  header.className = "debug-summary-row is-header";
  ["命令", "次数", "最近信息"].forEach((text) => {
    const cell = document.createElement("div");
    cell.className = "debug-summary-cell";
    cell.textContent = text;
    header.appendChild(cell);
  });
  container.appendChild(header);
  errors.forEach((error) => {
    const row = document.createElement("div");
    row.className = "debug-summary-row";
    [error.command || "-", `${error.count || 0}/${failureCount || 0}`, error.latest_message || error.latest_stderr || "-"].forEach((text) => {
      const cell = document.createElement("div");
      cell.className = "debug-summary-cell";
      cell.textContent = String(text);
      row.appendChild(cell);
    });
    container.appendChild(row);
  });
}

function renderDebugPointList(points = []) {
  const container = $("debug-point-list");
  if (!container) return;
  container.textContent = "";
  if (!points.length) {
    const empty = document.createElement("div");
    empty.className = "debug-summary-empty";
    empty.textContent = "暂无已保存点位。";
    container.appendChild(empty);
    return;
  }
  const header = document.createElement("div");
  header.className = "debug-point-row is-header";
  ["名称", "机械臂", "来源"].forEach((text) => {
    const cell = document.createElement("div");
    cell.className = "debug-point-cell";
    cell.textContent = text;
    header.appendChild(cell);
  });
  container.appendChild(header);
  points.forEach((point) => {
    const row = document.createElement("div");
    row.className = "debug-point-row";
    [
      point?.name || "-",
      debugToolArmText[point?.arm] || point?.arm || "-",
      point?.source || point?.captured_at || "已保存",
    ].forEach((text) => {
      const cell = document.createElement("div");
      cell.className = "debug-point-cell";
      cell.textContent = String(text);
      row.appendChild(cell);
    });
    container.appendChild(row);
  });
}

function renderDebugTaskTrace(stages = []) {
  const container = $("debug-task-trace-list");
  if (!container) return;
  container.textContent = "";
  if (!stages.length) {
    const empty = document.createElement("div");
    empty.className = "debug-summary-empty";
    empty.textContent = "暂无任务链路。";
    container.appendChild(empty);
    return;
  }
  stages.forEach((stage) => {
    const row = document.createElement("div");
    row.className = "debug-task-stage-row";
    const name = document.createElement("div");
    name.className = "debug-task-stage-cell";
    name.appendChild(document.createTextNode(String(stage?.stage || "-")));
    name.appendChild(document.createElement("br"));
    const pill = document.createElement("span");
    pill.className = `debug-status-pill ${statusClass(stage?.status)}`;
    pill.textContent = statusText(stage?.status);
    name.appendChild(pill);
    const detail = document.createElement("div");
    detail.className = "debug-task-stage-cell";
    detail.textContent = `${stage?.message || ""}${stage?.check ? ` ${stage.check}` : ""}`;
    row.append(name, detail);
    container.appendChild(row);
  });
}

function selectDebugToolOption(inputId, option) {
  const input = $(inputId);
  const button = $(`${inputId}-button`);
  const labels = debugToolDropdownText[inputId] || {};
  if (input) input.value = option;
  if (button) {
    button.textContent = labels[option] || "选择";
    button.classList.toggle("is-placeholder", !option);
  }
  document.querySelectorAll(`[data-debug-tool-option-for="${inputId}"]`).forEach((node) => {
    const active = node.dataset.debugToolOption === option;
    node.setAttribute("aria-selected", active ? "true" : "false");
    node.setAttribute("aria-pressed", active ? "true" : "false");
    node.classList.toggle("active", active);
  });
  if (inputId === "debug-tool-hardware-target") {
    renderDebugHardwareActionOptions(option, "");
  }
}

function closeDebugToolDropdowns() {
  debugToolDropdownIds.forEach((inputId) => setDebugToolDropdownOpen(inputId, false));
}

function updateUploadClearButton() {
  const input = $("upload-file");
  const button = $("clear-upload-file");
  const fileName = $("upload-file-name");
  if (!input || !button) return;
  const selected = input.files && input.files.length;
  button.hidden = !selected;
  if (fileName) fileName.textContent = selected ? input.files[0].name : "未选择文件";
}

function clearUploadFileSelection() {
  const input = $("upload-file");
  if (input) input.value = "";
  if ($("model-video")) $("model-video").value = "";
  updateUploadClearButton();
}

async function uploadFile() {
  const input = $("upload-file");
  if (!input.files || !input.files[0]) {
    writeOutput("请选择一个文件。", "error");
    return;
  }
  const file = input.files[0];
  writeOutput([
    `上传中：${file.name}`,
    "",
    "正在保存素材，完成后这里会显示保存位置和下一步。",
  ].join("\n"), "running");
  const payload = await api(`/api/upload?name=${encodeURIComponent(file.name)}`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
  if (payload.ok) {
    if (!value("model-video") && /\.(mp4|mov|avi|mkv)$/i.test(file.name)) $("model-video").value = payload.path;
  }
  writeOutput(formatUploadResult(file, payload), payload?.ok === false ? "error" : "success");
}

function devSkillArgs() {
  const needsTeaching = devSkillNeedsTeaching();
  const noTeaching = !needsTeaching;
  return {
    name: value("dev-skill-name"),
    description: value("dev-skill-description"),
    owner: value("dev-skill-owner"),
    actionTemplate: value("dev-skill-template"),
    roles: devSkillSelectedRoles(),
    phases: needsTeaching ? listValue("dev-skill-phases") : [],
    argsSchema: value("dev-skill-args"),
    defaultArgs: value("dev-skill-default-args"),
    preconditions: value("dev-skill-preconditions"),
    unsupportedRequests: listValue("dev-skill-unsupported"),
    noTeaching,
    targetOptional: devSkillTargetOptional(),
  };
}

function validateJsonObjectField(issues, label, raw, { required = false } = {}) {
  const text = (raw || "").trim();
  if (!text) {
    if (required) issues.push({ field: label, message: `${label}不能为空。`, action: "没有参数时填写 {}。" });
    return;
  }
  try {
    const parsed = JSON.parse(text);
    if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") {
      issues.push({ field: label, message: `${label}必须是 JSON 对象。`, action: "请填写形如 {} 或 {\"key\": \"value\"} 的内容。" });
    }
  } catch {
    issues.push({ field: label, message: `${label}不是有效 JSON。`, action: "检查引号、逗号和括号是否完整。" });
  }
}

function validateJsonValueField(issues, label, raw) {
  const text = (raw || "").trim();
  if (!text) return;
  try {
    JSON.parse(text);
  } catch {
    issues.push({ field: label, message: `${label}不是有效 JSON。`, action: "可以填数组、对象、字符串或留空；请检查 JSON 格式。" });
  }
}

function devSkillValidationIssues(args) {
  const issues = [];
  if (!args.name) {
    issues.push({ field: "名称", message: "名称不能为空。", action: "填写英文/下划线形式的技能名，例如 pick_up_object。" });
  } else if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(args.name)) {
    issues.push({ field: "名称", message: "名称格式不正确。", action: "只能使用字母、数字和下划线，且不能以数字开头。" });
  }
  if (!args.description) issues.push({ field: "描述", message: "描述不能为空。", action: "用一句话说明这个技能做什么。" });
  if (!args.owner) issues.push({ field: "执行主体", message: "未选择执行主体。", action: "选择机械臂、相机、外部设备等实际执行者。" });
  if (!args.actionTemplate) issues.push({ field: "动作模版", message: "未选择动作模版。", action: "选择该技能最终调用的 action template。" });
  if (!args.targetOptional && !args.roles.length) {
    issues.push({ field: "适用物体类型", message: "未选择 roles。", action: "选择至少一个 roles，或选择“不针对具体物体”。" });
  }
  if (!args.noTeaching && !args.phases.length) {
    issues.push({ field: "示教点", message: "需要示教时必须填写示教点。", action: "填写一个或多个 phase，例如 approach, grasp, retract。" });
  }
  validateJsonObjectField(issues, "参数", args.argsSchema, { required: true });
  validateJsonObjectField(issues, "默认参数", args.defaultArgs);
  validateJsonValueField(issues, "前置条件", args.preconditions);
  return issues;
}

function devHardwareArgs() {
  return {
    name: value("dev-hardware-name"),
    hardwareType: value("dev-hardware-type"),
    integration: value("dev-hardware-integration"),
    connection: value("dev-hardware-connection"),
    safety: value("dev-hardware-safety"),
    calibration: value("dev-hardware-calibration"),
    capability: value("dev-hardware-capability"),
    newCoreAction: bool("dev-hardware-new-core-action"),
  };
}

function devHardwareValidationIssues(args) {
  const issues = [];
  if (!args.name) issues.push({ field: "名称", message: "硬件名称不能为空。", action: "填写一个唯一硬件名，例如 pump_1 或 depth_camera_1。" });
  if (!args.hardwareType) issues.push({ field: "硬件类型", message: "未选择硬件类型。", action: "选择机械臂、夹爪、IO、相机、外部设备等类型。" });
  if (!args.integration) issues.push({ field: "接入方式", message: "未选择接入方式。", action: "选择 ROS、数字 IO、Executor、Provider 或 Perception Provider。" });
  [
    ["连接信息", args.connection],
    ["安全限制", args.safety],
    ["标定信息", args.calibration],
    ["外部能力", args.capability],
  ].forEach(([label, raw]) => {
    validateJsonObjectField(issues, label, raw);
  });
  return issues;
}

function formatDevelopmentValidationIssues(title, issues) {
  return [
    `${title}未通过`,
    "",
    "需要修改：",
    ...issues.map((issue) => `- ${issue.field}：${issue.message} ${issue.action}`),
    "",
    "修改后重新点击“校验”。保存按钮保持锁定。",
  ].join("\n");
}

function validateAgentRunArgs(args) {
  if (!args.instruction) return "请填写任务指令。";
  if (args.real && !args.confirmed) return "真机执行前请先确认现场安全。";
  return "";
}

function setPlanReviewVisible(visible, executable = false) {
  const controls = $("plan-review-controls");
  if (controls) controls.hidden = !visible;
  const confirmButton = document.querySelector('[data-action="agent-plan-confirm"]');
  if (confirmButton) confirmButton.disabled = visible && !executable;
}

function clearPendingPlanReview() {
  state.pendingRun = null;
  const feedback = $("plan-feedback");
  if (feedback) feedback.value = "";
  setPlanReviewVisible(false);
}

function setDeleteObjectModalVisible(visible, objectName = "") {
  const modal = $("delete-object-modal");
  const message = $("delete-object-message");
  if (!modal) return;
  pendingDeleteObjectName = visible ? objectName : "";
  modal.hidden = !visible;
  if (message) message.textContent = objectName ? `确认删除“${objectName}”的物体信息吗？` : "确认删除该物体信息吗？";
  if (visible) $("delete-object-confirm")?.focus();
}

async function confirmDeleteObject() {
  const objectName = pendingDeleteObjectName;
  if (!objectName) {
    setDeleteObjectModalVisible(false);
    return;
  }
  setDeleteObjectModalVisible(false);
  const payload = await run("usage-delete", { name: objectName });
  if (payload.ok) await loadOptionLists();
  return payload;
}

function runDebugCheck() {
  const check = value("debug-check");
  if (!check) {
    writeOutput("请选择检查项目。", "error");
    return;
  }
  if (check === "check-profile-all") return run("check-profile", { profile: "all" });
  return run(check);
}

function runDebugRosQuery() {
  const kind = value("debug-ros-kind");
  const item = value("debug-ros-item");
  if (!kind) {
    writeOutput("请选择 ROS 类型。", "error");
    return;
  }
  if (!item) {
    writeOutput("请选择要查看的对象，或选择查看全部。", "error");
    return;
  }
  if (item === "__all__") return run("ros-list", { kind });
  if (kind === "topic") return run("ros-topic-once", { topic: item });
  if (kind === "service") return run("ros-service-type", { name: item });
  if (kind === "action") return run("ros-action-info", { name: item });
  if (kind === "node") return run("ros-node-info", { name: item });
}

function runDebugStatusOverview() {
  const target = value("debug-status-target");
  if (!target) {
    writeOutput("请选择查看范围。", "error");
    return;
  }
  return run("debug-status-overview", {
    target,
    servicePrefix: value("debug-status-service-prefix"),
  });
}

function runDebugLogView() {
  if (!value("debug-log-lines")) {
    writeOutput("请选择日志范围。", "error");
    return;
  }
  return run("debug-log-view", {
    lines: numberValue("debug-log-lines"),
  });
}

async function runDebugLiveOverview() {
  const payload = await run("debug-live-overview");
  if (payload?.data?.overview) {
    renderDebugSummaryList("debug-live-overview-list", payload.data.overview, "暂无实时状态。");
  }
  return payload;
}

async function runDebugErrorAggregate() {
  const payload = await run("debug-error-aggregate", { lines: 80 });
  if (payload?.data) {
    renderDebugErrorAggregate(payload.data.errors || [], payload.data.checked_entries || 0, payload.data.failure_count || 0);
  }
  return payload;
}

async function runDebugMotionState() {
  const payload = await run("debug-motion-state");
  if (payload?.data?.motion) {
    renderDebugSummaryList("debug-motion-state-list", payload.data.motion, "暂无运动状态。");
  }
  return payload;
}

async function runDebugPointList() {
  const payload = await run("debug-point-list");
  const points = Array.isArray(payload?.data?.points) ? payload.data.points : [];
  if (payload?.ok) {
    renderDebugPointList(points);
    updateDebugPointsFromPayload(payload);
  }
  return payload;
}

async function runDebugTaskTrace() {
  const instruction = value("debug-task-trace-instruction");
  if (!instruction) {
    writeOutput("请输入要调试的自然语言任务指令。", "error");
    return;
  }
  const payload = await run("debug-task-trace", { instruction });
  if (payload?.data?.stages) renderDebugTaskTrace(payload.data.stages);
  return payload;
}

function runDebugInterfaceTeach() {
  return run("debug-interface-teach", {
    servicePrefix: value("debug-interface-teach-prefix"),
  });
}

function runDebugInterface(kind) {
  const item = value(`debug-interface-${kind}-item`);
  if (!item) {
    writeOutput("请选择要查看的对象。", "error");
    return;
  }
  return run(`debug-interface-${kind}`, { item });
}

function runDebugPerceptionTf() {
  const source = value("debug-perception-tf-source");
  const target = value("debug-perception-tf-target");
  if (!source) {
    writeOutput("请填写源 Frame。", "error");
    return;
  }
  if (!target) {
    writeOutput("请填写目标 Frame。", "error");
    return;
  }
  if (source === target) {
    writeOutput("源 Frame 和目标 Frame 不能相同。", "error");
    return;
  }
  return run("debug-perception-tf", { source, target });
}

function renderDebugTfFrameOptions(frames) {
  state.debugTfFrames = Array.isArray(frames) ? frames.filter(Boolean) : [];
  ["source", "target"].forEach((kind) => {
    const menu = $(`debug-perception-tf-${kind}-menu`);
    if (!menu) return;
    menu.textContent = "";
    if (!state.debugTfFrames.length) {
      const empty = document.createElement("div");
      empty.className = "field-dropdown-empty";
      empty.textContent = "暂无 Frame";
      menu.appendChild(empty);
      return;
    }
    state.debugTfFrames.forEach((frame) => {
      const option = document.createElement("button");
      option.className = "field-dropdown-option";
      option.type = "button";
      option.role = "option";
      option.dataset.debugTfFrameFor = kind;
      option.dataset.debugTfFrameOption = frame;
      option.textContent = frame;
      option.setAttribute("aria-selected", value(`debug-perception-tf-${kind}`) === frame ? "true" : "false");
      menu.appendChild(option);
    });
  });
}

function setDebugTfFrameDropdownOpen(kind, open) {
  const combo = $(`debug-perception-tf-${kind}-combo`);
  const button = $(`debug-perception-tf-${kind}-button`);
  if (!combo || !button) return;
  combo.classList.toggle("open", open);
  button.setAttribute("aria-expanded", open ? "true" : "false");
}

function closeDebugTfFrameDropdowns() {
  ["source", "target"].forEach((kind) => setDebugTfFrameDropdownOpen(kind, false));
}

function selectDebugTfFrame(kind, frame) {
  const input = $(`debug-perception-tf-${kind}`);
  if (input) input.value = frame;
  document.querySelectorAll(`[data-debug-tf-frame-for="${kind}"]`).forEach((option) => {
    option.setAttribute("aria-selected", option.dataset.debugTfFrameOption === frame ? "true" : "false");
  });
}

async function runDebugPerceptionTfFrames() {
  const payload = await run("debug-perception-tf-frames");
  if (payload?.ok) renderDebugTfFrameOptions(payload?.data?.frames || []);
  return payload;
}

function runDebugPerceptionTfTree() {
  return run("debug-perception-tf-tree");
}

function runDebugPerceptionVisual(item) {
  return run("debug-perception-visual", { item });
}

function runDebugToolHardware() {
  const target = value("debug-tool-hardware-target");
  const action = value("debug-tool-hardware-action");
  if (!target) {
    writeOutput("请选择硬件 IO 通道。", "error");
    return;
  }
  if (!action) {
    writeOutput("请选择硬件 IO 动作。", "error");
    return;
  }
  if (!bool("debug-tool-hardware-confirm")) {
    writeOutput("执行硬件控制前请先确认现场安全。", "error");
    return;
  }
  return run("debug-tool-hardware", {
    target,
    action,
    confirmed: bool("debug-tool-hardware-confirm"),
    pulseMs: numberValue("debug-tool-hardware-pulse-ms") || 300,
  });
}

function runDebugToolJog() {
  const arm = value("debug-tool-jog-arm");
  const mode = value("debug-tool-jog-mode");
  const axis = value("debug-tool-jog-axis");
  if (!arm) {
    writeOutput("请选择点动机械臂。", "error");
    return;
  }
  if (!mode) {
    writeOutput("请选择点动模式。", "error");
    return;
  }
  if (!axis) {
    writeOutput("请选择点动方向。", "error");
    return;
  }
  if (!bool("debug-tool-jog-confirm")) {
    writeOutput("点动前请先确认现场安全。", "error");
    return;
  }
  return run("debug-tool-jog", {
    arm,
    mode,
    axis,
    step: numberValue("debug-tool-jog-step") || 5,
    speed: numberValue("debug-tool-jog-speed") || 10,
    confirmed: bool("debug-tool-jog-confirm"),
  });
}

async function runDebugToolPointRefresh() {
  const payload = await run("debug-tool-point-refresh");
  if (payload?.ok) updateDebugPointsFromPayload(payload);
  return payload;
}

async function runDebugToolPointSave() {
  const arm = value("debug-tool-jog-arm");
  const name = value("debug-tool-point-record-name");
  if (!arm) {
    writeOutput("请选择点位所属机械臂。", "error");
    return;
  }
  if (!name) {
    writeOutput("请填写点位名称。", "error");
    return;
  }
  const payload = await run("debug-tool-point-save", { arm, name });
  if (payload?.ok) {
    updateDebugPointsFromPayload(payload);
    selectDebugPoint(name);
  }
  return payload;
}

function runDebugToolPointMove() {
  const arm = value("debug-tool-jog-arm");
  const point = value("debug-tool-point-name");
  if (!arm) {
    writeOutput("请选择点位所属机械臂。", "error");
    return;
  }
  if (!point) {
    writeOutput("请填写要回到的点位名。", "error");
    return;
  }
  if (!bool("debug-tool-point-confirm")) {
    writeOutput("回到点位前请先确认现场安全。", "error");
    return;
  }
  return run("debug-tool-point-move", {
    arm,
    point,
    confirmed: bool("debug-tool-point-confirm"),
  });
}

async function runDebugToolIoMonitor() {
  const payload = await run("debug-tool-io-monitor");
  const items = Array.isArray(payload?.data?.io) ? payload.data.io : [];
  if (payload?.ok) renderDebugIoMonitor(items);
  return payload;
}

function runDebugToolIoHistory() {
  return run("debug-tool-io-history", { lines: 50 });
}

function runDebugReportGenerate() {
  return run("debug-report-generate");
}

function runDebugReplayLoad() {
  const id = value("debug-replay-id");
  if (!id) {
    writeOutput("请选择回放样例。", "error");
    setDebugCardStatus("debug-replay-status", "请选择回放样例", false);
    return;
  }
  return run("debug-replay-load", { id });
}

async function handleAction(action) {
  if (action === "upload-file") return uploadFile();
  if (action === "development-skill-template-apply") return applyDevSkillPreset();
  if (action === "development-skill-template-clear") return clearDevSkillForm("已清理技能模版内容。");
  if (action === "development-skill-preview") return previewSelectedDevelopmentSkill();
  if (action === "development-skill-load") return loadSelectedDevelopmentSkill();
  if (action === "development-skill-clear") return clearDevSkillForm("已清空预览/载入的技能内容。");
  if (action === "development-hardware-template-apply") return applyDevHardwarePreset();
  if (action === "development-hardware-template-clear") return clearDevHardwareForm("已清理硬件模版内容。");
  if (action === "development-skill-save") {
    if (!state.developmentValidation.skill) {
      writeOutput("请先点击“校验”。校验通过后才能保存技能。", "error");
      return;
    }
    const args = devSkillArgs();
    const issues = devSkillValidationIssues(args);
    if (issues.length) {
      setDevelopmentSaveEnabled("skill", false);
      writeOutput(formatDevelopmentValidationIssues("技能校验", issues), "error");
      return;
    }
    const payload = await run("development-skill-upsert", args);
    if (payload.ok) {
      upsertDevelopmentDraft({
        kind: "skill",
        name: args.name,
        status: "已保存",
        form: skillFormItemFromArgs(args),
      });
      await loadOptionLists();
      await loadDevelopmentSkills(true);
    }
    return payload;
  }
  if (action === "hardware-extension-draft") {
    if (!state.developmentValidation.hardware) {
      writeOutput("请先点击“校验”。校验通过后才能保存硬件。", "error");
      return;
    }
    const args = devHardwareArgs();
    const issues = devHardwareValidationIssues(args);
    if (issues.length) {
      setDevelopmentSaveEnabled("hardware", false);
      writeOutput(formatDevelopmentValidationIssues("硬件校验", issues), "error");
      return;
    }
    const payload = await run("hardware-extension-draft", args);
    if (payload.ok) {
      upsertDevelopmentDraft({
        kind: "hardware",
        name: args.name,
        status: "已保存",
        form: hardwareFormItemFromArgs(args),
      });
    }
    return payload;
  }
  if (action === "hardware-extension-check") {
    const args = devHardwareArgs();
    const issues = devHardwareValidationIssues(args);
    if (issues.length) {
      setDevelopmentSaveEnabled("hardware", false);
      writeOutput(formatDevelopmentValidationIssues("硬件校验", issues), "error");
      return;
    }
    const payload = await run("hardware-extension-check", args);
    setDevelopmentSaveEnabled("hardware", !!payload?.ok);
    return payload;
  }
  if (action === "usage-save") {
    const args = {
      name: value("object-name"),
      roles: selectedValues("object-roles-options"),
      skills: selectedValues("object-skills-options"),
      metadata: objectSupplementMetadata(),
    };
    const error = validateUsageArgs(args);
    if (error) {
      writeOutput(error, "error");
      return;
    }
    const payload = await run("usage-upsert", args);
    if (payload.ok) {
      await loadOptionLists();
      showObjectSupplementPrompt(args, payload);
    }
    return payload;
  }
  if (action === "usage-show") {
    if (queryObjectName() === ALL_OBJECTS_OPTION) return run("usage-list");
    return run("usage-show", { name: queryObjectName() });
  }
  if (action === "usage-delete") {
    const objectName = queryObjectName();
    if (!objectName || objectName === ALL_OBJECTS_OPTION) {
      writeOutput("请选择一个具体物体后再删除。", "error");
      return;
    }
    setDeleteObjectModalVisible(true, objectName);
    return;
  }
  if (action === "model-check") return run("model-check");
  if (action === "model-reconstruct") {
    return run("model-reconstruct", {
      objectName: value("object-name"),
      video: value("model-video"),
      outputDir: defaultModelOutputDir(),
      overwrite: true,
    });
  }
  if (action === "model-install") {
    return run("model-install", {
      objectName: value("object-name"),
      modelDir: defaultModelOutputDir(),
      roles: selectedValues("object-roles-options"),
      skills: selectedValues("object-skills-options"),
      overwrite: true,
    });
  }
  if (action === "robot-system-status") return run("robot-system-status");
  if (action === "agent-run") {
    const args = {
      instruction: value("task-text"),
      real: true,
      confirmed: bool("robot-system-confirm"),
    };
    const error = validateAgentRunArgs(args);
    if (error) {
      const confirmStrip = $("robot-system-confirm-strip");
      confirmStrip?.classList.add("needs-attention");
      confirmStrip?.scrollIntoView({ behavior: "smooth", block: "center" });
      if (!args.confirmed) $("robot-system-confirm")?.focus({ preventScroll: true });
      window.setTimeout(() => confirmStrip?.classList.remove("needs-attention"), 4000);
      writeOutput(error, "error");
      return;
    }
    const modePayload = await run("robot-system-switch", {
      mode: "autonomous",
      confirmed: true,
      operatorReady: true,
      x: "",
      y: "",
      yaw: "",
    });
    if (!modePayload?.ok) return modePayload;
    clearPendingPlanReview();
    return run("agent-plan-preview", args);
  }
  if (action === "agent-plan-confirm") {
    const args = state.pendingRun || {
      instruction: value("task-text"),
      real: true,
      confirmed: bool("robot-system-confirm"),
    };
    args.real = true;
    args.confirmed = bool("robot-system-confirm");
    args.feedback = value("plan-feedback");
    const error = validateAgentRunArgs(args);
    if (error) {
      writeOutput(error, "error");
      return;
    }
    return run("agent-run-confirmed", args);
  }
  if (action === "agent-plan-feedback") {
    const args = state.pendingRun || {
      instruction: value("task-text"),
      real: true,
      confirmed: bool("robot-system-confirm"),
    };
    const feedback = value("plan-feedback");
    if (!feedback) {
      writeOutput("请先填写计划反馈。", "error");
      return;
    }
    args.feedback = feedback;
    return run("agent-plan-preview", args);
  }
  if (action === "agent-plan-cancel") {
    clearPendingPlanReview();
    writeOutput("已取消本次任务执行。", "success");
    return;
  }
  if (action === "check-startup") return run("check-startup");
  if (action === "check-profile-all") return run("check-profile", { profile: "all" });
  if (action === "check-usage") return run("check-usage");
  if (action === "usage-summary") return run("usage-summary");
  if (action && action.startsWith("hardware-extension-")) {
    return run("hardware-extension-info", { item: action.replace("hardware-extension-", "") });
  }
  if (action === "check-development") {
    const args = devSkillArgs();
    const issues = devSkillValidationIssues(args);
    if (issues.length) {
      setDevelopmentSaveEnabled("skill", false);
      writeOutput(formatDevelopmentValidationIssues("技能校验", issues), "error");
      return;
    }
    const payload = await run("check-profile", { profile: "development" });
    setDevelopmentSaveEnabled("skill", !!payload?.ok);
    return payload;
  }
  if (action === "check-open") return run("check-profile", { profile: "open" });
  if (action === "check-calibration") return run("check-calibration");
  if (action === "check-smoke") return run("check-smoke");
  if (action === "check-run-all") return run("check-run-all");
  if (action === "ros-joint") return run("ros-joint-once");
  if (action === "debug-check-run") return runDebugCheck();
  if (action === "debug-ros-query-run") return runDebugRosQuery();
  if (action === "debug-status-overview") return runDebugStatusOverview();
  if (action === "debug-status-machine") return run("debug-status-machine");
  if (action === "debug-log-view") return runDebugLogView();
  if (action === "debug-report-generate") return runDebugReportGenerate();
  if (action === "debug-session-start") return run("debug-session-start");
  if (action === "debug-session-snapshot") return run("debug-session-snapshot");
  if (action === "debug-session-list") return run("debug-session-list");
  if (action === "debug-protocol-view") return run("debug-protocol-view");
  if (action === "debug-replay-list") return run("debug-replay-list");
  if (action === "debug-replay-load-selected") return runDebugReplayLoad();
  if (action === "debug-error-classify") return run("debug-error-classify", { lines: 80 });
  if (action === "debug-live-overview") return runDebugLiveOverview();
  if (action === "debug-error-aggregate") return runDebugErrorAggregate();
  if (action === "debug-interface-http") return runDebugInterface("http");
  if (action === "debug-interface-agent") return runDebugInterface("agent");
  if (action === "debug-interface-teach") return runDebugInterfaceTeach();
  if (action === "debug-interface-motion") return runDebugInterface("motion");
  if (action === "debug-interface-hardware") return runDebugInterface("hardware");
  if (action === "debug-interface-perception") return runDebugInterface("perception");
  if (action.startsWith("debug-perception-visual-")) return runDebugPerceptionVisual(action.replace("debug-perception-visual-", ""));
  if (action === "debug-perception-tf-frames") return runDebugPerceptionTfFrames();
  if (action === "debug-perception-tf-tree") return runDebugPerceptionTfTree();
  if (action === "debug-perception-tf") return runDebugPerceptionTf();
  if (action === "debug-motion-state") return runDebugMotionState();
  if (action === "debug-point-list") return runDebugPointList();
  if (action === "debug-task-trace") return runDebugTaskTrace();
  if (action === "debug-tool-jog") return runDebugToolJog();
  if (action === "debug-tool-point-refresh") return runDebugToolPointRefresh();
  if (action === "debug-tool-point-save") return runDebugToolPointSave();
  if (action === "debug-tool-point-move") return runDebugToolPointMove();
  if (action === "debug-tool-io-monitor") return runDebugToolIoMonitor();
  if (action === "debug-tool-io-history") return runDebugToolIoHistory();
  if (action === "debug-tool-hardware") return runDebugToolHardware();
}

document.addEventListener("click", (event) => {
  const switchLabel = event.target.closest(".ios-switch");
  if (switchLabel && event.target.tagName !== "INPUT") {
    const input = switchLabel.querySelector('input[type="checkbox"]');
    if (input && !input.disabled) {
      event.preventDefault();
      input.checked = !input.checked;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
    return;
  }
  if (!event.target.closest("#mode-dropdown")) setModeDropdownOpen(false);
  if (!event.target.closest("#robot-system-mode-dropdown")) setRobotSystemModeDropdownOpen(false);
  if (!event.target.closest("#object-query-dropdown")) setObjectQueryDropdownOpen(false);
  if (!event.target.closest("#dev-skill-preset-dropdown")) setDevSkillPresetDropdownOpen(false);
  if (!event.target.closest("#dev-skill-existing-dropdown")) setDevSkillExistingDropdownOpen(false);
  if (!event.target.closest("#dev-skill-owner-dropdown")) setDevSkillOwnerDropdownOpen(false);
  if (!event.target.closest("#dev-skill-template-dropdown")) setDevSkillTemplateDropdownOpen(false);
  if (!event.target.closest("#dev-hardware-preset-dropdown")) setDevHardwarePresetDropdownOpen(false);
  if (!event.target.closest("#dev-hardware-type-dropdown")) setDevHardwareTypeDropdownOpen(false);
  if (!event.target.closest("#dev-hardware-integration-dropdown")) setDevHardwareIntegrationDropdownOpen(false);
  if (!event.target.closest("#debug-check-dropdown")) setDebugCheckDropdownOpen(false);
  if (!event.target.closest("#debug-ros-item-dropdown")) setDebugRosItemDropdownOpen(false);
  ["agent", "perception", "http", "motion", "hardware"].forEach((kind) => {
    if (!event.target.closest(`#debug-interface-${kind}-dropdown`)) setDebugInterfaceDropdownOpen(kind, false);
  });
  ["source", "target"].forEach((kind) => {
    if (!event.target.closest(`#debug-perception-tf-${kind}-combo`)) setDebugTfFrameDropdownOpen(kind, false);
  });
  if (!event.target.closest("#debug-tool-point-name-combo")) setDebugPointDropdownOpen(false);
  if (!event.target.closest("#debug-status-target-dropdown")) setDebugStatusTargetDropdownOpen(false);
  if (!event.target.closest("#debug-log-lines-dropdown")) setDebugLogLinesDropdownOpen(false);
  if (!event.target.closest("#debug-replay-dropdown")) setDebugReplayDropdownOpen(false);
  debugToolDropdownIds.forEach((inputId) => {
    if (!event.target.closest(`#${inputId}-dropdown`)) setDebugToolDropdownOpen(inputId, false);
  });
  closeOpenMultiSelects(event.target);
  const target = event.target.closest("button");
  if (!target) return;
  if (target.id === "mode-dropdown-button") {
    setModeDropdownOpen(!$("mode-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.modeOption) {
    showMode(target.dataset.modeOption);
    setModeDropdownOpen(false);
    return;
  }
  if (target.id === "robot-system-mode-button") {
    setRobotSystemModeDropdownOpen(!$("robot-system-mode-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.robotSystemModeOption !== undefined) {
    selectRobotSystemMode(target.dataset.robotSystemModeOption);
    setRobotSystemModeDropdownOpen(false);
    return;
  }
  if (target.dataset.objectQueryMode) {
    selectObjectQueryMode(target.dataset.objectQueryMode);
    return;
  }
  if (target.dataset.devSkillCreateMode) {
    selectDevSkillCreateMode(target.dataset.devSkillCreateMode);
    return;
  }
  if (target.dataset.devHardwareCreateMode) {
    selectDevHardwareCreateMode(target.dataset.devHardwareCreateMode);
    return;
  }
  if (target.id === "debug-replay-button") {
    setDebugReplayDropdownOpen(!$("debug-replay-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.debugReplayOption !== undefined) {
    selectDebugReplay(target.dataset.debugReplayOption);
    setDebugReplayDropdownOpen(false);
    return;
  }
  if (target.dataset.jogStepPreset !== undefined) {
    const input = $("debug-tool-jog-step");
    if (input) input.value = target.dataset.jogStepPreset;
    return;
  }
  if (target.dataset.jogSpeedPreset !== undefined) {
    const input = $("debug-tool-jog-speed");
    if (input) input.value = target.dataset.jogSpeedPreset;
    return;
  }
  if (target.dataset.developmentDraftLoad) {
    loadDevelopmentDraft(target.dataset.developmentDraftLoad);
    return;
  }
  if (target.id === "object-query-button") {
    if ($("object-query-dropdown")?.classList.contains("is-disabled")) return;
    setObjectQueryDropdownOpen(!$("object-query-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.objectQueryOption !== undefined) {
    selectObjectQuery(target.dataset.objectQueryOption);
    setObjectQueryDropdownOpen(false);
    return;
  }
  if (target.id === "dev-skill-preset-button") {
    setDevSkillPresetDropdownOpen(!$("dev-skill-preset-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.devSkillPresetOption !== undefined) {
    selectDevSkillPreset(target.dataset.devSkillPresetOption);
    setDevSkillPresetDropdownOpen(false);
    return;
  }
  if (target.id === "dev-skill-existing-button") {
    setDevSkillExistingDropdownOpen(!$("dev-skill-existing-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.devSkillExistingOption !== undefined) {
    selectDevSkillExisting(target.dataset.devSkillExistingOption);
    setDevSkillExistingDropdownOpen(false);
    return;
  }
  if (target.id === "dev-skill-owner-button") {
    setDevSkillOwnerDropdownOpen(!$("dev-skill-owner-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.devSkillOwnerOption !== undefined) {
    selectDevSkillOwner(target.dataset.devSkillOwnerOption);
    markDevelopmentDirty("skill");
    setDevSkillOwnerDropdownOpen(false);
    return;
  }
  if (target.id === "dev-skill-template-button") {
    setDevSkillTemplateDropdownOpen(!$("dev-skill-template-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.devSkillTemplateOption !== undefined) {
    selectDevSkillTemplate(target.dataset.devSkillTemplateOption);
    markDevelopmentDirty("skill");
    setDevSkillTemplateDropdownOpen(false);
    return;
  }
  if (target.id === "dev-hardware-preset-button") {
    setDevHardwarePresetDropdownOpen(!$("dev-hardware-preset-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.devHardwarePresetOption !== undefined) {
    selectDevHardwarePreset(target.dataset.devHardwarePresetOption);
    setDevHardwarePresetDropdownOpen(false);
    return;
  }
  if (target.id === "dev-hardware-type-button") {
    setDevHardwareTypeDropdownOpen(!$("dev-hardware-type-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.devHardwareTypeOption !== undefined) {
    selectDevHardwareType(target.dataset.devHardwareTypeOption);
    markDevelopmentDirty("hardware");
    setDevHardwareTypeDropdownOpen(false);
    return;
  }
  if (target.id === "dev-hardware-integration-button") {
    setDevHardwareIntegrationDropdownOpen(!$("dev-hardware-integration-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.devHardwareIntegrationOption !== undefined) {
    selectDevHardwareIntegration(target.dataset.devHardwareIntegrationOption);
    markDevelopmentDirty("hardware");
    setDevHardwareIntegrationDropdownOpen(false);
    return;
  }
  if (target.id === "debug-check-button") {
    setDebugCheckDropdownOpen(!$("debug-check-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.debugCheckOption !== undefined) {
    selectDebugCheck(target.dataset.debugCheckOption);
    setDebugCheckDropdownOpen(false);
    return;
  }
  if (target.dataset.debugRosKindOption !== undefined) {
    selectDebugRosKind(target.dataset.debugRosKindOption);
    return;
  }
  if (target.id === "debug-ros-item-button") {
    setDebugRosItemDropdownOpen(!$("debug-ros-item-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.debugRosItemOption !== undefined) {
    selectDebugRosItem(target.dataset.debugRosItemOption);
    setDebugRosItemDropdownOpen(false);
    return;
  }
  if (target.id?.startsWith("debug-interface-") && target.id.endsWith("-button")) {
    const kind = target.id.replace("debug-interface-", "").replace("-button", "");
    if (["agent", "perception", "http", "motion", "hardware"].includes(kind)) {
      setDebugInterfaceDropdownOpen(kind, !$(`debug-interface-${kind}-dropdown`).classList.contains("open"));
      return;
    }
  }
  if (target.dataset.debugInterfaceItemOption !== undefined) {
    const kind = target.dataset.debugInterfaceKind;
    if (["agent", "perception", "http", "motion", "hardware"].includes(kind)) {
      selectDebugInterfaceItem(kind, target.dataset.debugInterfaceItemOption);
      setDebugInterfaceDropdownOpen(kind, false);
      return;
    }
  }
  if (target.id?.startsWith("debug-perception-tf-") && target.id.endsWith("-button")) {
    const kind = target.id.replace("debug-perception-tf-", "").replace("-button", "");
    if (["source", "target"].includes(kind)) {
      setDebugTfFrameDropdownOpen(kind, !$(`debug-perception-tf-${kind}-combo`).classList.contains("open"));
      return;
    }
  }
  if (target.dataset.debugTfFrameOption !== undefined) {
    const kind = target.dataset.debugTfFrameFor;
    if (["source", "target"].includes(kind)) {
      selectDebugTfFrame(kind, target.dataset.debugTfFrameOption);
      setDebugTfFrameDropdownOpen(kind, false);
      return;
    }
  }
  if (target.id === "debug-tool-point-name-button") {
    setDebugPointDropdownOpen(!$("debug-tool-point-name-combo").classList.contains("open"));
    return;
  }
  if (target.dataset.debugPointOption !== undefined) {
    selectDebugPoint(target.dataset.debugPointOption);
    setDebugPointDropdownOpen(false);
    return;
  }
  if (target.id === "debug-status-target-button") {
    setDebugStatusTargetDropdownOpen(!$("debug-status-target-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.debugStatusTargetOption !== undefined) {
    selectDebugStatusTarget(target.dataset.debugStatusTargetOption);
    setDebugStatusTargetDropdownOpen(false);
    return;
  }
  if (target.id === "debug-log-lines-button") {
    setDebugLogLinesDropdownOpen(!$("debug-log-lines-dropdown").classList.contains("open"));
    return;
  }
  if (target.dataset.debugLogLinesOption !== undefined) {
    selectDebugLogLines(target.dataset.debugLogLinesOption);
    setDebugLogLinesDropdownOpen(false);
    return;
  }
  if (target.id && debugToolDropdownIds.includes(target.id.replace("-button", ""))) {
    const inputId = target.id.replace("-button", "");
    setDebugToolDropdownOpen(inputId, !$(`${inputId}-dropdown`).classList.contains("open"));
    return;
  }
  if (target.dataset.debugToolOptionFor !== undefined) {
    selectDebugToolOption(target.dataset.debugToolOptionFor, target.dataset.debugToolOption || "");
    setDebugToolDropdownOpen(target.dataset.debugToolOptionFor, false);
    return;
  }
  if (target.dataset.usagePanel) return showUsagePanel(target.dataset.usagePanel);
  if (target.dataset.developmentPanel) return showDevelopmentPanel(target.dataset.developmentPanel);
  if (target.dataset.debugPanel) return showDebugPanel(target.dataset.debugPanel);
  if (target.dataset.run === "usage-list") return run("usage-list");
  if (target.dataset.action) return handleAction(target.dataset.action);
  if (target.dataset.ros) return run("ros-list", { kind: target.dataset.ros });
});

document.addEventListener("input", (event) => {
  if (event.target.closest?.("#development-skill-panel")) markDevelopmentDirty("skill");
  if (event.target.closest?.("#development-hardware-panel")) markDevelopmentDirty("hardware");
  if (event.target.id === "debug-tool-point-name") renderDebugPointOptions();
});
document.addEventListener("change", (event) => {
  if (event.target.closest?.("#development-skill-panel")) markDevelopmentDirty("skill");
  if (event.target.closest?.("#development-hardware-panel")) markDevelopmentDirty("hardware");
});

$("clear-output").addEventListener("click", () => writeOutput(""));
$("toggle-output-window").addEventListener("click", toggleOutputWindow);
$("clear-debug-visual").addEventListener("click", clearDebugVisualization);
$("toggle-debug-visual").addEventListener("click", toggleDebugVisualization);
$("debug-terminal").addEventListener("submit", (event) => {
  event.preventDefault();
  runDebugCommand();
});
$("upload-file").addEventListener("change", updateUploadClearButton);
$("clear-upload-file").addEventListener("click", clearUploadFileSelection);
$("dev-skill-needs-teaching").addEventListener("change", syncDevSkillTeachingState);
$("delete-object-confirm").addEventListener("click", confirmDeleteObject);
$("delete-object-cancel").addEventListener("click", () => setDeleteObjectModalVisible(false));
$("delete-object-modal").addEventListener("click", (event) => {
  if (event.target.id === "delete-object-modal") setDeleteObjectModalVisible(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    setDeleteObjectModalVisible(false);
    setModeDropdownOpen(false);
    setRobotSystemModeDropdownOpen(false);
    setObjectQueryDropdownOpen(false);
    setDevSkillPresetDropdownOpen(false);
    setDevSkillExistingDropdownOpen(false);
    setDevSkillOwnerDropdownOpen(false);
    setDevSkillTemplateDropdownOpen(false);
    setDevHardwarePresetDropdownOpen(false);
    setDevHardwareTypeDropdownOpen(false);
    setDevHardwareIntegrationDropdownOpen(false);
    setDebugCheckDropdownOpen(false);
    setDebugRosItemDropdownOpen(false);
    ["agent", "perception", "http", "motion", "hardware"].forEach((kind) => setDebugInterfaceDropdownOpen(kind, false));
    closeDebugTfFrameDropdowns();
    setDebugPointDropdownOpen(false);
    setDebugStatusTargetDropdownOpen(false);
    setDebugLogLinesDropdownOpen(false);
    closeDebugToolDropdowns();
    closeOpenMultiSelects(document.body);
  }
});

syncDevSkillTeachingState();
loadDevelopmentDrafts();
renderDevelopmentDraftLists();
selectRobotSystemMode(value("robot-system-mode"), false);
selectDebugToolOption("debug-tool-jog-arm", value("debug-tool-jog-arm"));
selectObjectQueryMode(value("object-query-mode") || "single");
selectDevSkillCreateMode(value("dev-skill-create-mode") || "manual");
selectDevHardwareCreateMode(value("dev-hardware-create-mode") || "manual");
setDevelopmentSaveEnabled("skill", false);
setDevelopmentSaveEnabled("hardware", false);
loadHeaderRobotStatus();
loadOptionLists();
loadDevelopmentSkills();
showUsagePanel(storedChoice(STORAGE_KEYS.usagePanel, "run", VALID_USAGE_PANELS), false);
showDevelopmentPanel(storedChoice(STORAGE_KEYS.developmentPanel, "skill", VALID_DEVELOPMENT_PANELS), false);
showDebugPanel(storedChoice(STORAGE_KEYS.debugPanel, "diagnostic", VALID_DEBUG_PANELS), false);
selectDebugStatusTarget(value("debug-status-target"));
selectDebugLogLines(value("debug-log-lines") || "50");
selectDebugRosKind(value("debug-ros-kind"));
Object.keys(debugToolDropdownText).forEach((inputId) => selectDebugToolOption(inputId, value(inputId)));
renderDebugTfFrameOptions([]);
renderDebugPointOptions();
loadDebugHardwareTargets();
loadDebugPoints();
renderDebugHardwareActionOptions(value("debug-tool-hardware-target"), value("debug-tool-hardware-action"));
renderDebugIoMonitor(state.debugHardwareTargets.map((item) => ({
  id: item.id,
  label: item.label,
  channel: item.channel,
  state: "CONFIGURED",
})));
showMode(storedChoice(STORAGE_KEYS.activeMode, "usage", VALID_MODES), false);
