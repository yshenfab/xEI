# Robot Agent

`agent/` 包含整机任务编排、开放配置、实时控制、部署资产和验证代码。主原则是：通用接口和标定工具开放，Agent 智能与实时控制算法闭源，第三方代码保持原许可证。

## 运行链路

```text
GUI / CLI
  → RobotSystemManager：Agent 进程与辅助设备状态
  → RobotAgent：场景理解、Skill 选择、任务编排
  → Skill Runtime：生成并校验 MotionGoal
  → 本机受控意图 API：租约、命令日志、唯一控制生命周期
  → OpenArm 机器级控制权威：ros2_control / CAN
```

LLM 只选择已登记的 Skill/Recipe，不直接发送力矩、关节、速度或 CAN 命令。

## 目录

```text
agent/
├── core/       专有核心：Agent、Runtime、执行器、GUI、实时控制
├── open/       Apache-2.0 开放层：配置、接口、标定、示教和示例
├── assets/     模型、URDF、第三方 ROS 包和设备部署资产
├── deploy/     工控机构建、服务和环境验证
├── tests/      Python、配置、ROS 结构与假硬件测试
├── pyproject.toml
└── README.md
```

缓存目录 `.pytest_cache/`、`.ruff_cache/`、`__pycache__/` 和 `.DS_Store` 不是源码。

## core：专有核心

| 路径 | 职责 |
| --- | --- |
| `agent.py` | RobotAgent 主流程：状态、感知、规划、Runtime、执行和结果记录。 |
| `llm.py` | LLM 客户端；只供 Planner 使用。 |
| `system_manager.py` | Agent 自主进程与辅助设备生命周期；不启停机械臂控制器。 |
| `system_components.py` | ROS 组件、CAN 口和启动命令声明。 |
| `process_supervisor.py` | 独立进程启停与状态。 |
| `preflight.py`、`startup_check.py` | 配置、ROS 接口、标定和真机就绪检查。 |
| `memory.py`、`data_recorder.py` | 任务上下文和 episode 数据。 |

子模块：

| 目录 | 职责 |
| --- | --- |
| `planning/` | Prompt、Skill/Recipe 规划、结构校验和计划预览。 |
| `perception/` | RGB-D、FoundationPose 结果接入、世界对象和操作参数。 |
| `runtime/` | Skill 展开、坐标处理、MotionGoal、安全检查和执行状态。 |
| `execution/` | OpenArm 受控意图、Nav2、滑轨、相机、IO 执行器及统一 Router。 |
| `calibration/` | 产品级标定检查、ROS 探测和流程编排；通用数学算法放在 `open/`。 |
| `gui/` | Web Console、示教会话和调试协议。 |
| `ros2/openarm_controllers/` | 历史源码对照，不进入 Agent 正式构建或部署。 |

机械臂和夹爪是一个业务控制对象：示教时由 `GravityDragController` 一起手推，自主时由双臂轨迹控制器和双夹爪控制器一起启用。

## open：开放层

`open/` 包含用户和集成商可修改的 profile、Schema、接口、示教、通用标定和示例，统一按 Apache-2.0 开放。完整目录和用法见 [open/README.md](open/README.md)。

## assets：部署资产

| 路径 | 内容 |
| --- | --- |
| `object_models/` | 已登记物体的 mesh、碰撞模型和参考坐标。 |
| `openarm/ros2_ws/src/openarm_can/` | Enactic OpenArm CAN 库，Apache-2.0。 |
| `openarm/ros2_ws/src/openarm_description/` | OpenArm URDF、mesh 和 ros2_control 描述，Apache-2.0。 |
| `openarm/ros2_ws/src/openarm_ros2/` | OpenArm hardware、bringup 和 MoveIt 配置，Apache-2.0。 |
| `openarm/ros2_ws/src/openei_slide_driver/` | 滑轨 Action/Service、launch 和闭源节点入口 shim。 |
| `teaching/` | 示教板、annotation 模板和示教数据工作目录。 |

机械臂动作不再提供 ROS/MoveIt 兼容直连入口。Robot Agent 只能通过本机 Creo Robot Service 的受控意图接口申请专用租约并提交动作。后台会同时校验`intentExecution`、`supportedActions`和`defaultAgentProfileReady`；当前关节/夹爪/等待子集已实现但默认关闭，缺少动态环境碰撞场景的完整Agent profile仍失效关闭。

OpenEI 自有 assets 适用 [assets/LICENSE.md](assets/LICENSE.md)：源码可见但不是开源；第三方子目录继续适用各自许可证。

滑轨公开 ROS 接口为 `/linear_slide/move` Action、`stop/status/enable/disable/reset_fault` Service 和 `/linear_slide/state` Topic；实际节点逻辑位于 `core/execution/sv630n_slide_node.py`。

## deploy 与 tests

| 路径 | 用途 |
| --- | --- |
| `deploy/build_robot_ros_overlay.sh` | 仅构建 Agent 拥有的滑轨辅助包。 |
| `deploy/verify_robot_ros_environment.sh` | 校验 Agent overlay 不包含机械臂控制器或 ros2_control 启动路径。 |
| `deploy/verify_local_software.sh` | 本机 Python、Ruff、XML、shell 和差异检查。 |
| `deploy/robot-*.service` | 工控机 SystemManager 和 Web Console 服务。 |
| `deploy/robotctl` | 整机模式与状态命令。 |
| `tests/` | 主链路、profile、示教、GUI、控制器结构和集成测试。 |

## 命令

```bash
robot-agent "把物体放到目标位置" --json
robot-agent --startup-check --json
robot-agent --preflight --json
robot-console
robot-system
```

本机验证：

```bash
agent/deploy/verify_local_software.sh
```

工控机统一构建与验证：

```bash
agent/deploy/verify_robot_ros_environment.sh /home/openarm/eureka
source agent/deploy/ros_environment.sh
```

真机仍必须验证 ROS 2 Humble/KDL 编译、controller 资源切换、CAN、TF、相机、雷达、滑轨、IO、标定值和急停。

## 开闭源边界

- `core/`：OpenEI 专有代码，不按源码形式对外开放。
- `open/`：Apache-2.0，可修改、集成和再发布。
- `assets/`：混合目录；OpenEI 自有部分源码可见但限制再发布，第三方部分保持原许可证。
- 密钥、现场地址、示教原始数据和客户标定值不得提交。

第三方与发布要求见 [open/THIRD_PARTY_NOTICES.md](open/THIRD_PARTY_NOTICES.md)。
