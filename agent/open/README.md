# Robot Agent Open Layer

`agent/open/` 按 Apache-2.0 开放，供用户配置物体和 Skill、完成标定与示教、接入新硬件。它不包含 Agent 内部策略或电机实时控制算法。

## 目录

```text
open/
├── profiles/      物体、Skill、ROS、标定与安全配置
├── schemas/       Profile、WorldObject、MotionGoal 数据格式
├── interfaces/    Executor、设备和感知扩展协议
├── teaching/      示教位姿、CSV 导入和 recorder ROS 包
├── tools/         检查、示教和通用标定命令
├── examples/      新 Skill、执行器和 Provider 示例
├── cli.py         开放配置命令
├── config.py      Profile 加载与合并
├── types.py       开放数据类型
├── LICENSE
└── NOTICE
```

## 快速开始

从仓库根目录运行：

```bash
PYTHONPATH=agent python3 -m open.tools.run_checks
PYTHONPATH=agent python3 -m open.cli --usage-summary --json
robot-agent "把试管放到试管架里" --json
```

默认是 `dry-run`。Planner 需要通过环境变量提供 LLM API 配置；密钥不得写入 profile 或提交仓库。

## Profiles

| 文件 | 内容 |
| --- | --- |
| `usage_profile.yaml` | 日常物体、角色、模型路径、允许的 Skill 和示教数据。 |
| `development_profile.yaml` | Skill/Recipe、参数、示教 phase 和外部能力。 |
| `calibration_profile.yaml` | 相机、工作台、工具、滑轨和工作空间实测值。 |
| `ros2_config.yaml` | Topic、Frame、MoveIt、Nav2、滑轨、设备接口和机械臂控制频率。 |
| `runtime_live_profile.yaml` | 真机运行覆盖项。 |
| `safety_limits.yaml` | 工作空间与动作参数边界。 |
| `hardware_io.yaml` | 泵、阀等外部 IO；电机夹爪属于机械臂控制集合。 |
| `foundationpose.yaml`、`nav2_params.yaml` | 感知与导航配置。 |

常用检查：

```bash
PYTHONPATH=agent python3 -m open.tools.validate_profiles
robot-agent --profile-check all --json
robot-agent --calibration-check --json
robot-agent --startup-check --json
robot-agent --preflight --json
```

`usage` 只存场景物体；`calibration` 只存装配实测值；`development` 只存能力定义。运行时物体位姿由感知提供，不固定写入 usage。

## 新增物体

物体至少需要稳定的 `name` 和一个 `role`；严格感知还需要 mesh/点云。

```bash
# 预览，不写文件
PYTHONPATH=agent python3 -m open.cli usage-edit upsert demo_tube \
  --role movable --role sample_container \
  --skill pick_up_object --dry-run --json

# 确认后去掉 --dry-run；查看或删除
PYTHONPATH=agent python3 -m open.cli usage-edit show demo_tube --json
PYTHONPATH=agent python3 -m open.cli usage-edit delete demo_tube --yes --json
```

`roles` 决定物体能否作为 movable、place target、liquid container 等任务对象；`skills` 必须来自 development profile。动作模板、底层代码和实时 pose 不放进 usage。

## 新增 Skill

在 `development_profile.yaml` 的 `skills` 下声明：

```yaml
open_screw_cap:
  description: Open a screw cap.
  owner: arm
  target:
    roles_any: [closure, liquid_container]
  execution:
    action_template: twist_control
  teaching:
    required: true
    phases: [approach, twist, retract]
  args:
    angle_deg: {type: number, required: false}
```

一个 Skill 应描述单一能力；高频多步流程放进 `recipe_bank`。能复用现有 action template 时只改 open；需要新 MotionGoal、执行器分支、传感器闭环或力控时必须由 core 承接。

## 拖拽示教

正式示教、录点、负载辨识和控制器切换全部由 Creo Robot Service 统一生命周期处理。`open/teaching/recorder` 仅保留为历史算法与离线标定对照，不进入 Agent wheel、ROS overlay 或 systemd 启动链。禁止用 `robotctl switch --mode teach`、`robot-teach` 或 `ros2 launch openarm_drag_teach ...` 作为真机控制入口。

## Web Console 与远程操作

```bash
cd /home/openarm/eureka
source agent/deploy/ros_environment.sh
robot-console --host 0.0.0.0 --port 8765
```

浏览器打开 `http://<工控机IP>:8765`。可使用局域网或 Tailscale；具体地址、账号和凭据只保存在现场部署记录中，不写入公开文档。

GUI 提供使用、开发和调试三类入口：运行任务/管理物体/示教，编辑 Skill 和硬件配置，以及查询 ROS、点动、点位与 IO。默认禁止网页真机执行；确需开放时使用 `--allow-real`，页面仍要求现场安全确认。本地界面开发可运行 `robot-console --mock`，不会调用真机。

远程节点放在工控机服务或 `tmux` 中；一次性动作使用 CLI 或 ROS Action/Service，不依赖某个终端的按键。常用诊断：

```bash
robotctl status
ros2 topic list
ros2 service list
ros2 action list
ros2 topic echo /joint_states --once
```

## 适配新机器人

1. 修改 `ros2_config.yaml`、`hardware_io.yaml` 和 `safety_limits.yaml`。
2. 完成 `calibration_profile.yaml` 的真实标定。
3. 复用 `interfaces/` 实现 Executor、外部设备 Provider 或感知 Provider。
4. 运行 examples、profile check、startup 和 preflight。
5. 只有全部通过并完成现场安全确认后才允许 `--real`。

```bash
PYTHONPATH=agent python3 agent/open/examples/custom_arm_executor/custom_arm_executor.py
PYTHONPATH=agent python3 agent/open/examples/external_scale_provider/external_scale_provider.py
PYTHONPATH=agent python3 agent/open/examples/static_perception_provider/static_perception_provider.py
```

通用 TCP 枢轴标定算法位于 `tools/pivot_tcp_calibration.py` 并开放；产品内部标定流程、质量判定和自动决策留在 core。

## 开闭源边界

适合放进 open：通用标定算法、配置格式、接口协议、示教数据格式和二次开发示例。

不放进 open：LLM Prompt、Planner、Skill Runtime、实时力矩控制器、闭源设备节点和内部故障决策；密钥、现场地址、客户数据和真实标定值也不得提交。

许可证见 [LICENSE](LICENSE)，第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
