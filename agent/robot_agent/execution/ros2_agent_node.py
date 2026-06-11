from __future__ import annotations

import json
from typing import Any

from robot_agent.agent import RobotAgent
from robot_agent.config import AgentConfig
from robot_agent.execution.executor_factory import build_motion_executor_router
from robot_agent.execution.io_adapter import DigitalIOAdapter
from robot_agent.execution.moveit_executor import MoveItExecutor
from robot_agent.execution.openarm_executor import OpenArmExecutorConfig, OpenArmMotionExecutor
from robot_agent.execution.ros_io_adapter import RosDigitalIOBackend
from robot_agent.execution.ros_state_monitor import RosStateMonitor, RosStateMonitorConfig
from robot_agent.perception.world_grounding import RGBDSubscriber
from robot_agent.runtime.embodied_skill_runtime import EmbodiedSkillRuntime
from robot_agent.runtime.safety import RuntimeSafetyGate, RuntimeSafetyLimits


class RobotAgentRosNode:
    """ROS2-facing node wrapper for RobotAgent.

    It can be instantiated inside a ROS2 process. Without ROS2, use
    ``process_instruction`` directly for integration tests.
    """

    def __init__(self, *, node: Any | None = None, config: AgentConfig | None = None):
        self.config = config or AgentConfig.from_env(dry_run=True)
        self.node = node
        self.last_result: dict[str, Any] | None = None
        self.result_publisher = None
        self.instruction_subscription = None
        self.rgbd_subscriber = RGBDSubscriber.from_config(
            node=node,
            data=self.config.ros2_config.get("camera", {}),
        )
        self.agent = self._build_agent()
        if node is not None:
            self._try_create_ros_interfaces()

    def process_instruction(self, instruction: str) -> dict[str, Any]:
        result = self.agent.run(instruction).to_dict()
        self.last_result = result
        self._publish_result(result)
        return result

    def _build_agent(self) -> RobotAgent:
        if self.config.dry_run or self.node is None:
            return RobotAgent(self.config, rgbd_frame_provider=self.rgbd_subscriber.latest_frame)

        io_backend = RosDigitalIOBackend.from_config(node=self.node, data=self.config.hardware_io)
        io_adapter = DigitalIOAdapter(backend=io_backend, dry_run=False)
        openarm_executor = OpenArmMotionExecutor.from_easy_robot(
            base_frame=self.config.ros2_config.get("frames", {}).get("moveit_base_frame", "base_link"),
            io_adapter=io_adapter,
            config=OpenArmExecutorConfig(side=_side_to_int(self.config.ros2_config.get("moveit", {}).get("default_side", "left"))),
        )
        moveit_executor = MoveItExecutor(
            dry_run=False,
            real_executor=openarm_executor,
            workspace_limits=_workspace_limits(self.config),
        )
        executor = build_motion_executor_router(self.config, arm_executor=moveit_executor, dry_run=False)
        runtime = EmbodiedSkillRuntime(
            executor,
            safety_gate=RuntimeSafetyGate(RuntimeSafetyLimits.from_config(self.config.safety_limits)),
        )
        state_monitor = RosStateMonitor(
            node=self.node,
            config=RosStateMonitorConfig(
                base_frame=self.config.ros2_config.get("frames", {}).get("robot_base_frame", "robot_base"),
                tool_frame=self.config.ros2_config.get("frames", {}).get("tool_frame", "tool0"),
                joint_states_topic=self.config.ros2_config.get("state", {}).get("joint_states_topic", "/joint_states"),
                gripper_state_topic=self.config.ros2_config.get("state", {}).get("gripper_state_topic"),
            ),
        )
        return RobotAgent(
            self.config,
            state_monitor=state_monitor,
            runtime=runtime,
            rgbd_frame_provider=self.rgbd_subscriber.latest_frame,
        )

    def _try_create_ros_interfaces(self) -> None:
        try:
            from std_msgs.msg import String
        except ImportError:
            self._log_warn("std_msgs is unavailable; ROS2 instruction/result topics were not created.")
            return
        node_cfg = self.config.ros2_config.get("node", {})
        instruction_topic = node_cfg.get("instruction_topic", "/robot_agent/instruction")
        result_topic = node_cfg.get("result_topic", "/robot_agent/result")
        self.result_publisher = self.node.create_publisher(String, result_topic, 10)
        self.instruction_subscription = self.node.create_subscription(String, instruction_topic, self._on_instruction_msg, 10)
        self._log_info(f"robot_agent topics ready: instruction={instruction_topic}, result={result_topic}")

    def _on_instruction_msg(self, msg: Any) -> None:
        instruction = str(msg.data)
        self._log_info(f"received instruction: {instruction}")
        try:
            self.process_instruction(instruction)
        except Exception as exc:
            result = {
                "ok": False,
                "message": f"RobotAgentRosNode callback failed: {exc}",
                "executed": [],
            }
            self.last_result = result
            self._publish_result(result)
            self._log_warn(str(result["message"]))

    def _publish_result(self, result: dict[str, Any]) -> None:
        if self.result_publisher is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(result, ensure_ascii=False)
        self.result_publisher.publish(msg)
        self._log_info("published instruction result")

    def _log_info(self, message: str) -> None:
        if self.node is not None and hasattr(self.node, "get_logger"):
            self.node.get_logger().info(message)

    def _log_warn(self, message: str) -> None:
        if self.node is not None and hasattr(self.node, "get_logger"):
            self.node.get_logger().warn(message)


def main() -> None:
    import os

    os.environ.setdefault("FASTDDS_BUILTIN_TRANSPORTS", "UDPv4")

    import rclpy

    rclpy.init()
    config = AgentConfig.from_env(dry_run=False)
    node_name = config.ros2_config.get("node", {}).get("name", "robot_agent_node")
    node = rclpy.create_node(node_name)
    agent_node = RobotAgentRosNode(node=node, config=config)
    node._robot_agent_wrapper = agent_node
    node.get_logger().info("robot_agent_node entering spin")
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _side_to_int(side: str) -> int:
    return 1 if str(side).lower() == "right" else 0


def _workspace_limits(config: AgentConfig) -> dict[str, tuple[float, float]]:
    workspace = config.safety_limits.get("workspace", {})
    return {
        axis: (float(values[0]), float(values[1]))
        for axis, values in workspace.items()
        if isinstance(values, list) and len(values) == 2
    }


if __name__ == "__main__":
    main()
