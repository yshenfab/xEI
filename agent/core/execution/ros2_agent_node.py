from __future__ import annotations

import json
import threading
from typing import Any

from core.agent import RobotAgent
from open.config import AgentConfig
from core.execution.executor_factory import build_motion_executor_router
from core.execution.camera_executor import CameraCaptureExecutor
from core.execution.config_values import config_bool
from core.execution.control_authority_executor import ControlAuthorityExecutor
from core.execution.ros_state_monitor import RosStateMonitor, RosStateMonitorConfig
from core.perception.world_grounding import RGBDSubscriber
from core.runtime.embodied_skill_runtime import EmbodiedSkillRuntime
from core.runtime.frames import FrameTransformer
from core.runtime.safety import RuntimeSafetyGate, RuntimeSafetyLimits
from core.runtime.skills import MotionGoal
from open.interfaces.types import normalize_motion_goal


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
        self.debug_result_publisher = None
        self.instruction_subscription = None
        self.debug_command_subscription = None
        self._instruction_lock = threading.Lock()
        self._instruction_thread: threading.Thread | None = None
        self.rgbd_subscriber = RGBDSubscriber.from_config(
            node=node,
            data=self.config.ros2_config.get("camera", {}),
        )
        self.state_monitor: RosStateMonitor | None = None
        self.agent = self._build_agent()
        if node is not None:
            self._try_create_ros_interfaces()

    def process_instruction(
        self,
        instruction: str,
        *,
        request_id: str | None = None,
        feedback: str = "",
    ) -> dict[str, Any]:
        used_feedback = False

        def confirmation_callback(_prompt_text: str):
            nonlocal used_feedback
            if feedback and not used_feedback:
                used_feedback = True
                return feedback
            return True

        result = self.agent.run(
            instruction,
            confirmation_callback=confirmation_callback,
            max_user_feedback_replans=1,
        ).to_dict()
        if request_id:
            result["request_id"] = request_id
        self.last_result = result
        self._publish_result(result)
        return result

    def _build_agent(self) -> RobotAgent:
        if self.config.dry_run or self.node is None:
            return RobotAgent(self.config, rgbd_frame_provider=self.rgbd_subscriber.latest_frame)

        state_monitor = self._build_state_monitor()
        self.state_monitor = state_monitor
        moveit_config = self.config.ros2_config.get("moveit", {})
        arm_control = self.config.ros2_config.get("arm_control", {})
        gripper_range = (
            min(
                float(moveit_config.get("gripper_open_position", 0.044)),
                float(moveit_config.get("gripper_closed_position", 0.0)),
            ),
            max(
                float(moveit_config.get("gripper_open_position", 0.044)),
                float(moveit_config.get("gripper_closed_position", 0.0)),
            ),
        )
        authority_executor = ControlAuthorityExecutor(
            base_url=arm_control.get(
                "authority_api_base", "http://127.0.0.1:8766/api/v1"
            ),
            token_file=arm_control.get(
                "authority_token_file",
                "/home/openarm/.config/creo-studio/robot-api.token",
            ),
            workspace_limits=_workspace_limits(self.config),
            gripper_position_range=gripper_range,
        )
        executor = build_motion_executor_router(
            self.config,
            arm_executor=authority_executor,
            camera_executor=CameraCaptureExecutor(
                self.rgbd_subscriber.latest_frame,
                dry_run=False,
            ),
            dry_run=False,
        )
        moveit_base_frame = self.config.ros2_config.get("frames", {}).get(
            "moveit_base_frame", "openarm_body_link0"
        )
        frame_transformer = FrameTransformer(target_frame=moveit_base_frame)
        if moveit_base_frame != "robot_base":
            frame_transformer.add_static_transform(
                "robot_base",
                moveit_base_frame,
                {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            )
        runtime = EmbodiedSkillRuntime(
            executor,
            frame_transformer=frame_transformer,
            output_frame=moveit_base_frame,
            safety_gate=RuntimeSafetyGate(RuntimeSafetyLimits.from_config(self.config.safety_limits)),
            skill_action_bindings=self.config.skill_action_bindings,
        )
        return RobotAgent(
            self.config,
            state_monitor=state_monitor,
            runtime=runtime,
            rgbd_frame_provider=self.rgbd_subscriber.latest_frame,
        )

    def _build_state_monitor(self) -> RosStateMonitor:
        state_config = self.config.ros2_config.get("state", {})
        frames = self.config.ros2_config.get("frames", {})
        return RosStateMonitor(
            node=self.node,
            config=RosStateMonitorConfig(
                base_frame=frames.get("moveit_base_frame", "openarm_body_link0"),
                tool_frame=frames.get(
                    "tool_frame", frames.get("right_ee_link", "openarm_right_hand_tcp")
                ),
                joint_states_topic=state_config.get(
                    "joint_states_topic", "/joint_states"
                ),
                gripper_state_topic=state_config.get("gripper_state_topic"),
                freshness_timeout_s=state_config.get(
                    "freshness_timeout_s", 2.0
                ),
                require_joint_state=config_bool(
                    state_config.get("require_joint_state", True),
                    "state.require_joint_state",
                ),
                require_tool_tf=config_bool(
                    state_config.get("require_tool_tf", True),
                    "state.require_tool_tf",
                ),
            ),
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
        debug_command_topic = node_cfg.get(
            "debug_command_topic", "/robot_agent/debug_command"
        )
        debug_result_topic = node_cfg.get(
            "debug_result_topic", "/robot_agent/debug_result"
        )
        self.result_publisher = self.node.create_publisher(String, result_topic, 10)
        self.instruction_subscription = self.node.create_subscription(String, instruction_topic, self._on_instruction_msg, 10)
        self.debug_result_publisher = self.node.create_publisher(
            String, debug_result_topic, 10
        )
        self.debug_command_subscription = self.node.create_subscription(
            String, debug_command_topic, self._on_debug_command_msg, 10
        )
        self._log_info(
            "robot_agent topics ready: "
            f"instruction={instruction_topic}, result={result_topic}, "
            f"debug_command={debug_command_topic}, debug_result={debug_result_topic}"
        )

    def _on_instruction_msg(self, msg: Any) -> None:
        raw = str(msg.data)
        request_id = None
        feedback = ""
        instruction = raw
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and payload.get("instruction"):
            instruction = str(payload["instruction"])
            request_id = str(payload.get("request_id") or "") or None
            feedback = str(payload.get("feedback") or "")
        self._log_info(f"received instruction: {instruction}")
        if not self._instruction_lock.acquire(blocking=False):
            result = {
                "ok": False,
                "message": "RobotAgent is already executing another task.",
                "executed": [],
                "status": "busy",
            }
            if request_id:
                result["request_id"] = request_id
            self._publish_result(result)
            self._log_warn(str(result["message"]))
            return

        self._instruction_thread = threading.Thread(
            target=self._run_instruction_worker,
            kwargs={
                "instruction": instruction,
                "request_id": request_id,
                "feedback": feedback,
            },
            name="robot-agent-task",
            daemon=True,
        )
        self._instruction_thread.start()

    def _on_debug_command_msg(self, msg: Any) -> None:
        request_id: str | None = None
        try:
            payload = json.loads(str(msg.data))
            if not isinstance(payload, dict):
                raise ValueError("debug command must be a JSON object")
            request_id = str(payload.get("request_id") or "") or None
        except (json.JSONDecodeError, ValueError) as exc:
            self._publish_debug_result(
                {
                    "ok": False,
                    "status": "rejected",
                    "message": str(exc),
                    **({"request_id": request_id} if request_id else {}),
                }
            )
            return
        if not self._instruction_lock.acquire(blocking=False):
            self._publish_debug_result(
                {
                    "ok": False,
                    "status": "busy",
                    "message": "RobotAgent is already executing another command.",
                    **({"request_id": request_id} if request_id else {}),
                }
            )
            return
        self._instruction_thread = threading.Thread(
            target=self._run_debug_worker,
            kwargs={"payload": payload, "request_id": request_id},
            name="robot-agent-debug-command",
            daemon=True,
        )
        self._instruction_thread.start()

    def _run_debug_worker(
        self, *, payload: dict[str, Any], request_id: str | None
    ) -> None:
        try:
            try:
                result = self.process_debug_command(payload)
            except Exception as exc:
                result = {
                    "ok": False,
                    "status": "failed",
                    "message": f"debug command failed: {exc}",
                }
            if request_id:
                result["request_id"] = request_id
            self._publish_debug_result(result)
        finally:
            self._instruction_lock.release()

    def process_debug_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        operation = str(payload.get("operation") or "").strip()
        if operation == "state":
            arm = _arm_side(payload.get("arm"))
            if self.state_monitor is None:
                raise RuntimeError("live ROS state monitor is unavailable")
            snapshot = self.state_monitor.arm_snapshot(
                arm, _tool_frame_for_side(self.config, _side_to_int(arm))
            )
            return {
                "ok": True,
                "status": "succeeded",
                "message": "live arm state captured",
                "state": snapshot,
            }
        if operation != "motion":
            raise ValueError("operation must be state or motion")
        raw_goal = payload.get("goal")
        normalized = normalize_motion_goal(raw_goal)
        goal = MotionGoal(**normalized)
        _arm_side((goal.metadata or {}).get("arm_side"))
        self.agent.runtime.safety_gate.validate_goal(goal)
        validator = getattr(self.agent.runtime.executor, "validate_goal", None)
        if callable(validator):
            validator(goal)
        result = self.agent.runtime.executor.execute(goal)
        if not isinstance(result, dict):
            raise RuntimeError("motion executor returned an invalid result")
        return result

    def _run_instruction_worker(
        self,
        *,
        instruction: str,
        request_id: str | None,
        feedback: str,
    ) -> None:
        try:
            self.process_instruction(instruction, request_id=request_id, feedback=feedback)
        except Exception as exc:
            result = {
                "ok": False,
                "message": f"RobotAgentRosNode callback failed: {exc}",
                "executed": [],
            }
            if request_id:
                result["request_id"] = request_id
            self.last_result = result
            self._publish_result(result)
            self._log_warn(str(result["message"]))
        finally:
            self._instruction_lock.release()

    def close(self, *, timeout_s: float = 5.0) -> None:
        worker = self._instruction_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=max(0.0, float(timeout_s)))
        if worker is not None and worker.is_alive():
            self._log_warn("RobotAgent task is still running during ROS node shutdown.")

    def _publish_result(self, result: dict[str, Any]) -> None:
        if self.result_publisher is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(result, ensure_ascii=False)
        self.result_publisher.publish(msg)
        self._log_info("published instruction result")

    def _publish_debug_result(self, result: dict[str, Any]) -> None:
        if self.debug_result_publisher is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(result, ensure_ascii=False)
        self.debug_result_publisher.publish(msg)
        self._log_info("published debug command result")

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
    except KeyboardInterrupt:
        pass
    finally:
        agent_node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _side_to_int(side: str) -> int:
    if not isinstance(side, str):
        raise ValueError("moveit.default_side must be left or right")
    normalized = side.strip().lower()
    if normalized not in {"left", "right"}:
        raise ValueError("moveit.default_side must be left or right")
    return 1 if normalized == "right" else 0


def _arm_side(side: Any) -> str:
    if not isinstance(side, str) or side.strip().lower() not in {"left", "right"}:
        raise ValueError("arm must be left or right")
    return side.strip().lower()


def _tool_frame_for_side(config: AgentConfig, side: int) -> str:
    frames = config.ros2_config.get("frames", {})
    key = "right_ee_link" if side == 1 else "left_ee_link"
    default = "openarm_right_hand_tcp" if side == 1 else "openarm_left_hand_tcp"
    value = frames.get(key) or config.ros2_config.get("moveit", {}).get(key) or default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"frames.{key} must not be empty")
    return value.strip()


def _workspace_limits(config: AgentConfig) -> dict[str, tuple[float, float]]:
    workspace = config.safety_limits.get("workspace", {})
    return {
        axis: (float(values[0]), float(values[1]))
        for axis, values in workspace.items()
        if isinstance(values, list) and len(values) == 2
    }


if __name__ == "__main__":
    main()
