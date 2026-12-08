from __future__ import annotations

from open.interfaces.executor_protocol import BaseExecutor, execute_goal
from open.interfaces.types import ExecutionResultDict, MotionGoalDict, motion_goal, success_result


class CustomArmExecutor(BaseExecutor):
    """Example executor for a non-OpenArm robot controller.

    Replace the print/return statements with calls into your robot SDK.
    """

    name = "custom_arm_executor"
    supported_actions = {"move_to", "move_relative", "open_gripper", "close_gripper", "wait"}

    def handle_goal(self, goal: MotionGoalDict) -> ExecutionResultDict:
        action = goal["action"]
        if action == "move_to":
            return success_result("custom arm move accepted", action=action, pose=goal.get("pose"))
        if action == "move_relative":
            return success_result("custom arm relative move accepted", action=action, relative=goal.get("relative"))
        if action in {"open_gripper", "close_gripper"}:
            return success_result("custom gripper command accepted", action=action)
        return success_result("custom wait accepted", action=action, duration_ms=goal.get("duration_ms"))


if __name__ == "__main__":
    executor = CustomArmExecutor()
    result = execute_goal(
        executor,
        motion_goal("move_to", pose={"x": 0.3, "y": 0.0, "z": 0.4, "roll": 0, "pitch": 1.57, "yaw": 0}),
    )
    print(result)
