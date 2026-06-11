from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin
from time import sleep
from typing import Any, Protocol

from robot_agent.execution.execution_feedback import failed, succeeded
from robot_agent.execution.io_adapter import DigitalIOAdapter
from robot_agent.runtime.skills import MotionGoal
from robot_agent.types import Pose


class OpenArmDriver(Protocol):
    def go_to(self, x: float, y: float, z: float, qx: float = 0.0, qy: float = 0.0, qz: float = 0.0, qw: float = 1.0, side: int = 0) -> bool:
        ...

    def open_gripper(self, side: int = 0) -> bool:
        ...

    def close_gripper(self, force: float = 20.0, side: int = 0) -> bool:
        ...


@dataclass(frozen=True)
class OpenArmExecutorConfig:
    side: int = 0
    gripper_force: float = 20.0
    backend_name: str = "openarm"
    relative_motion_requires_state: bool = True


class OpenArmMotionExecutor:
    """Execute runtime MotionGoal objects through an OpenArm motion client.

    The driver can be the real ``robot_assets.openarm.motion_client.EasyRobot``
    or a fake driver in tests/simulation. Relative motions are integrated from
    the last absolute pose seen by this executor.
    """

    def __init__(
        self,
        driver: OpenArmDriver,
        *,
        io_adapter: DigitalIOAdapter | None = None,
        config: OpenArmExecutorConfig | None = None,
    ):
        self.driver = driver
        self.io_adapter = io_adapter or DigitalIOAdapter(dry_run=True)
        self.config = config or OpenArmExecutorConfig()
        self.current_pose: Pose | None = None

    @classmethod
    def from_easy_robot(cls, *, base_frame: str = "world", **kwargs: Any) -> "OpenArmMotionExecutor":
        from robot_assets.openarm.motion_client.moveit_client import EasyRobot

        return cls(EasyRobot(base_frame=base_frame), **kwargs)

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        action = goal.action
        if action == "move_to":
            return self._move_to(goal)
        if action == "move_relative":
            return self._move_relative(goal)
        if action == "open_gripper":
            return self._open_gripper(goal)
        if action == "close_gripper":
            return self._close_gripper(goal)
        if action == "set_do":
            return self._set_do(goal)
        if action == "wait":
            sleep((goal.duration_ms or 0) / 1000.0)
            return succeeded("wait complete", action=action, backend=self.config.backend_name, duration_ms=goal.duration_ms)
        if action == "move_home":
            return failed("move_home requires a configured home joint target", action=action, backend=self.config.backend_name, status="unsupported")
        if action == "capture_image":
            return failed("capture_image requires a vision backend, not the OpenArm motion executor", action=action, backend=self.config.backend_name, status="unsupported")
        return failed(f"Unsupported MotionGoal action: {action}", action=action, backend=self.config.backend_name, status="unsupported")

    def _move_to(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.pose is None:
            return failed("move_to requires pose", action=goal.action, backend=self.config.backend_name)
        qx, qy, qz, qw = _euler_to_quaternion(goal.pose)
        ok = self.driver.go_to(
            goal.pose["x"],
            goal.pose["y"],
            goal.pose["z"],
            qx,
            qy,
            qz,
            qw,
            side=self._side_for_goal(goal),
        )
        if ok:
            self.current_pose = dict(goal.pose)
            return succeeded("OpenArm move_to complete", action=goal.action, backend=self.config.backend_name, pose=goal.pose)
        return failed("OpenArm move_to failed", action=goal.action, backend=self.config.backend_name, pose=goal.pose)

    def _move_relative(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.relative is None:
            return failed("move_relative requires relative pose", action=goal.action, backend=self.config.backend_name)
        if self.current_pose is None:
            if self.config.relative_motion_requires_state:
                return failed("move_relative requires current_pose from state monitor or a prior move_to", action=goal.action, backend=self.config.backend_name)
            self.current_pose = {axis: 0.0 for axis in ["x", "y", "z", "roll", "pitch", "yaw"]}
        target = dict(self.current_pose)
        for axis in ["x", "y", "z", "roll", "pitch", "yaw"]:
            target[axis] = float(target.get(axis, 0.0)) + float(goal.relative.get(axis, 0.0))
        return self._move_to(MotionGoal("move_to", pose=target, metadata=goal.metadata))

    def _open_gripper(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.io:
            io_result = self._set_do(goal)
            if not io_result.get("ok", False):
                return io_result
        ok = self.driver.open_gripper(side=self._side_for_goal(goal))
        if ok:
            return succeeded("OpenArm gripper opened", action=goal.action, backend=self.config.backend_name)
        return failed("OpenArm gripper open failed", action=goal.action, backend=self.config.backend_name)

    def _close_gripper(self, goal: MotionGoal) -> dict[str, Any]:
        if goal.io:
            io_result = self._set_do(goal)
            if not io_result.get("ok", False):
                return io_result
        ok = self.driver.close_gripper(force=self.config.gripper_force, side=self._side_for_goal(goal))
        if ok:
            return succeeded("OpenArm gripper closed", action=goal.action, backend=self.config.backend_name)
        return failed("OpenArm gripper close failed", action=goal.action, backend=self.config.backend_name)

    def _set_do(self, goal: MotionGoal) -> dict[str, Any]:
        if not goal.io:
            return failed("set_do requires io payload", action=goal.action, backend=self.config.backend_name)
        return self.io_adapter.set_do(int(goal.io["channel"]), goal.io["value"])

    def _side_for_goal(self, goal: MotionGoal) -> int:
        arm_side = (goal.metadata or {}).get("arm_side")
        if arm_side == "left":
            return 0
        if arm_side == "right":
            return 1
        return self.config.side


def _euler_to_quaternion(pose: Pose) -> tuple[float, float, float, float]:
    roll = float(pose.get("roll", 0.0))
    pitch = float(pose.get("pitch", 0.0))
    yaw = float(pose.get("yaw", 0.0))
    if abs(roll) > 6.283 or abs(pitch) > 6.283 or abs(yaw) > 6.283:
        roll, pitch, yaw = radians(roll), radians(pitch), radians(yaw)
    cy = cos(yaw * 0.5)
    sy = sin(yaw * 0.5)
    cp = cos(pitch * 0.5)
    sp = sin(pitch * 0.5)
    cr = cos(roll * 0.5)
    sr = sin(roll * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )
