from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.execution.moveit_executor import MoveItExecutor
from core.execution.ros_io_adapter import (
    RosDigitalIOBackend,
    RosDigitalIOConfig,
    _wait_for_future,
)
from core.execution.ros_state_monitor import RosStateMonitor, RosStateMonitorConfig
from core.execution.scene_origin import (
    SceneOriginConfig,
    SceneOriginPreparationError,
    SceneOriginPreparer,
)
from core.runtime.embodied_skill_runtime import EmbodiedSkillRuntime
from open.types import RobotState, SkillCall, SkillPlan, WorldObject


class _Clock:
    now = 0.0


class _TFBuffer:
    def __init__(self) -> None:
        self.fail = False

    def lookup_transform(self, _base, _tool, _time):
        if self.fail:
            raise RuntimeError("temporary TF miss")
        return SimpleNamespace(
            transform=SimpleNamespace(
                translation=SimpleNamespace(x=0.4, y=0.1, z=0.5),
                rotation=SimpleNamespace(
                    x=math.sqrt(0.5), y=0.0, z=0.0, w=math.sqrt(0.5)
                ),
            )
        )


class ExecutionStateAndIOTest(unittest.TestCase):
    def test_optional_live_state_sources_do_not_create_false_faults(self):
        monitor = RosStateMonitor(
            node=object(),
            config=RosStateMonitorConfig(
                require_joint_state=False,
                require_tool_tf=False,
            ),
        )

        self.assertEqual(monitor.current_state().mode, "idle")
        with self.assertRaisesRegex(ValueError, "numeric"):
            monitor.update_joint_state(["joint1"], [True])

    def test_live_state_monitor_uses_full_orientation_and_auto_recovers(self):
        clock = _Clock()
        tf_buffer = _TFBuffer()
        monitor = RosStateMonitor(
            tf_buffer=tf_buffer,
            config=RosStateMonitorConfig(freshness_timeout_s=2.0),
        )
        # A live monitor has a ROS node. Assigning it after construction keeps
        # this unit test independent from installed ROS message packages.
        monitor.node = object()

        with patch(
            "core.execution.ros_state_monitor.time.monotonic",
            side_effect=lambda: clock.now,
        ):
            monitor.update_joint_state(["joint1"], [0.2])
            state = monitor.current_state()
            self.assertEqual(state.mode, "idle")
            self.assertAlmostEqual(state.arm_pose["roll"], math.pi / 2.0)

            tf_buffer.fail = True
            clock.now = 1.0
            self.assertEqual(monitor.current_state().mode, "idle")

            clock.now = 3.0
            stale = monitor.current_state()
            self.assertEqual(stale.mode, "error")
            self.assertIn("temporary TF miss", stale.last_error or "")

            tf_buffer.fail = False
            monitor.update_joint_state(["joint1"], [0.3])
            recovered = monitor.current_state()
            self.assertEqual(recovered.mode, "idle")
            self.assertIsNone(recovered.last_error)

    def test_arm_snapshot_contains_tcp_arm_joints_and_gripper(self):
        clock = _Clock()
        monitor = RosStateMonitor(
            tf_buffer=_TFBuffer(),
            config=RosStateMonitorConfig(freshness_timeout_s=2.0),
        )
        names = [f"openarm_left_joint{index}" for index in range(1, 8)]
        names.append("openarm_left_finger_joint1")
        with patch(
            "core.execution.ros_state_monitor.time.monotonic",
            side_effect=lambda: clock.now,
        ):
            monitor.update_joint_state(names, [0.1] * 7 + [0.03])
            snapshot = monitor.arm_snapshot(
                "left", "openarm_left_hand_tcp"
            )

        self.assertEqual(snapshot["joint_names"], names[:7])
        self.assertEqual(snapshot["joint_positions"], [0.1] * 7)
        self.assertEqual(snapshot["gripper_position"], 0.03)
        self.assertAlmostEqual(snapshot["pose"]["roll"], math.pi / 2.0)

    def test_arm_snapshot_rejects_missing_gripper_state(self):
        monitor = RosStateMonitor(
            tf_buffer=_TFBuffer(),
            config=RosStateMonitorConfig(freshness_timeout_s=2.0),
        )
        names = [f"openarm_right_joint{index}" for index in range(1, 8)]
        monitor.update_joint_state(names, [0.0] * 7)

        with self.assertRaisesRegex(RuntimeError, "finger_joint1"):
            monitor.arm_snapshot("right", "openarm_right_hand_tcp")

    def test_runtime_rejects_error_state_before_compiling_motion(self):
        runtime = EmbodiedSkillRuntime(MoveItExecutor(dry_run=True))
        world = [
            WorldObject(
                name="source",
                pose={"x": 0.4, "y": 0.0, "z": 0.2},
                skills=["pick"],
                roles=["movable"],
            )
        ]
        plan = SkillPlan(
            [SkillCall(owner="arm", target="source", skill="pick")]
        )

        feedback = runtime.precheck(
            plan,
            world,
            robot_state=RobotState(mode="error", last_error="joint state is stale"),
        )

        self.assertIsNotNone(feedback)
        self.assertIn("joint state is stale", feedback.message)
        self.assertFalse(feedback.details["retryable"])

    def test_service_backend_does_not_silently_fall_back_to_topic(self):
        backend = RosDigitalIOBackend(
            node=object(),
            config=RosDigitalIOConfig(backend="ros_service"),
        )

        with self.assertRaisesRegex(RuntimeError, "no typed service client"):
            backend.set_do(2, 1)

    def test_digital_io_service_requires_explicit_success_field(self):
        future = SimpleNamespace(
            done=lambda: True,
            result=lambda: SimpleNamespace(message="ambiguous response"),
        )

        self.assertFalse(_wait_for_future(future, 0.01))

    def test_scene_origin_config_and_result_are_strict(self):
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            SceneOriginConfig.from_config({"enabled": "sometimes"})

        class TruthyFailureExecutor:
            def execute(self, _goal):
                return {"ok": 1, "message": "not an exact success"}

        preparer = SceneOriginPreparer(
            TruthyFailureExecutor(),
            config=SceneOriginConfig(enabled=True),
        )
        with self.assertRaises(SceneOriginPreparationError):
            preparer.prepare()


if __name__ == "__main__":
    unittest.main()
