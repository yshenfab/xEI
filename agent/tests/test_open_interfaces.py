import unittest

from open.interfaces.executor_protocol import executor_health
from open.interfaces.types import (
    InterfaceValidationError,
    normalize_execution_result,
    normalize_motion_goal,
    normalize_pose,
    normalize_world_object,
)


class OpenInterfaceValidationTest(unittest.TestCase):
    def test_execution_result_requires_a_real_boolean(self):
        for value in ("false", 0, 1, None):
            with self.subTest(value=value), self.assertRaises(InterfaceValidationError):
                normalize_execution_result({"ok": value})

    def test_motion_goal_rejects_coerced_booleans_and_invalid_durations(self):
        with self.assertRaises(InterfaceValidationError):
            normalize_motion_goal({"action": "set_gripper", "gripper_open": "false"})
        for duration in (True, -1, 1.5, float("inf")):
            with self.subTest(duration=duration), self.assertRaises(
                InterfaceValidationError
            ):
                normalize_motion_goal({"action": "wait", "duration_ms": duration})

    def test_motion_goal_preserves_gripper_and_joint_targets(self):
        goal = normalize_motion_goal(
            {
                "action": "move_joints",
                "joint_positions": [0, 1, 2, 3, 4, 5, 6],
                "gripper_position": 0.031,
            }
        )

        self.assertEqual(goal["joint_positions"], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(goal["gripper_position"], 0.031)
        for invalid in ([0.0] * 6 + [float("nan")], [0.0] * 6 + [True]):
            with self.subTest(invalid=invalid), self.assertRaises(
                InterfaceValidationError
            ):
                normalize_motion_goal(
                    {"action": "move_joints", "joint_positions": invalid}
                )
        with self.assertRaises(InterfaceValidationError):
            normalize_motion_goal({"action": "wait", "unknown": 1})

    def test_pose_rejects_unknown_axes_and_non_finite_values(self):
        for pose in ({"yaaw": 0.0}, {"x": float("nan")}, {"x": True}):
            with self.subTest(pose=pose), self.assertRaises(InterfaceValidationError):
                normalize_pose(pose)

    def test_world_object_requires_valid_confidence_and_frame(self):
        with self.assertRaises(InterfaceValidationError):
            normalize_world_object(
                {"name": "part", "pose": {"x": 0.0}, "confidence": 1.1}
            )
        with self.assertRaises(InterfaceValidationError):
            normalize_world_object(
                {"name": "part", "pose": {"x": 0.0}, "frame_id": ""}
            )

    def test_invalid_health_hook_is_not_reported_ready(self):
        class Executor:
            @staticmethod
            def health():
                return {"ok": "false"}

        result = executor_health(Executor())

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "error")


if __name__ == "__main__":
    unittest.main()
