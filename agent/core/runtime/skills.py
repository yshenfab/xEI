from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, radians
from typing import Any

from open.types import Pose, WorldObject
from core.runtime.frames import compose_pose


@dataclass(frozen=True)
class MotionGoal:
    action: str
    pose: Pose | None = None
    relative: Pose | None = None
    joint_positions: list[float] | None = None
    gripper_open: bool | None = None
    gripper_position: float | None = None
    io: dict[str, Any] | None = None
    duration_ms: int | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "pose": self.pose,
            "relative": self.relative,
            "joint_positions": self.joint_positions,
            "gripper_open": self.gripper_open,
            "gripper_position": self.gripper_position,
            "io": self.io,
            "duration_ms": self.duration_ms,
            "metadata": self.metadata or {},
        }


class ObjectSkillTemplate:
    template_name = "generic"

    def build(self, obj: WorldObject, skill: str, args: dict[str, Any]) -> list[MotionGoal]:
        if skill in {"pick_up_object", "pick"}:
            return self.pick(obj, args)
        if skill == "grasp_body":
            return self.grasp_body(obj, args)
        if skill in {"place_held_object", "place"}:
            return self.place(obj, args)
        if skill in {"move_object", "transfer"}:
            return self.transfer(obj, args)
        if skill in {"insert_object", "insert", "insert_electrode"}:
            return self.insert(obj, args)
        if skill == "press" or skill == "screen_tap":
            return self.screen_tap(obj, args)
        if skill in {"swipe", "screen_swipe"}:
            return self.screen_swipe(obj, args)
        if skill in {"twist_control", "twist"}:
            return self.twist(obj, args)
        if skill == "toggle_control":
            return self.toggle_control(obj, args)
        if skill == "slide_control":
            return self.slide_control(obj, args)
        if skill == "push_pull_control":
            return self.push_pull_control(obj, args)
        if skill in {"observe", "capture_image"}:
            return self.capture_image(obj, args)
        raise ValueError(f"Skill {skill!r} is not supported by template {self.template_name!r}")

    def pick(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        return _pick_sequence(obj.pose, obj.name, args)

    def grasp_body(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        approach_offset = _offset_arg(args, "approach_offset", {"x": -0.08, "y": 0.0, "z": 0.12, "roll": 0.0, "pitch": 1.57, "yaw": 0.0})
        approach_offset = _offset_arg(args, "body_approach_offset", approach_offset)
        grasp_offset = _offset_arg(args, "grasp_offset", {"x": -0.02, "y": 0.0, "z": 0.04, "roll": 0.0, "pitch": 1.57, "yaw": 0.0})
        grasp_offset = _offset_arg(args, "body_grasp_offset", grasp_offset)
        approach_offset["z"] = _float_arg(args, "approach_z", approach_offset["z"])
        grasp_offset["z"] = _float_arg(args, "grasp_z", grasp_offset["z"])
        pre = _pose_from_named_arg(args, "body_approach_pose") or _pose_from_named_arg(args, "approach_pose") or transform_object_offset(obj.pose, approach_offset)
        grasp = _pose_from_named_arg(args, "body_grasp_pose") or _pose_from_named_arg(args, "grasp_pose") or transform_object_offset(obj.pose, grasp_offset)
        return _grasp_at_pose(pre, grasp, obj.name, args)

    def place(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        target_pose = _pose_from_args(args) or obj.pose
        return _place_sequence(target_pose, args.get("held_object", "held object"), obj.name, args)

    def transfer(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        target_pose = _pose_from_args(args)
        if target_pose is None:
            raise ValueError("transfer requires args.target_pose or args.target_object resolved by runtime")
        target_name = str(args.get("target_object", "target"))
        return _pick_sequence(obj.pose, obj.name, args) + _place_sequence(target_pose, obj.name, target_name, args)

    def insert(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        target_pose = _pose_from_args(args)
        if target_pose is None:
            raise ValueError("insert requires args.target_pose or args.target_object resolved by runtime")
        target_name = str(args.get("target_object", "target"))
        insert_depth = _non_negative_arg(
            args,
            "insert_depth_m",
            _non_negative_arg(args, "insert_depth", 0.08),
        )
        settle_ms = _int_arg(args, "settle_ms", 300)
        leave = _bool_arg(args, "leave", True)
        goals = _pick_sequence(obj.pose, obj.name, args)
        approach_pose = _pose_from_named_arg(args, "insert_approach_pose") or _above(
            target_pose, _non_negative_arg(args, "dst_clearance", 0.12)
        )
        insert_pose = _pose_from_named_arg(args, "insert_pose")
        retract_pose = _pose_from_named_arg(args, "insert_retract_pose")
        goals.append(
            MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "insert_above", "object": obj.name, "target": target_name})
        )
        if insert_pose is None:
            goals.append(
                MotionGoal("move_to", pose=target_pose, metadata={"primitive": "Go", "phase": "insert_contact", "object": obj.name, "target": target_name, "atomic_action": "insert"})
            )
            goals.append(
                MotionGoal("move_relative", relative=_relative(z=-insert_depth), metadata={"primitive": "MoveR", "phase": "insert", "object": obj.name, "target": target_name, "atomic_action": "insert", "insert_depth": insert_depth})
            )
        else:
            goals.append(
                MotionGoal("move_to", pose=insert_pose, metadata={"primitive": "Go", "phase": "insert", "object": obj.name, "target": target_name, "atomic_action": "insert", "insert_depth": insert_depth})
            )
        if leave:
            goals.append(_set_gripper(True, obj.name, args, phase="leave_inserted"))
        goals.extend([
            _wait(settle_ms, phase="settle_after_insert", object_name=obj.name),
            MotionGoal(
                "move_to",
                pose=retract_pose or approach_pose,
                metadata={"primitive": "Go", "phase": "retract", "object": obj.name, "target": target_name, "atomic_action": "insert", "insert_depth": insert_depth},
            ),
        ])
        return goals

    def screen_tap(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        taught_target_pose = _pose_from_named_arg(args, "press_pose") or _pose_from_named_arg(args, "tap_pose")
        target_pose = taught_target_pose or _pose_from_args(args) or obj.pose
        depth = _non_negative_arg(args, "press_depth_m", _non_negative_arg(args, "press_depth", 0.015))
        dwell_ms = _int_arg(args, "dwell_ms", 200)
        approach_pose = (
            _pose_from_named_arg(args, "press_approach_pose")
            or _pose_from_named_arg(args, "tap_approach_pose")
            or _above(target_pose, _non_negative_arg(args, "clearance", 0.05))
        )
        contact_goal = MotionGoal(
            "move_to",
            pose=target_pose,
            metadata={
                "primitive": "Go",
                "phase": "press_contact" if taught_target_pose is None else "press_down",
                "target": obj.name,
                "atomic_action": "press",
                "press_depth": depth,
            },
        )
        retract_pose = _pose_from_named_arg(args, "press_retract_pose") or _pose_from_named_arg(args, "tap_retract_pose")
        release_goal = (
            MotionGoal("move_to", pose=retract_pose, metadata={"primitive": "Go", "phase": "press_release", "target": obj.name, "atomic_action": "press", "press_depth": depth})
            if retract_pose is not None
            else MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "press_release", "target": obj.name, "atomic_action": "press"})
        )
        goals = [
            MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "press_above", "target": obj.name}),
            contact_goal,
        ]
        if taught_target_pose is None and depth > 0.0:
            goals.append(
                MotionGoal(
                    "move_relative",
                    relative=_relative(z=-depth),
                    metadata={"primitive": "MoveR", "phase": "press_down", "target": obj.name, "atomic_action": "press"},
                )
            )
        goals.extend([
            _wait(dwell_ms, phase="press_dwell", object_name=obj.name),
            release_goal,
        ])
        return goals

    def screen_swipe(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        taught_start_pose = (
            _pose_from_named_arg(args, "swipe_start_pose")
            or _pose_from_named_arg(args, "start_pose")
        )
        start_pose = taught_start_pose or _pose_from_args(args) or obj.pose
        end_pose = _pose_from_named_arg(args, "swipe_end_pose") or _pose_from_named_arg(args, "end_pose")
        if end_pose is None:
            end_pose = dict(start_pose)
            end_pose["x"] = end_pose.get("x", 0.0) + _float_arg(args, "dx_m", _float_arg(args, "dx", 0.06))
            end_pose["y"] = end_pose.get("y", 0.0) + _float_arg(args, "dy_m", _float_arg(args, "dy", 0.0))
        depth = _non_negative_arg(args, "press_depth_m", _non_negative_arg(args, "press_depth", 0.015))
        dwell_ms = _int_arg(args, "dwell_ms", 200)
        clearance = _non_negative_arg(args, "clearance", 0.05)
        approach_pose = _pose_from_named_arg(args, "swipe_start_approach_pose") or _above(start_pose, clearance)
        release_pose = _pose_from_named_arg(args, "swipe_release_pose")
        release_goal = (
            MotionGoal("move_to", pose=release_pose, metadata={"primitive": "Go", "phase": "swipe_release", "target": obj.name, "atomic_action": "press", "press_depth": depth})
            if release_pose is not None
            else MotionGoal("move_to", pose=_above(end_pose, clearance), metadata={"primitive": "Go", "phase": "swipe_release", "target": obj.name, "atomic_action": "press"})
        )
        goals = [
            MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "swipe_start_above", "target": obj.name}),
            MotionGoal("move_to", pose=start_pose, metadata={"primitive": "Go", "phase": "swipe_contact", "target": obj.name, "atomic_action": "press"}),
        ]
        if taught_start_pose is None and depth > 0.0:
            goals.append(
                MotionGoal("move_relative", relative=_relative(z=-depth), metadata={"primitive": "MoveR", "phase": "swipe_press", "target": obj.name, "atomic_action": "press"})
            )
        goals.extend([
            MotionGoal("move_relative", relative=_relative(x=end_pose.get("x", 0.0) - start_pose.get("x", 0.0), y=end_pose.get("y", 0.0) - start_pose.get("y", 0.0), z=end_pose.get("z", 0.0) - start_pose.get("z", 0.0)), metadata={"primitive": "MoveR", "phase": "swipe_drag", "target": obj.name, "atomic_action": "press"}),
            _wait(dwell_ms, phase="swipe_dwell", object_name=obj.name),
            release_goal,
        ])
        return goals

    def toggle_control(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        target_pose = _pose_from_named_arg(args, "toggle_pose") or _pose_from_args(args) or obj.pose
        approach_pose = _pose_from_named_arg(args, "toggle_approach_pose") or _above(
            target_pose, _non_negative_arg(args, "clearance", 0.05)
        )
        retract_pose = _pose_from_named_arg(args, "toggle_retract_pose")
        depth = _non_negative_arg(args, "toggle_depth", _non_negative_arg(args, "press_depth_m", 0.012))
        dwell_ms = _int_arg(args, "dwell_ms", 150)
        release_goal = (
            MotionGoal("move_to", pose=retract_pose, metadata={"primitive": "Go", "phase": "toggle_release", "target": obj.name, "atomic_action": "toggle"})
            if retract_pose is not None
            else MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "toggle_release", "target": obj.name, "atomic_action": "toggle"})
        )
        return [
            MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "toggle_above", "target": obj.name}),
            MotionGoal("move_to", pose=target_pose, metadata={"primitive": "Go", "phase": "toggle_contact", "target": obj.name, "atomic_action": "toggle"}),
            MotionGoal("move_relative", relative=_relative(z=-depth), metadata={"primitive": "MoveR", "phase": "toggle_actuate", "target": obj.name, "atomic_action": "toggle"}),
            _wait(dwell_ms, phase="toggle_dwell", object_name=obj.name),
            release_goal,
        ]

    def slide_control(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        start_pose = _pose_from_named_arg(args, "slide_start_pose") or _pose_from_named_arg(args, "start_pose") or _pose_from_args(args) or obj.pose
        end_pose = _pose_from_named_arg(args, "slide_end_pose") or _pose_from_named_arg(args, "end_pose")
        if end_pose is None:
            end_pose = dict(start_pose)
            delta = _direction_relative(str(args.get("direction", "right")), _non_negative_arg(args, "displacement_m", 0.06))
            for axis in ["x", "y", "z"]:
                end_pose[axis] = float(end_pose.get(axis, 0.0)) + float(delta.get(axis, 0.0))
        depth = _non_negative_arg(args, "contact_depth", _non_negative_arg(args, "press_depth_m", 0.008))
        dwell_ms = _int_arg(args, "dwell_ms", 150)
        clearance = _non_negative_arg(args, "clearance", 0.05)
        approach_pose = _pose_from_named_arg(args, "slide_start_approach_pose") or _above(start_pose, clearance)
        release_pose = _pose_from_named_arg(args, "slide_release_pose")
        release_goal = (
            MotionGoal("move_to", pose=release_pose, metadata={"primitive": "Go", "phase": "slide_release", "target": obj.name, "atomic_action": "slide"})
            if release_pose is not None
            else MotionGoal("move_to", pose=_above(end_pose, clearance), metadata={"primitive": "Go", "phase": "slide_release", "target": obj.name, "atomic_action": "slide"})
        )
        return [
            MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "slide_start_above", "target": obj.name}),
            MotionGoal("move_to", pose=start_pose, metadata={"primitive": "Go", "phase": "slide_contact", "target": obj.name, "atomic_action": "slide"}),
            MotionGoal("move_relative", relative=_relative(z=-depth), metadata={"primitive": "MoveR", "phase": "slide_press", "target": obj.name, "atomic_action": "slide"}),
            MotionGoal("move_relative", relative=_relative(x=end_pose.get("x", 0.0) - start_pose.get("x", 0.0), y=end_pose.get("y", 0.0) - start_pose.get("y", 0.0), z=end_pose.get("z", 0.0) - start_pose.get("z", 0.0)), metadata={"primitive": "MoveR", "phase": "slide_drag", "target": obj.name, "atomic_action": "slide"}),
            _wait(dwell_ms, phase="slide_dwell", object_name=obj.name),
            release_goal,
        ]

    def push_pull_control(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        contact_pose = _pose_from_named_arg(args, "push_pull_contact_pose") or _pose_from_named_arg(args, "contact_pose") or _pose_from_args(args) or obj.pose
        approach_pose = _pose_from_named_arg(args, "push_pull_approach_pose") or _above(
            contact_pose, _non_negative_arg(args, "clearance", 0.06)
        )
        retract_pose = _pose_from_named_arg(args, "push_pull_retract_pose") or approach_pose
        distance = _non_negative_arg(args, "distance_m", 0.05)
        direction = str(args.get("direction", "push")).strip().lower()
        if direction not in {"push", "pull"}:
            raise ValueError("push_pull direction must be 'push' or 'pull'")
        relative = _relative(x=distance if direction == "push" else -distance)
        dwell_ms = _int_arg(args, "dwell_ms", 150)
        return [
            MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "push_pull_above", "target": obj.name}),
            MotionGoal("move_to", pose=contact_pose, metadata={"primitive": "Go", "phase": "push_pull_contact", "target": obj.name, "atomic_action": "push_pull"}),
            MotionGoal("move_relative", relative=relative, metadata={"primitive": "MoveR", "phase": "push_pull_actuate", "target": obj.name, "atomic_action": "push_pull"}),
            _wait(dwell_ms, phase="push_pull_dwell", object_name=obj.name),
            MotionGoal("move_to", pose=retract_pose, metadata={"primitive": "Go", "phase": "push_pull_retract", "target": obj.name}),
        ]

    def controlled_liquid_transfer(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        target_pose = _pose_from_args(args) or obj.pose
        dwell_ms = _int_arg(args, "dwell_ms", 1000)
        if args.get("pump_do") is None:
            raise ValueError("controlled liquid transfer requires source actuator metadata pump_do")
        pump_do = _non_negative_int_arg(args, "pump_do", 0)
        pump_on = args.get("pump_on", 1)
        pump_off = args.get("pump_off", 0)
        goals: list[MotionGoal] = []
        hold_pose = _pose_from_named_arg(args, "src_hold_pose")
        if hold_pose:
            goals.append(MotionGoal("move_to", pose=_above(hold_pose, 0.0), metadata={"primitive": "Go", "phase": "source_hold", "object": obj.name}))
        approach_pose = _pose_from_named_arg(args, "dispense_approach_pose") or _above(
            target_pose, _non_negative_arg(args, "clearance", 0.08)
        )
        dispense_pose = _pose_from_named_arg(args, "dispense_pose")
        retract_pose = _pose_from_named_arg(args, "dispense_retract_pose")
        goals.append(MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "dispense_above", "object": obj.name, "target": args.get("target_object", obj.name)}))
        if dispense_pose is not None:
            goals.append(MotionGoal("move_to", pose=dispense_pose, metadata={"primitive": "Go", "phase": "dispense_pose", "object": obj.name, "target": args.get("target_object", obj.name)}))
        goals.extend(
            [
                MotionGoal("set_do", io={"channel": pump_do, "value": pump_on}, metadata={"primitive": "DO", "phase": "pump_on", "object": obj.name, "atomic_action": "pick_place", "cleanup_io": {"channel": pump_do, "value": pump_off}}),
                _wait(dwell_ms, phase="dispense_dwell", object_name=obj.name),
                MotionGoal("set_do", io={"channel": pump_do, "value": pump_off}, metadata={"primitive": "DO", "phase": "pump_off", "object": obj.name, "atomic_action": "pick_place"}),
            ]
        )
        if retract_pose is not None:
            goals.append(MotionGoal("move_to", pose=retract_pose, metadata={"primitive": "Go", "phase": "dispense_retract", "object": obj.name, "target": args.get("target_object", obj.name)}))
        return goals

    def twist(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        angle_deg = _configuration_angle_deg(obj, args)
        angle_rad = radians(angle_deg)
        twist_pose = _pose_from_named_arg(args, "twist_pose")
        if twist_pose is not None:
            approach_pose = _pose_from_named_arg(args, "twist_approach_pose") or _above(
                twist_pose, _non_negative_arg(args, "clearance", 0.08)
            )
            retract_pose = _pose_from_named_arg(args, "twist_retract_pose") or approach_pose
            return [
                MotionGoal("move_to", pose=approach_pose, metadata={"primitive": "Go", "phase": "twist_above", "object": obj.name}),
                MotionGoal("move_to", pose=twist_pose, metadata={"primitive": "Go", "phase": "twist_contact", "object": obj.name, "atomic_action": "twist"}),
                _set_gripper(False, obj.name, args, phase="twist_grip"),
                MotionGoal("move_relative", relative=_relative(roll=angle_rad), metadata={"primitive": "MoveR", "phase": "twist", "object": obj.name, "atomic_action": "twist", "source_angle_deg": angle_deg}),
                _wait(_int_arg(args, "dwell_ms", 300), phase="twist_dwell", object_name=obj.name),
                MotionGoal("move_relative", relative=_relative(roll=-angle_rad), metadata={"primitive": "MoveR", "phase": "twist_recover", "object": obj.name, "atomic_action": "twist", "source_angle_deg": -angle_deg}),
                _set_gripper(True, obj.name, args, phase="twist_release"),
                MotionGoal("move_to", pose=retract_pose, metadata={"primitive": "Go", "phase": "twist_retract", "object": obj.name}),
            ]
        return _pick_sequence(obj.pose, obj.name, args) + [
            MotionGoal("move_relative", relative=_relative(roll=angle_rad), metadata={"primitive": "MoveR", "phase": "twist", "object": obj.name, "atomic_action": "twist", "source_angle_deg": angle_deg}),
            _wait(_int_arg(args, "dwell_ms", 300), phase="twist_dwell", object_name=obj.name),
            MotionGoal("move_relative", relative=_relative(roll=-angle_rad), metadata={"primitive": "MoveR", "phase": "twist_recover", "object": obj.name, "atomic_action": "twist", "source_angle_deg": -angle_deg}),
        ]

    def capture_image(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        metadata = {
            "primitive": "Vision_CaptureImage",
            "cam_name": str(args.get("cam_name", obj.metadata.get("cam_name", "Camera1"))),
            "img_name": str(args.get("img_name", "Image_All")),
            "object": obj.name,
        }
        observed_object = args.get("observed_object")
        if isinstance(observed_object, str) and observed_object:
            metadata["observed_object"] = observed_object
        return [
            MotionGoal(
                "capture_image",
                metadata=metadata,
            )
        ]

class SlideSkillTemplate(ObjectSkillTemplate):
    template_name = "slide"

    def build(self, obj: WorldObject, skill: str, args: dict[str, Any]) -> list[MotionGoal]:
        if skill in {"axis_move_abs", "slide_move_abs", "move_slide_abs"}:
            return [self.move_abs(obj, args)]
        if skill in {"axis_move_rel", "slide_move_rel", "move_slide_rel"}:
            return [self.move_rel(obj, args)]
        if skill in {"axis_home", "slide_home"}:
            return [MotionGoal("slide_home", metadata={"primitive": "SlideHome", "object": obj.name, **_slide_common_metadata(args)})]
        if skill in {"axis_stop", "slide_stop"}:
            return [MotionGoal("slide_stop", metadata={"primitive": "SlideStop", "object": obj.name})]
        return super().build(obj, skill, args)

    def move_abs(self, obj: WorldObject, args: dict[str, Any]) -> MotionGoal:
        position_mm = _float_arg(args, "position_mm", _float_arg(args, "target_mm", 0.0))
        return MotionGoal(
            "slide_move_abs",
            metadata={
                "primitive": "SlideMoveAbs",
                "object": obj.name,
                "position_mm": position_mm,
                **_slide_common_metadata(args),
            },
        )

    def move_rel(self, obj: WorldObject, args: dict[str, Any]) -> MotionGoal:
        delta_mm = _float_arg(args, "delta_mm", 0.0)
        return MotionGoal(
            "slide_move_rel",
            metadata={
                "primitive": "SlideMoveRel",
                "object": obj.name,
                "delta_mm": delta_mm,
                **_slide_common_metadata(args),
            },
        )


class NavigationSkillTemplate(ObjectSkillTemplate):
    template_name = "navigation"

    def build(self, obj: WorldObject, skill: str, args: dict[str, Any]) -> list[MotionGoal]:
        if skill in {"base_move_relative", "base_move_rel", "move_base_rel"}:
            return [self.move_base_rel(obj, args)]
        if skill == "base_stop":
            return [MotionGoal("base_stop", metadata={"primitive": "BaseStop", "object": obj.name})]
        if skill in {"navigate_to", "navigate_to_pose"}:
            return [self.navigate_to_pose(obj, args)]
        if skill == "stop_navigation":
            return [MotionGoal("stop_navigation", metadata={"primitive": "StopNavigation", "object": obj.name})]
        return super().build(obj, skill, args)

    def move_base_rel(self, obj: WorldObject, args: dict[str, Any]) -> MotionGoal:
        return MotionGoal(
            "base_move_rel",
            metadata={
                "primitive": "BaseMoveRel",
                "object": obj.name,
                "delta_x_m": _float_arg(args, "delta_x_m", 0.0),
                "delta_yaw_rad": _float_arg(args, "delta_yaw_rad", 0.0),
                **_base_common_metadata(args),
            },
        )

    def navigate_to_pose(self, obj: WorldObject, args: dict[str, Any]) -> MotionGoal:
        target_pose = _pose_from_args(args) or obj.pose
        frame_id = str(args.get("frame_id", obj.frame_id or "map")).strip()
        if not frame_id:
            raise ValueError("navigation frame_id must not be empty")
        return MotionGoal(
            "nav_to_pose",
            pose=target_pose,
            metadata={"primitive": "NavigateToPose", "target": obj.name, "frame_id": frame_id},
        )


def _uses_controlled_liquid_transfer(obj: WorldObject, args: dict[str, Any]) -> bool:
    method = _transfer_method(args)
    if method in {"pump", "valve"}:
        return True
    if method == "dropwise":
        return _has_actuated_dispense_channel(obj, args)
    if _has_actuated_dispense_channel(obj, args):
        return True
    return False


def _transfer_method(args: dict[str, Any]) -> str:
    method = args.get("transfer_method", args.get("transfer_mode"))
    return method.strip().lower() if isinstance(method, str) else ""


def _has_actuated_dispense_channel(obj: WorldObject, args: dict[str, Any]) -> bool:
    if args.get("pump_do") is not None or obj.metadata.get("pump_do") is not None:
        return True
    dispense_mode = str(obj.metadata.get("dispense_mode", "")).strip().lower()
    if dispense_mode in {"pump", "valve", "actuated", "actuated_dropper"}:
        return True
    return False


def _configuration_angle_deg(obj: WorldObject, args: dict[str, Any]) -> float:
    if "angle_deg" in args:
        return _float_arg(args, "angle_deg", 90.0)
    state_value = args.get("target_state")
    state = state_value.strip().lower() if isinstance(state_value, str) else state_value
    if state in {"closed", "off", "locked"}:
        return _finite_value(obj.metadata.get("close_angle_deg", -90.0), "close_angle_deg")
    if state in {"open", "on", "unlocked"}:
        return _finite_value(obj.metadata.get("open_angle_deg", 90.0), "open_angle_deg")
    return 90.0


class HandleContainerSkillTemplate(ObjectSkillTemplate):
    template_name = "handle_container"

    def build(self, obj: WorldObject, skill: str, args: dict[str, Any]) -> list[MotionGoal]:
        if skill == "grasp_handle":
            return self.grasp_handle(obj, args)
        if skill in {"transfer_liquid", "pour"}:
            return self.pour(obj, args)
        if skill == "pour_bottle":
            return self.pour_bottle(obj, args)
        return super().build(obj, skill, args)

    def grasp_handle(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        approach_offset = _offset_arg(args, "approach_offset", {"x": 0.0, "y": -0.12, "z": 0.08, "roll": 0.0, "pitch": 1.57, "yaw": 0.0})
        approach_offset = _offset_arg(args, "handle_approach_offset", approach_offset)
        grasp_offset = _offset_arg(args, "grasp_offset", {"x": 0.0, "y": -0.055, "z": 0.045, "roll": 0.0, "pitch": 1.57, "yaw": 0.0})
        grasp_offset = _offset_arg(args, "handle_grasp_offset", grasp_offset)
        pre = _pose_from_named_arg(args, "handle_approach_pose") or _pose_from_named_arg(args, "approach_pose") or transform_object_offset(obj.pose, approach_offset)
        grasp = _pose_from_named_arg(args, "handle_grasp_pose") or _pose_from_named_arg(args, "grasp_pose") or transform_object_offset(obj.pose, grasp_offset)
        lift = _pose_from_named_arg(args, "handle_lift_pose") or _pose_from_named_arg(args, "lift_pose")
        if lift is None:
            lift = dict(pre)
            lift["z"] += _non_negative_arg(
                args, "handle_lift_z", _non_negative_arg(args, "lift_z", 0.08)
            )
        return [
            MotionGoal("move_to", pose=pre, metadata={"primitive": "Go", "phase": "pre_handle_grasp", "object": obj.name, "atomic_action": "pick_place"}),
            _set_gripper(True, obj.name, args, phase="open_for_handle"),
            MotionGoal("move_to", pose=grasp, metadata={"primitive": "Go", "phase": "handle_grasp", "object": obj.name, "atomic_action": "pick_place"}),
            _set_gripper(False, obj.name, args, phase="close_handle"),
            MotionGoal("move_to", pose=lift, metadata={"primitive": "Go", "phase": "lift", "object": obj.name, "atomic_action": "pick_place"}),
        ]

    def pour(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        if _uses_controlled_liquid_transfer(obj, args):
            return self.controlled_liquid_transfer(obj, args)
        return self.pour_bottle(obj, args)

    def pour_bottle(self, obj: WorldObject, args: dict[str, Any]) -> list[MotionGoal]:
        target = _pose_from_args(args) or obj.pose
        target_name = str(args.get("target_object", "target"))
        default_angle = 35.0 if _transfer_method(args) == "dropwise" else 120.0
        angle_deg = _float_arg(args, "angle_deg", default_angle)
        angle_rad = radians(angle_deg)
        pour_approach = _pose_from_named_arg(args, "pour_approach_pose") or _above(
            target, _non_negative_arg(args, "tilt_clearance", 0.16)
        )
        pour_pose = _pose_from_named_arg(args, "pour_pose")
        pour_recover = _pose_from_named_arg(args, "pour_recover_pose")
        goals = _pick_sequence(obj.pose, obj.name, args)
        goals.append(MotionGoal("move_to", pose=pour_approach, metadata={"primitive": "Go", "phase": "pour_above", "object": obj.name, "target": target_name}))
        if pour_pose is not None:
            goals.append(MotionGoal("move_to", pose=pour_pose, metadata={"primitive": "Go", "phase": "pour_pose", "object": obj.name, "target": target_name}))
        goals.extend(
            [
                MotionGoal("move_relative", relative=_relative(roll=angle_rad), metadata={"primitive": "MoveR", "phase": "pour_tilt", "object": obj.name, "target": target_name, "atomic_action": "pour", "source_angle_deg": angle_deg}),
                _wait(_int_arg(args, "dwell_ms", 1000), phase="pour_dwell", object_name=obj.name),
                MotionGoal("move_relative", relative=_relative(roll=-angle_rad), metadata={"primitive": "MoveR", "phase": "pour_recover", "object": obj.name, "target": target_name, "atomic_action": "pour", "source_angle_deg": -angle_deg}),
            ]
        )
        if pour_recover is not None:
            goals.append(MotionGoal("move_to", pose=pour_recover, metadata={"primitive": "Go", "phase": "pour_retract", "object": obj.name, "target": target_name}))
        if _bool_arg(
            args,
            "return_to_source",
            _bool_arg(args, "return_to_src", True),
        ):
            goals.extend(_place_sequence(obj.pose, obj.name, obj.name, args))
        return goals


class BottleSkillTemplate(HandleContainerSkillTemplate):
    template_name = "body_container"

    def build(self, obj: WorldObject, skill: str, args: dict[str, Any]) -> list[MotionGoal]:
        if skill == "grasp_handle":
            return self.grasp_body(obj, args)
        return super().build(obj, skill, args)


def _pick_sequence(source_pose: Pose, object_name: str, args: dict[str, Any]) -> list[MotionGoal]:
    settle_ms = _int_arg(args, "settle_ms", 300)
    pick_pose = _pose_from_named_arg(args, "pick_pose")
    contact_pose = pick_pose or source_pose
    above = _pose_from_named_arg(args, "pick_approach_pose") or _above(
        contact_pose, _non_negative_arg(args, "src_clearance", 0.12)
    )
    pick_down = MotionGoal(
        "move_to",
        pose=contact_pose,
        metadata={"primitive": "Go", "phase": "pick_down", "object": object_name, "atomic_action": "pick_place"},
    )
    lift_pose = _pose_from_named_arg(args, "pick_lift_pose")
    pick_lift = MotionGoal(
        "move_to",
        pose=lift_pose or above,
        metadata={"primitive": "Go", "phase": "pick_lift", "object": object_name, "atomic_action": "pick_place"},
    )
    goals = [
        MotionGoal("move_to", pose=above, metadata={"primitive": "Go", "phase": "pick_above", "object": object_name, "atomic_action": "pick_place"}),
        *_gripper_position_goal(args, "pick_approach_pose", object_name, phase="pick_approach_gripper"),
        pick_down,
        *_gripper_position_goal(args, "pick_pose", object_name, phase="pick_pose_gripper"),
    ]
    if _taught_gripper_position(args, "pick_pose") is None:
        goals.append(_set_gripper(False, object_name, args, phase="pick_close"))
    goals.extend([
        _wait(settle_ms, phase="pick_settle", object_name=object_name),
        pick_lift,
        *_gripper_position_goal(args, "pick_lift_pose", object_name, phase="pick_lift_gripper"),
    ])
    return goals


def _place_sequence(target_pose: Pose, held_object: str, target_name: str, args: dict[str, Any]) -> list[MotionGoal]:
    settle_ms = _int_arg(args, "settle_ms", 300)
    place_pose = _pose_from_named_arg(args, "place_pose")
    contact_pose = place_pose or target_pose
    above = _pose_from_named_arg(args, "place_approach_pose") or _above(
        contact_pose, _non_negative_arg(args, "dst_clearance", 0.12)
    )
    place_down = MotionGoal(
        "move_to",
        pose=contact_pose,
        metadata={"primitive": "Go", "phase": "place_down", "object": held_object, "target": target_name, "atomic_action": "pick_place"},
    )
    retreat_pose = _pose_from_named_arg(args, "place_retreat_pose")
    place_retreat = MotionGoal(
        "move_to",
        pose=retreat_pose or above,
        metadata={"primitive": "Go", "phase": "place_retreat", "object": held_object, "target": target_name, "atomic_action": "pick_place"},
    )
    goals = [
        MotionGoal("move_to", pose=above, metadata={"primitive": "Go", "phase": "place_above", "object": held_object, "target": target_name, "atomic_action": "pick_place"}),
        *_gripper_position_goal(args, "place_approach_pose", str(held_object), phase="place_approach_gripper", target=target_name),
        place_down,
        *_gripper_position_goal(args, "place_pose", str(held_object), phase="place_pose_gripper", target=target_name),
    ]
    if _taught_gripper_position(args, "place_pose") is None:
        goals.append(_set_gripper(True, str(held_object), args, phase="place_open", target=target_name))
    goals.extend([
        _wait(settle_ms, phase="place_settle", object_name=str(held_object)),
        place_retreat,
        *_gripper_position_goal(args, "place_retreat_pose", str(held_object), phase="place_retreat_gripper", target=target_name),
    ])
    return goals


def _grasp_at_pose(pre: Pose, grasp: Pose, object_name: str, args: dict[str, Any]) -> list[MotionGoal]:
    lift = _pose_from_named_arg(args, "lift_pose") or pre
    return [
        MotionGoal("move_to", pose=pre, metadata={"primitive": "Go", "phase": "pre_grasp", "object": object_name, "atomic_action": "pick_place"}),
        _set_gripper(True, object_name, args, phase="open_for_grasp"),
        MotionGoal("move_to", pose=grasp, metadata={"primitive": "Go", "phase": "grasp", "object": object_name, "atomic_action": "pick_place"}),
        _set_gripper(False, object_name, args, phase="close_grasp"),
        MotionGoal("move_to", pose=lift, metadata={"primitive": "Go", "phase": "lift", "object": object_name, "atomic_action": "pick_place"}),
    ]


def _set_gripper(open_: bool, object_name: str, args: dict[str, Any], *, phase: str, target: str | None = None) -> MotionGoal:
    io = None
    if args.get("grip_do") is not None:
        channel = _non_negative_int_arg(args, "grip_do", 0)
        value = args.get("open_val", 0) if open_ else args.get("close_val", 1)
        io = {"channel": channel, "value": value}
    metadata = {"primitive": "Gripper", "phase": phase, "object": object_name, "atomic_action": "pick_place"}
    if target is not None:
        metadata["target"] = target
    return MotionGoal("open_gripper" if open_ else "close_gripper", gripper_open=open_, io=io, metadata=metadata)


def _gripper_position_goal(
    args: dict[str, Any],
    phase_key: str,
    object_name: str,
    *,
    phase: str,
    target: str | None = None,
) -> list[MotionGoal]:
    position = _taught_gripper_position(args, phase_key)
    if position is None:
        return []
    metadata = {
        "primitive": "GripperPosition",
        "phase": phase,
        "object": object_name,
        "atomic_action": "pick_place",
        "source_phase": phase_key,
    }
    if target is not None:
        metadata["target"] = target
    return [MotionGoal("set_gripper", gripper_position=position, metadata=metadata)]


def _taught_gripper_position(args: dict[str, Any], phase_key: str) -> float | None:
    flat_key = f"{phase_key}_gripper_position"
    if flat_key in args:
        return _gripper_position(args.get(flat_key))
    positions = args.get("gripper_positions")
    if "gripper_positions" in args and not isinstance(positions, dict):
        raise ValueError("gripper_positions must be an object")
    if isinstance(positions, dict) and phase_key in positions:
        return _gripper_position(positions.get(phase_key))
    return None


def _wait(duration_ms: int, *, phase: str, object_name: str) -> MotionGoal:
    if duration_ms < 0:
        raise ValueError("wait duration_ms must be non-negative")
    return MotionGoal("wait", duration_ms=duration_ms, metadata={"primitive": "Wait", "phase": phase, "object": object_name})


def _slide_common_metadata(args: dict[str, Any]) -> dict[str, float]:
    metadata: dict[str, float] = {}
    for key in ["velocity_mm_s", "acceleration_mm_s2", "deceleration_mm_s2", "timeout_s"]:
        if key in args:
            metadata[key] = _float_arg(args, key, 0.0)
    return metadata


def _base_common_metadata(args: dict[str, Any]) -> dict[str, float]:
    metadata: dict[str, float] = {}
    for key in ["linear_speed_m_s", "timeout_s"]:
        if key in args:
            metadata[key] = _float_arg(args, key, 0.0)
    return metadata


def _above(pose: Pose, clearance: float) -> Pose:
    clearance = _finite_value(clearance, "clearance")
    result = _finite_pose(pose, "pose")
    result["z"] += clearance
    return result


def _relative(x: float = 0.0, y: float = 0.0, z: float = 0.0, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> Pose:
    return {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}


def _direction_relative(direction: str, distance: float) -> Pose:
    direction = direction.strip().lower()
    if direction == "left":
        return _relative(y=distance)
    if direction == "right":
        return _relative(y=-distance)
    if direction == "forward":
        return _relative(x=distance)
    if direction == "backward":
        return _relative(x=-distance)
    if direction == "up":
        return _relative(z=distance)
    if direction == "down":
        return _relative(z=-distance)
    raise ValueError(
        "direction must be left, right, forward, backward, up, or down"
    )


def transform_object_offset(object_pose: Pose, offset: Pose) -> Pose:
    return compose_pose(
        _finite_pose(object_pose, "object pose"),
        _finite_pose(offset, "object offset"),
    )


def _pose_from_args(args: dict[str, Any]) -> Pose | None:
    if "target_pose" not in args:
        return None
    pose = args.get("target_pose")
    if not isinstance(pose, dict):
        raise ValueError("target_pose must be a pose object")
    return _finite_pose(pose, "target_pose")


def _pose_from_named_arg(args: dict[str, Any], key: str) -> Pose | None:
    if key not in args:
        return None
    pose = args.get(key)
    if not isinstance(pose, dict):
        raise ValueError(f"{key} must be a pose object")
    return _finite_pose(pose, key)


def _offset_arg(args: dict[str, Any], key: str, default: Pose) -> Pose:
    offset = _finite_pose(default, f"{key} default")
    if key not in args:
        return offset
    value = args.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a pose object")
    unknown = set(value) - {"x", "y", "z", "roll", "pitch", "yaw"}
    if unknown:
        raise ValueError(
            f"{key} contains unsupported pose axes: "
            + ", ".join(sorted(unknown))
        )
    for axis in ["x", "y", "z", "roll", "pitch", "yaw"]:
        if axis not in value:
            continue
        offset[axis] = _finite_value(value[axis], f"{key}.{axis}")
    return offset


def _float_arg(args: dict[str, Any], key: str, default: float) -> float:
    value = args.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be numeric") from None
    if not isfinite(result):
        raise ValueError(f"{key} must be finite")
    return result


def _gripper_position(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("gripper position must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError("gripper position must be numeric") from None
    if not isfinite(result):
        raise ValueError("gripper position must be finite")
    if not 0.0 <= result <= 0.044:
        raise ValueError("gripper position must be within [0.0, 0.044] m")
    return result


def _int_arg(args: dict[str, Any], key: str, default: int) -> int:
    value = args.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be an integer") from None
    if not isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{key} must be an integer")
    return int(numeric)


def _non_negative_int_arg(args: dict[str, Any], key: str, default: int) -> int:
    result = _int_arg(args, key, default)
    if result < 0:
        raise ValueError(f"{key} must be non-negative")
    return result


def _non_negative_arg(args: dict[str, Any], key: str, default: float) -> float:
    result = _float_arg(args, key, default)
    if result < 0.0:
        raise ValueError(f"{key} must be non-negative")
    return result


def _bool_arg(args: dict[str, Any], key: str, default: bool) -> bool:
    value = args.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"{key} must be a boolean")


def _finite_value(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric") from None
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _finite_pose(pose: Pose, name: str) -> Pose:
    if not isinstance(pose, dict):
        raise ValueError(f"{name} must be a pose object")
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    unknown = set(pose) - set(axes)
    if unknown:
        raise ValueError(
            f"{name} contains unsupported pose axes: "
            + ", ".join(sorted(unknown))
        )
    invalid_types = [
        axis for axis in axes if isinstance(pose.get(axis, 0.0), bool)
    ]
    if invalid_types:
        raise ValueError(
            f"{name} contains non-numeric values: {', '.join(invalid_types)}"
        )
    try:
        result = {axis: float(pose.get(axis, 0.0)) for axis in axes}
    except (TypeError, ValueError):
        raise ValueError(f"{name} must contain numeric pose values") from None
    invalid = [axis for axis, value in result.items() if not isfinite(value)]
    if invalid:
        raise ValueError(f"{name} contains non-finite values: {', '.join(invalid)}")
    return result
