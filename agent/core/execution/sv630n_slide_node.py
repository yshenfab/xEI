#!/usr/bin/env python3
"""Closed-core ROS2 node implementation for the OpenEI SV630N slide."""

from __future__ import annotations

import importlib
import json
import math
import sys
import threading
from pathlib import Path
from typing import Any

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from openei_slide_driver.action import SlideMove


class SV630NSlideNode(Node):
    """ROS2 wrapper around the local sv630n_slide SDK module."""

    def __init__(self) -> None:
        super().__init__("sv630n_slide_node")
        self.declare_parameter("code_dir", "/home/openarm/ws_sv630n/final_code")
        self.declare_parameter("iface", "eno1")
        self.declare_parameter("slave_index", 0)
        self.declare_parameter("min_pos_mm", -350.0)
        self.declare_parameter("max_pos_mm", 90.0)
        self.declare_parameter("max_relative_mm", 20.0)
        self.declare_parameter("default_velocity_mm_s", 10.0)
        self.declare_parameter("default_acceleration_mm_s2", 50.0)
        self.declare_parameter("default_deceleration_mm_s2", 50.0)
        self.declare_parameter("homing_method", 23)
        self.declare_parameter("homing_search_speed_mm_s", 5.0)
        self.declare_parameter("homing_latch_speed_mm_s", 1.0)
        self.declare_parameter("homing_acceleration_mm_s2", 30.0)
        self.declare_parameter("tolerance_mm", 0.1)
        self.declare_parameter("default_timeout_s", 20.0)
        self.declare_parameter("auto_disable", True)
        self.declare_parameter("state_topic", "/linear_slide/state")
        self.declare_parameter("action_name", "/linear_slide/move")
        self.declare_parameter("stop_service", "/linear_slide/stop")
        self.declare_parameter("status_service", "/linear_slide/status")
        self.declare_parameter("enable_service", "/linear_slide/enable")
        self.declare_parameter("disable_service", "/linear_slide/disable")
        self.declare_parameter("reset_fault_service", "/linear_slide/reset_fault")
        self._validate_parameters()

        self._slide: Any | None = None
        self._connection_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._motion_active = False
        self._maintenance_active = False
        self._action_callbacks = ReentrantCallbackGroup()
        self._service_callbacks = ReentrantCallbackGroup()
        self._state_pub = self.create_publisher(String, self._param("state_topic"), 10)
        self._action_server = ActionServer(
            self,
            SlideMove,
            self._param("action_name"),
            execute_callback=self._execute,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=self._action_callbacks,
        )
        self.create_service(
            Trigger,
            self._param("stop_service"),
            self._stop,
            callback_group=self._service_callbacks,
        )
        self.create_service(
            Trigger,
            self._param("status_service"),
            self._status,
            callback_group=self._service_callbacks,
        )
        self.create_service(
            Trigger,
            self._param("enable_service"),
            self._enable,
            callback_group=self._service_callbacks,
        )
        self.create_service(
            Trigger,
            self._param("disable_service"),
            self._disable,
            callback_group=self._service_callbacks,
        )
        self.create_service(
            Trigger,
            self._param("reset_fault_service"),
            self._reset_fault,
            callback_group=self._service_callbacks,
        )
        self.create_timer(1.0, lambda: self._publish_state(status="idle"))

    def _goal_callback(self, goal_request: SlideMove.Goal) -> GoalResponse:
        if goal_request.command not in {"move_abs", "move_rel", "home"}:
            self.get_logger().warn(f"Rejecting unsupported slide command: {goal_request.command}")
            return GoalResponse.REJECT
        try:
            self._validate_request(goal_request)
        except ValueError as exc:
            self.get_logger().warn(f"Rejecting invalid slide goal: {exc}")
            return GoalResponse.REJECT
        with self._state_lock:
            if self._motion_active or self._maintenance_active:
                self.get_logger().warn("Rejecting slide goal: another operation is active")
                return GoalResponse.REJECT
            self._motion_active = True
        return GoalResponse.ACCEPT

    def _cancel_callback(self, goal_handle: Any) -> CancelResponse:
        try:
            self._quick_stop()
            return CancelResponse.ACCEPT
        except Exception as exc:
            self.get_logger().error(f"Slide cancel failed: {exc}")
            return CancelResponse.REJECT

    def _execute(self, goal_handle: Any) -> SlideMove.Result:
        request = goal_handle.request
        result = SlideMove.Result()
        try:
            if request.command == "move_abs":
                position = self._move_abs(goal_handle, request)
            elif request.command == "move_rel":
                position = self._move_rel(goal_handle, request)
            elif request.command == "home":
                position = self._home(goal_handle, request)
            else:
                raise ValueError(f"unsupported command: {request.command}")
            if goal_handle.is_cancel_requested:
                raise InterruptedError("slide motion canceled")
            goal_handle.succeed()
            result.success = True
            result.message = f"{request.command} complete"
            result.position_mm = float(position)
        except Exception as exc:
            try:
                self._quick_stop()
            except Exception as stop_exc:
                self.get_logger().error(f"Slide quick stop after failure failed: {stop_exc}")
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
            else:
                goal_handle.abort()
            result.success = False
            result.message = str(exc)
            result.position_mm = self._position_mm()
        finally:
            if self._slide is not None and bool(self._param("auto_disable")):
                try:
                    self._slide.disable()
                except Exception as exc:
                    self.get_logger().warn(f"Slide auto-disable failed: {exc}")
            with self._state_lock:
                self._motion_active = False
        self._publish_state(status=result.message, moving=False)
        return result

    def _move_abs(self, goal_handle: Any, request: SlideMove.Goal) -> float:
        target_mm = float(request.target_mm)
        self._validate_abs(target_mm)
        slide = self._ensure_slide()
        self._prepare_profile(slide, request)
        self._publish_feedback(goal_handle, target_mm=target_mm, status="move_abs_start")
        target_counts = slide.move_abs_mm(target_mm)
        self._wait_until_target(goal_handle, slide, target_counts, request.timeout_s)
        return self._position_mm(slide)

    def _move_rel(self, goal_handle: Any, request: SlideMove.Goal) -> float:
        delta_mm = float(request.delta_mm)
        self._validate_relative(delta_mm)
        slide = self._ensure_slide()
        current_mm = self._position_mm(slide)
        target_mm = current_mm + delta_mm
        self._validate_abs(target_mm)
        self._prepare_profile(slide, request)
        self._publish_feedback(goal_handle, target_mm=target_mm, status="move_rel_start")
        target_counts = slide.move_rel_mm(delta_mm)
        self._wait_until_target(goal_handle, slide, target_counts, request.timeout_s)
        return self._position_mm(slide)

    def _home(self, goal_handle: Any, request: SlideMove.Goal) -> float:
        slide = self._ensure_slide()
        self._publish_feedback(goal_handle, target_mm=0.0, status="home_start")
        slide.home(
            homing_method=int(self._param("homing_method")),
            search_speed_mm_s=float(self._param("homing_search_speed_mm_s")),
            latch_speed_mm_s=float(self._param("homing_latch_speed_mm_s")),
            acceleration_mm_s2=float(self._param("homing_acceleration_mm_s2")),
            timeout=self._timeout_s(request.timeout_s, 90.0),
        )
        return self._position_mm(slide)

    def _stop(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        del request
        try:
            self._quick_stop()
            response.success = True
            response.message = "slide quick stop sent"
        except Exception as exc:
            response.success = False
            response.message = str(exc)
        self._publish_state(status=response.message)
        return response

    def _status(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        del request
        with self._state_lock:
            moving = self._motion_active
            maintenance = self._maintenance_active
        payload = {
            "connected": self._slide is not None,
            "moving": moving,
            "maintenance": maintenance,
            "position_mm": self._position_mm(),
        }
        response.success = self._slide is not None
        response.message = json.dumps(payload, ensure_ascii=False)
        return response

    def _enable(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        return self._call_slide_method("enable", response)

    def _disable(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        return self._call_slide_method("disable", response)

    def _reset_fault(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        return self._call_slide_method("fault_reset", response)

    def _call_slide_method(self, method_name: str, response: Trigger.Response) -> Trigger.Response:
        with self._state_lock:
            if self._motion_active or self._maintenance_active:
                response.success = False
                response.message = "slide is busy; stop the motion before maintenance"
                return response
            self._maintenance_active = True
        try:
            getattr(self._ensure_slide(), method_name)()
            response.success = True
            response.message = f"slide {method_name} complete"
        except Exception as exc:
            response.success = False
            response.message = str(exc)
        finally:
            with self._state_lock:
                self._maintenance_active = False
        self._publish_state(status=response.message)
        return response

    def _ensure_slide(self) -> Any:
        if self._slide is not None:
            return self._slide
        with self._connection_lock:
            if self._slide is not None:
                return self._slide
            code_dir = Path(str(self._param("code_dir"))).expanduser()
            if str(code_dir) not in sys.path:
                sys.path.insert(0, str(code_dir))
            module = importlib.import_module("sv630n_slide")
            slide_cls = getattr(module, "SV630NSlide")
            slide = slide_cls(
                iface=str(self._param("iface")),
                slave_index=int(self._param("slave_index")),
            )
            slide.connect()
            self._slide = slide
        self._publish_state(status="connected")
        return self._slide

    def _prepare_profile(self, slide: Any, request: SlideMove.Goal) -> None:
        slide.set_profile_position_mode()
        slide.set_profile_mm(
            velocity_mm_s=self._value_or_default(request.velocity_mm_s, "default_velocity_mm_s"),
            acceleration_mm_s2=self._value_or_default(request.acceleration_mm_s2, "default_acceleration_mm_s2"),
            deceleration_mm_s2=self._value_or_default(request.deceleration_mm_s2, "default_deceleration_mm_s2"),
        )
        slide.enable()

    def _wait_until_target(
        self, goal_handle: Any, slide: Any, target_counts: int, timeout_s: float
    ) -> None:
        ok = slide.wait_until_target_counts(
            target_counts,
            tolerance_counts=slide.mm_to_counts(float(self._param("tolerance_mm"))),
            timeout=self._timeout_s(timeout_s, float(self._param("default_timeout_s"))),
        )
        if goal_handle.is_cancel_requested:
            raise InterruptedError("slide motion canceled")
        if ok is not True:
            raise TimeoutError("slide motion timed out")

    def _quick_stop(self) -> None:
        slide = self._ensure_slide()
        slide.quick_stop()

    def _position_mm(self, slide: Any | None = None) -> float:
        slide = slide or self._slide
        if slide is None:
            return 0.0
        if hasattr(slide, "position_mm"):
            return float(slide.position_mm())
        return 0.0

    def _publish_feedback(self, goal_handle: Any, *, target_mm: float, status: str) -> None:
        feedback = SlideMove.Feedback()
        feedback.position_mm = self._position_mm()
        feedback.target_mm = float(target_mm)
        feedback.moving = True
        feedback.status = status
        goal_handle.publish_feedback(feedback)
        self._publish_state(status=status, target_mm=target_mm, moving=True)

    def _publish_state(self, *, status: str, target_mm: float | None = None, moving: bool = False) -> None:
        msg = String()
        msg.data = json.dumps(
            {
                "position_mm": self._position_mm(),
                "connected": self._slide is not None,
                "target_mm": target_mm,
                "moving": moving,
                "status": status,
            },
            ensure_ascii=False,
        )
        self._state_pub.publish(msg)

    def _validate_abs(self, target_mm: float) -> None:
        if not math.isfinite(target_mm):
            raise ValueError("slide target must be finite")
        min_pos = float(self._param("min_pos_mm"))
        max_pos = float(self._param("max_pos_mm"))
        if target_mm < min_pos or target_mm > max_pos:
            raise ValueError(f"target {target_mm:.3f} mm is outside [{min_pos:.3f}, {max_pos:.3f}] mm")

    def _validate_relative(self, delta_mm: float) -> None:
        if not math.isfinite(delta_mm):
            raise ValueError("slide relative distance must be finite")
        limit = float(self._param("max_relative_mm"))
        if abs(delta_mm) > limit:
            raise ValueError(
                f"relative distance {delta_mm:.3f} mm exceeds ±{limit:.3f} mm"
            )

    def _value_or_default(self, value: float, parameter_name: str) -> float:
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0:
            raise ValueError(f"{parameter_name} must be finite and non-negative")
        result = numeric if numeric > 0.0 else float(self._param(parameter_name))
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError(f"{parameter_name} must be positive and finite")
        return result

    @staticmethod
    def _timeout_s(value: float, default: float) -> float:
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0:
            raise ValueError("slide timeout must be finite and non-negative")
        result = numeric if numeric > 0.0 else float(default)
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError("slide timeout must be positive and finite")
        return result

    def _validate_request(self, request: SlideMove.Goal) -> None:
        target_mm = float(request.target_mm)
        delta_mm = float(request.delta_mm)
        if not math.isfinite(target_mm) or not math.isfinite(delta_mm):
            raise ValueError("target and delta must be finite")
        if request.command == "move_abs":
            self._validate_abs(target_mm)
        elif request.command == "move_rel":
            self._validate_relative(delta_mm)
        self._value_or_default(request.velocity_mm_s, "default_velocity_mm_s")
        self._value_or_default(
            request.acceleration_mm_s2, "default_acceleration_mm_s2"
        )
        self._value_or_default(
            request.deceleration_mm_s2, "default_deceleration_mm_s2"
        )
        self._timeout_s(request.timeout_s, float(self._param("default_timeout_s")))

    def _validate_parameters(self) -> None:
        minimum = float(self._param("min_pos_mm"))
        maximum = float(self._param("max_pos_mm"))
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum >= maximum:
            raise ValueError("slide min_pos_mm and max_pos_mm must be finite with min < max")
        positive_names = (
            "max_relative_mm",
            "default_velocity_mm_s",
            "default_acceleration_mm_s2",
            "default_deceleration_mm_s2",
            "homing_search_speed_mm_s",
            "homing_latch_speed_mm_s",
            "homing_acceleration_mm_s2",
            "tolerance_mm",
            "default_timeout_s",
        )
        for name in positive_names:
            value = float(self._param(name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"slide {name} must be positive and finite")
        if not str(self._param("iface")).strip():
            raise ValueError("slide iface must not be empty")

    def _param(self, name: str) -> Any:
        return self.get_parameter(name).value

    def destroy_node(self) -> bool:
        if self._slide is not None:
            try:
                self._slide.close()
            except Exception:
                pass
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = SV630NSlideNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
