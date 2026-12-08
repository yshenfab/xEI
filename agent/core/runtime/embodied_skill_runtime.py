from __future__ import annotations

import inspect
import math
import time
from dataclasses import replace
from typing import Any, Callable, Sequence

from open.types import RobotState, SkillCall, SkillPlan, WorldObject
from core.runtime.frames import FrameTransformer
from core.runtime.safety import RuntimeSafetyGate
from core.runtime.skills import BottleSkillTemplate, HandleContainerSkillTemplate, MotionGoal, NavigationSkillTemplate, ObjectSkillTemplate, SlideSkillTemplate
from core.runtime.state import CompiledSkillStep, RuntimeFeedback, RuntimeState


class EmbodiedSkillRuntime:
    def __init__(
        self,
        executor: Any,
        *,
        frame_transformer: FrameTransformer | None = None,
        output_frame: str = "robot_base",
        safety_gate: RuntimeSafetyGate | None = None,
        skill_action_bindings: dict[str, Any] | None = None,
        skill_runtime_bindings: dict[str, Any] | None = None,
        min_object_confidence: float = 0.2,
        grounding_attempts: int = 2,
        grounding_retry_delay_s: float = 0.0,
    ):
        self.executor = executor
        self.output_frame = str(output_frame).strip()
        if not self.output_frame:
            raise ValueError("output_frame must not be empty")
        self.frame_transformer = frame_transformer or FrameTransformer(
            target_frame=self.output_frame
        )
        self.safety_gate = safety_gate or RuntimeSafetyGate()
        self.skill_action_bindings = skill_action_bindings or skill_runtime_bindings or {}
        self.min_object_confidence = _finite_float(
            min_object_confidence, "min_object_confidence"
        )
        if not 0.0 <= self.min_object_confidence <= 1.0:
            raise ValueError("min_object_confidence must be within [0, 1]")
        self.grounding_attempts = _positive_integer(
            grounding_attempts, "grounding_attempts"
        )
        self.grounding_retry_delay_s = _finite_float(
            grounding_retry_delay_s, "grounding_retry_delay_s"
        )
        if self.grounding_retry_delay_s < 0.0:
            raise ValueError("grounding_retry_delay_s must be non-negative")
        self.state = RuntimeState()
        self.generic_template = ObjectSkillTemplate()
        self.handle_container_template = HandleContainerSkillTemplate()
        self.body_container_template = BottleSkillTemplate()
        self.slide_template = SlideSkillTemplate()
        self.navigation_template = NavigationSkillTemplate()

    def compile(self, plan: SkillPlan, world: list[WorldObject]) -> list[CompiledSkillStep]:
        """Resolve grounded objects and expand skill calls into robot-frame goals."""

        objects_by_name = self._objects_in_runtime_frame(world)
        return [self._compile_call(call, index, objects_by_name) for index, call in enumerate(plan.calls)]

    def precheck(
        self,
        plan: SkillPlan,
        world: list[WorldObject],
        *,
        robot_state: RobotState | None = None,
    ) -> RuntimeFeedback | None:
        """Validate that the plan can be prepared before asking the user to confirm it."""

        objects_by_name = self._objects_in_runtime_frame(world)
        simulated_held = set(_held_objects(robot_state)) if robot_state is not None else set()
        for index, call in enumerate(plan.calls):
            feedback = self._precondition_feedback(
                call,
                objects_by_name,
                robot_state,
                held_objects=simulated_held,
            )
            if feedback is not None:
                return feedback
            try:
                step = self._compile_call(call, index, objects_by_name)
                self._validate_motion_goals(step.motion_goals)
            except Exception as exc:
                return RuntimeFeedback(
                    ok=False,
                    stage="compile_skill_call",
                    status="failed",
                    message=str(exc),
                    skill_call=call.to_dict(),
                    suggested_recovery=["human_check", "re_plan"],
                    details={
                        "call_index": index,
                        "world_objects": sorted(objects_by_name.keys()),
                    },
                )
            _update_simulated_holding(simulated_held, self._runtime_call_for_binding(call))
        return None

    def execute(
        self,
        plan: SkillPlan,
        world: list[WorldObject],
        *,
        world_provider: Callable[..., list[WorldObject]] | None = None,
        robot_state_provider: Callable[[], RobotState] | None = None,
    ) -> list[dict]:
        self.state = RuntimeState(status="running")
        self._set_final_world(world)
        executed: list[dict] = []
        for index, call in enumerate(plan.calls):
            robot_state = self._robot_state_for_skill_call(call, robot_state_provider, executed)
            current_world, world_objects = self._world_for_executable_call(
                call,
                world,
                world_provider,
                robot_state,
                executed,
            )
            try:
                step = self._compile_call(call, index, world_objects)
            except Exception as exc:
                feedback = RuntimeFeedback(
                    ok=False,
                    stage="compile_skill_call",
                    status="failed",
                    message=str(exc),
                    skill_call=call.to_dict(),
                    suggested_recovery=["stop", "human_check"],
                )
                self.state.add_feedback(feedback)
                raise SkillRuntimeError(
                    f"Runtime could not prepare {call.skill}: {exc}",
                    executed=executed,
                    feedback=feedback,
                ) from exc
            obj = world_objects[step.object_name]
            try:
                # Validate the complete atomic skill before moving anything.
                # This prevents a bad late goal from leaving a half-executed
                # contact, insertion, or liquid-transfer sequence.
                self._validate_motion_goals(step.motion_goals)
            except Exception as exc:
                feedback = RuntimeFeedback(
                    ok=False,
                    stage="validate_motion_goals",
                    status="failed",
                    message=str(exc),
                    skill_call=step.skill_call.to_dict(),
                    suggested_recovery=["human_check", "re_plan"],
                    details={"call_index": index},
                )
                self.state.add_feedback(feedback)
                raise SkillRuntimeError(
                    f"Runtime rejected {call.skill} before execution: {exc}",
                    executed=executed,
                    feedback=feedback,
                ) from exc

            pending_cleanups: list[MotionGoal] = []
            for goal in step.motion_goals:
                cleanup_goal = _cleanup_goal_for(goal)
                if cleanup_goal is not None:
                    _register_cleanup(pending_cleanups, cleanup_goal)
                try:
                    result = self.executor.execute(goal)
                except Exception as exc:
                    result = {
                        "ok": False,
                        "status": "failed",
                        "message": f"executor raised {type(exc).__name__}: {exc}",
                    }
                if not isinstance(result, dict):
                    result = {
                        "ok": False,
                        "status": "failed",
                        "message": "executor returned a non-dictionary result",
                    }
                record = {
                    "skill_call": step.skill_call.to_dict(),
                    "motion_goal": goal.to_dict(),
                    "result": result,
                    "runtime_state": {
                        "compiled_step": step.index,
                        "object_frame": obj.frame_id,
                        "grounded_object": obj.to_dict(),
                        "resolved_args": step.resolved_args,
                        "robot_state": robot_state.to_dict() if robot_state is not None else None,
                        "world_snapshot": [item.to_dict() for item in current_world],
                    },
                }
                executed.append(record)
                if result.get("ok") is True:
                    _clear_completed_cleanup(pending_cleanups, goal)
                else:
                    message = str(result.get("message", "execution failed"))
                    cleanup_records = self._execute_pending_cleanups(
                        pending_cleanups,
                        step=step,
                        obj=obj,
                        robot_state=robot_state,
                        current_world=current_world,
                    )
                    executed.extend(cleanup_records)
                    feedback = RuntimeFeedback(
                        ok=False,
                        stage="execute_motion_goal",
                        status="failed",
                        message=message,
                        skill_call=step.skill_call.to_dict(),
                        motion_goal=goal.to_dict(),
                        suggested_recovery=["stop", "human_check"],
                        details={
                            "executor_result": result,
                            "failed_goal": goal.to_dict(),
                            "policy": "stop_on_failure",
                            "cleanup_results": [
                                item["result"] for item in cleanup_records
                            ],
                        },
                    )
                    self.state.add_feedback(feedback)
                    raise SkillRuntimeError(
                        f"Execution failed during {step.skill_call.skill}: {message}",
                        executed=executed,
                        feedback=feedback,
                    )
                self.state.add_feedback(
                    RuntimeFeedback(
                        ok=True,
                        stage="execute_motion_goal",
                        status="running",
                        message=str(result.get("message", "ok")),
                        skill_call=step.skill_call.to_dict(),
                        motion_goal=goal.to_dict(),
                    )
                )
        self.state.add_feedback(RuntimeFeedback(ok=True, stage="plan", status="succeeded", message="plan completed"))
        return executed

    def _validate_motion_goals(self, goals: Sequence[MotionGoal]) -> None:
        executor_validator = getattr(self.executor, "validate_goal", None)
        for goal in goals:
            self.safety_gate.validate_goal(goal)
            if callable(executor_validator):
                executor_validator(goal)
            cleanup_goal = _cleanup_goal_for(goal)
            if cleanup_goal is not None:
                self.safety_gate.validate_goal(cleanup_goal)
                if callable(executor_validator):
                    executor_validator(cleanup_goal)

    def _execute_pending_cleanups(
        self,
        cleanups: Sequence[MotionGoal],
        *,
        step: CompiledSkillStep,
        obj: WorldObject,
        robot_state: RobotState | None,
        current_world: list[WorldObject],
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for cleanup in reversed(cleanups):
            try:
                result = self.executor.execute(cleanup)
            except Exception as exc:
                result = {
                    "ok": False,
                    "status": "failed",
                    "message": f"cleanup raised {type(exc).__name__}: {exc}",
                }
            if not isinstance(result, dict):
                result = {
                    "ok": False,
                    "status": "failed",
                    "message": "cleanup executor returned a non-dictionary result",
                }
            records.append(
                {
                    "skill_call": step.skill_call.to_dict(),
                    "motion_goal": cleanup.to_dict(),
                    "result": result,
                    "runtime_state": {
                        "compiled_step": step.index,
                        "cleanup": True,
                        "object_frame": obj.frame_id,
                        "grounded_object": obj.to_dict(),
                        "resolved_args": step.resolved_args,
                        "robot_state": (
                            robot_state.to_dict()
                            if robot_state is not None
                            else None
                        ),
                        "world_snapshot": [
                            item.to_dict() for item in current_world
                        ],
                    },
                }
            )
        return records

    def _robot_state_for_skill_call(
        self,
        call: SkillCall,
        robot_state_provider: Callable[[], RobotState] | None,
        executed: list[dict],
    ) -> RobotState | None:
        if robot_state_provider is None:
            return None
        try:
            robot_state = robot_state_provider()
            if not isinstance(robot_state, RobotState):
                raise TypeError("robot_state_provider must return RobotState")
            robot_state_dict = robot_state.to_dict()
        except Exception as exc:
            feedback = RuntimeFeedback(
                ok=False,
                stage="robot_state",
                status="failed",
                message=f"robot state read failed before {call.skill}: {exc}",
                skill_call=call.to_dict(),
                suggested_recovery=["human_check", "stop"],
            )
            self.state.add_feedback(feedback)
            raise SkillRuntimeError(
                f"Robot state read failed before {call.skill}: {exc}",
                executed=executed,
                feedback=feedback,
            ) from exc
        self.state.current_robot_state = robot_state_dict
        self.state.add_feedback(
            RuntimeFeedback(
                ok=True,
                stage="robot_state",
                status="running",
                message=f"robot state read for {call.skill}",
                skill_call=call.to_dict(),
                details={"robot_state": robot_state_dict},
            )
        )
        return robot_state

    def _world_for_executable_call(
        self,
        call: SkillCall,
        fallback_world: list[WorldObject],
        world_provider: Callable[..., list[WorldObject]] | None,
        robot_state: RobotState | None,
        executed: list[dict],
    ) -> tuple[list[WorldObject], dict[str, WorldObject]]:
        attempts = self.grounding_attempts if world_provider is not None else 1
        last_feedback: RuntimeFeedback | None = None
        for attempt in range(1, attempts + 1):
            try:
                current_world = self._world_for_skill_call(
                    call,
                    fallback_world,
                    world_provider,
                    executed,
                    attempt=attempt,
                    attempts=attempts,
                )
            except SkillRuntimeError:
                if attempt >= attempts:
                    raise
                self._sleep_between_grounding_attempts()
                continue
            world_objects = self._objects_in_runtime_frame(current_world)
            feedback = self._precondition_feedback(call, world_objects, robot_state)
            if feedback is None:
                return current_world, world_objects
            if not bool(feedback.details.get("retryable", False)):
                last_feedback = feedback
                break
            if attempt >= attempts:
                last_feedback = feedback
                break
            retry_feedback = RuntimeFeedback(
                ok=False,
                stage="precondition_check",
                status="running",
                message=f"{feedback.message}; retrying grounding",
                skill_call=call.to_dict(),
                suggested_recovery=["re_ground"],
                details={**feedback.details, "attempt": attempt, "attempts": attempts},
            )
            self.state.add_feedback(retry_feedback)
            self._sleep_between_grounding_attempts()
        if last_feedback is None:
            last_feedback = RuntimeFeedback(
                ok=False,
                stage="precondition_check",
                status="failed",
                message="runtime precondition failed",
                skill_call=call.to_dict(),
                suggested_recovery=["stop", "human_check"],
            )
        self.state.add_feedback(last_feedback)
        raise SkillRuntimeError(
            f"Runtime precondition failed before {call.skill}: {last_feedback.message}",
            executed=executed,
            feedback=last_feedback,
        )

    def _world_for_skill_call(
        self,
        call: SkillCall,
        fallback_world: list[WorldObject],
        world_provider: Callable[..., list[WorldObject]] | None,
        executed: list[dict],
        *,
        attempt: int = 1,
        attempts: int = 1,
    ) -> list[WorldObject]:
        if world_provider is None:
            self._set_final_world(fallback_world)
            return fallback_world
        try:
            target_queries = _required_scene_object_names(call)
            current_world = _call_world_provider(world_provider, target_queries)
            if not isinstance(current_world, list) or not all(
                isinstance(item, WorldObject) for item in current_world
            ):
                raise TypeError(
                    "world_provider must return a list of WorldObject instances"
                )
        except Exception as exc:
            retrying = attempt < attempts
            feedback = RuntimeFeedback(
                ok=False,
                stage="world_grounding",
                status="running" if retrying else "failed",
                message=f"world grounding failed before {call.skill}: {exc}" + ("; retrying" if retrying else ""),
                skill_call=call.to_dict(),
                suggested_recovery=["re_ground"] if retrying else ["stop", "human_check"],
                details={
                    "attempt": attempt,
                    "attempts": attempts,
                    "target_queries": target_queries,
                },
            )
            self.state.add_feedback(feedback)
            raise SkillRuntimeError(
                f"World grounding failed before {call.skill}: {exc}",
                executed=executed,
                feedback=feedback,
            ) from exc
        self._set_final_world(current_world)
        self.state.add_feedback(
            RuntimeFeedback(
                ok=True,
                stage="world_grounding",
                status="running",
                message=f"world grounded for {call.skill}",
                skill_call=call.to_dict(),
                details={"attempt": attempt, "attempts": attempts},
            )
        )
        return current_world

    def _precondition_feedback(
        self,
        call: SkillCall,
        objects_by_name: dict[str, WorldObject],
        robot_state: RobotState | None = None,
        *,
        held_objects: set[str] | None = None,
    ) -> RuntimeFeedback | None:
        if robot_state is not None and (
            robot_state.mode == "error" or robot_state.last_error
        ):
            message = robot_state.last_error or "robot state monitor reported an error"
            return RuntimeFeedback(
                ok=False,
                stage="precondition_check",
                status="failed",
                message=f"robot state is not ready: {message}",
                skill_call=call.to_dict(),
                suggested_recovery=["wait_for_fresh_state", "human_check"],
                details={
                    "retryable": False,
                    "robot_state": robot_state.to_dict(),
                },
            )
        required_objects = _required_scene_object_names(call)
        missing_objects = [name for name in required_objects if name not in objects_by_name]
        invalid_objects: list[dict[str, Any]] = []
        retryable = bool(missing_objects)
        held_object = _held_object_name(call)
        current_held = sorted(held_objects) if held_objects is not None else _held_objects(robot_state) if robot_state is not None else []
        if held_object and (held_objects is not None or robot_state is not None) and held_object not in current_held:
            invalid_objects.append(
                {
                    "object_name": held_object,
                    "reason": f"robot is not currently holding required held_object {held_object!r}",
                    "held_objects": current_held,
                }
            )
        for name in required_objects:
            current = objects_by_name.get(name)
            if current is None:
                continue
            try:
                confidence = float(current.confidence)
            except (TypeError, ValueError):
                confidence = math.nan
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                retryable = True
                invalid_objects.append(
                    {
                        "object_name": current.name,
                        "reason": "confidence must be finite and within [0, 1]",
                        "confidence": current.confidence,
                    }
                )
            elif confidence < self.min_object_confidence:
                retryable = True
                invalid_objects.append(
                    {
                        "object_name": current.name,
                        "reason": (
                            f"confidence {confidence:.3f} below "
                            f"minimum {self.min_object_confidence:.3f}"
                        ),
                        "confidence": confidence,
                    }
                )
        if not missing_objects and not invalid_objects:
            return None
        details = {
            "retryable": retryable,
            "required_objects": required_objects,
            "held_object": held_object,
            "missing_objects": missing_objects,
            "invalid_objects": invalid_objects,
            "world_objects": sorted(objects_by_name.keys()),
            "world_snapshot": [item.to_dict() for item in objects_by_name.values()],
            "robot_state": robot_state.to_dict() if robot_state is not None else None,
            "held_objects": current_held,
        }
        message_parts = []
        if missing_objects:
            message_parts.append(f"missing objects: {', '.join(missing_objects)}")
        if invalid_objects:
            invalid_names = ", ".join(
                f"{item['object_name']} ({item.get('reason', 'invalid')})"
                for item in invalid_objects
            )
            message_parts.append(f"invalid objects: {invalid_names}")
        return RuntimeFeedback(
            ok=False,
            stage="precondition_check",
            status="failed",
            message="; ".join(message_parts),
            skill_call=call.to_dict(),
            suggested_recovery=["stop", "human_check"],
            details=details,
        )

    def _set_final_world(self, world: list[WorldObject]) -> None:
        self.state.final_world = [item.to_dict() for item in world]

    def _sleep_between_grounding_attempts(self) -> None:
        if self.grounding_retry_delay_s > 0.0:
            time.sleep(self.grounding_retry_delay_s)

    def _compile_call(
        self,
        call: SkillCall,
        index: int,
        objects_by_name: dict[str, WorldObject],
    ) -> CompiledSkillStep:
        runtime_call = self._runtime_call_for_binding(call)
        obj = self._execution_object_for_call(runtime_call, objects_by_name)
        template = self._template_for(runtime_call.owner, obj, runtime_call.skill)
        args = self._resolve_object_args(
            _runtime_args_for_call(runtime_call),
            objects_by_name,
            current_object=obj,
            current_skill=runtime_call.skill,
        )
        if runtime_call.arm_side != "none":
            args.setdefault("arm_side", runtime_call.arm_side)
        goals = template.build(obj, runtime_call.skill, args)
        goals = _expand_taught_phase_trajectories(goals, args)
        goals = [_with_arm_metadata(goal, runtime_call.arm_side) for goal in goals]
        return CompiledSkillStep(
            index=index,
            skill_call=runtime_call,
            object_name=obj.name,
            object_skills=list(obj.skills),
            object_roles=list(obj.roles),
            motion_goals=goals,
            resolved_args=args,
        )

    def _runtime_call_for_binding(self, call: SkillCall) -> SkillCall:
        binding = self.skill_action_bindings.get(call.skill)
        if not isinstance(binding, dict):
            return call
        runtime_skill = str(
            binding.get("action_template")
            or binding.get("template")
            or binding.get("skill")
            or call.skill
        )
        default_args = binding.get("default_args", {})
        args = dict(default_args) if isinstance(default_args, dict) else {}
        args.update(call.args)
        return SkillCall(
            owner=call.owner,
            skill=runtime_skill,
            target=call.target,
            args=args,
            expected_result=call.expected_result,
            arm_side=call.arm_side,
            step_id=call.step_id,
        )

    def _objects_in_runtime_frame(self, world: list[WorldObject]) -> dict[str, WorldObject]:
        if not isinstance(world, list):
            raise ValueError("world must be a list of WorldObject instances")
        objects: dict[str, WorldObject] = {}
        for item in world:
            if not isinstance(item, WorldObject):
                raise ValueError("world must contain only WorldObject instances")
            if not isinstance(item.name, str) or not item.name.strip():
                raise ValueError("world object name must not be empty")
            if item.name != item.name.strip():
                raise ValueError(
                    f"world object name must not contain surrounding whitespace: {item.name!r}"
                )
            if not isinstance(item.frame_id, str) or not item.frame_id.strip():
                raise ValueError(f"world object {item.name!r} frame_id must not be empty")
            if item.name in objects:
                raise ValueError(f"duplicate world object name: {item.name}")
            if item.has_role("mobile_platform", "navigation_target"):
                objects[item.name] = item
            else:
                objects[item.name] = self.frame_transformer.transform_object(item, self.output_frame)
        return objects

    def _resolve_object_args(
        self,
        args: dict[str, Any],
        objects_by_name: dict[str, WorldObject],
        *,
        current_object: WorldObject,
        current_skill: str,
    ) -> dict[str, Any]:
        resolved = dict(args)
        self._add_object_defaults(
            resolved,
            current_object,
            current_skill=current_skill,
            include_target_args=current_skill in {"place_held_object", "place"},
        )
        for object_key, pose_key in [
            ("target_object", "target_pose"),
            ("secondary_reference", "secondary_reference_pose"),
            ("waste_object", "waste_pose"),
            ("cleaning_source_object", "cleaning_source_pose"),
            ("src_hold_object", "src_hold_pose"),
        ]:
            object_name = resolved.get(object_key)
            if object_name is None:
                continue
            if not isinstance(object_name, str) or not object_name.strip():
                raise ValueError(
                    f"Skill arg {object_key!r} must be a non-empty object name"
                )
            if object_name != object_name.strip():
                raise ValueError(
                    f"Skill arg {object_key!r} must not contain surrounding whitespace"
                )
            obj = objects_by_name.get(object_name)
            if obj is None:
                raise ValueError(f"Skill arg {object_key!r} references unknown object: {object_name}")
            self._add_object_defaults(resolved, obj, current_skill=current_skill, include_target_args=True)
            if pose_key not in resolved:
                resolved[pose_key] = obj.pose
        _apply_placement_relation(resolved)
        return resolved

    def _add_object_defaults(
        self,
        resolved: dict[str, Any],
        obj: WorldObject,
        *,
        current_skill: str | None = None,
        include_target_args: bool = False,
    ) -> None:
        for key in ["cam_name", "pump_do", "grip_do", "open_val", "close_val"]:
            if key in obj.metadata:
                resolved.setdefault(key, obj.metadata[key])
        if current_skill is not None:
            _merge_metadata_skill_args(resolved, obj.metadata, current_skill)
            if include_target_args:
                _merge_metadata_skill_args(
                    resolved,
                    obj.metadata,
                    current_skill,
                    keys=["target_skill_args", "target_perception_args", "target_args"],
                )

    def _execution_object_for_call(
        self,
        call: SkillCall,
        objects_by_name: dict[str, WorldObject],
    ) -> WorldObject:
        if call.skill == "observe":
            return self._owner_object(call.owner, objects_by_name)
        if call.target:
            obj = objects_by_name.get(call.target)
            if obj is None:
                raise ValueError(f"Cannot compile skill for unknown target: {call.target}")
            return obj
        return self._owner_object(call.owner, objects_by_name)

    def _owner_object(self, owner: str, objects_by_name: dict[str, WorldObject]) -> WorldObject:
        owner_object_name = _OWNER_OBJECT_NAMES.get(owner)
        if owner_object_name is None:
            raise ValueError(f"Skill owner {owner!r} requires a target object")
        obj = objects_by_name.get(owner_object_name)
        if obj is None:
            raise ValueError(f"Skill owner {owner!r} requires missing system object {owner_object_name!r}")
        return obj

    def _template_for(self, owner: str, obj: WorldObject, skill: str) -> ObjectSkillTemplate:
        if owner == "linear_slide" or skill.startswith("axis_") or skill.startswith("slide_"):
            return self.slide_template
        if owner == "mobile_base" or skill in {"base_move_relative", "base_move_rel", "base_stop", "navigate_to", "navigate_to_pose", "stop_navigation"}:
            return self.navigation_template
        if skill == "grasp_handle":
            return self.handle_container_template
        if skill in {"transfer_liquid", "pour", "pour_bottle"}:
            return self.body_container_template
        if obj.has_skill("grasp_handle") or obj.metadata.get("grasp_strategy") == "handle":
            return self.handle_container_template
        return self.generic_template


class SkillRuntimeError(RuntimeError):
    def __init__(self, message: str, *, executed: list[dict], feedback: RuntimeFeedback):
        super().__init__(message)
        self.executed = executed
        self.feedback = feedback


def _with_arm_metadata(goal: MotionGoal, arm_side: str) -> MotionGoal:
    if arm_side == "none":
        return goal
    metadata = dict(goal.metadata or {})
    metadata.setdefault("arm_side", arm_side)
    return replace(goal, metadata=metadata)


def _expand_taught_phase_trajectories(
    goals: Sequence[MotionGoal],
    args: dict[str, Any],
) -> list[MotionGoal]:
    """Replace a taught phase endpoint with all manually sampled waypoints."""

    raw_trajectories = args.get("phase_trajectories")
    if not isinstance(raw_trajectories, dict):
        return list(goals)
    trajectories = {
        str(phase): points
        for phase, points in raw_trajectories.items()
        if isinstance(phase, str) and isinstance(points, list) and len(points) > 1
    }
    if not trajectories:
        return list(goals)

    expanded_phases: set[str] = set()
    gripper_phases: set[str] = set()
    expanded: list[MotionGoal] = []
    for goal in goals:
        phase = _taught_phase_for_goal(
            goal,
            args=args,
            trajectories=trajectories,
            already_expanded=expanded_phases,
        )
        if phase is None:
            source_phase = str((goal.metadata or {}).get("source_phase") or "")
            if goal.action == "set_gripper" and source_phase in gripper_phases:
                continue
            expanded.append(goal)
            continue

        points = trajectories[phase]
        for point_index, point in enumerate(points):
            pose = point.get("pose") if isinstance(point, dict) else None
            if not isinstance(pose, dict):
                raise ValueError(
                    f"phase_trajectories.{phase}[{point_index}].pose must be an object"
                )
            metadata = dict(goal.metadata or {})
            metadata.update(
                {
                    "source_phase": phase,
                    "taught_waypoint_index": point_index,
                    "taught_waypoint_count": len(points),
                }
            )
            if point.get("source_index") is not None:
                metadata["source_index"] = point["source_index"]
            expanded.append(MotionGoal("move_to", pose=dict(pose), metadata=metadata))
            if point.get("gripper_position") is not None:
                gripper_metadata = dict(metadata)
                gripper_metadata["primitive"] = "GripperPosition"
                expanded.append(
                    MotionGoal(
                        "set_gripper",
                        gripper_position=point["gripper_position"],
                        metadata=gripper_metadata,
                    )
                )
                gripper_phases.add(phase)
        expanded_phases.add(phase)

    missing = sorted(set(trajectories) - expanded_phases)
    if missing:
        raise ValueError(
            "Action template does not consume taught multi-waypoint phases: "
            + ", ".join(missing)
        )
    return expanded


def _taught_phase_for_goal(
    goal: MotionGoal,
    *,
    args: dict[str, Any],
    trajectories: dict[str, list[Any]],
    already_expanded: set[str],
) -> str | None:
    if goal.action != "move_to" or not isinstance(goal.pose, dict):
        return None
    source_phase = str((goal.metadata or {}).get("source_phase") or "")
    if source_phase in trajectories and source_phase not in already_expanded:
        return source_phase
    for phase in trajectories:
        if phase in already_expanded:
            continue
        if isinstance(args.get(phase), dict) and goal.pose == args[phase]:
            return phase
    return None


def _merge_metadata_skill_args(
    resolved: dict[str, Any],
    metadata: dict[str, Any],
    current_skill: str,
    *,
    keys: list[str] | None = None,
) -> None:
    # Object/skill-specific parameters include imported drag-teach waypoints
    # and must win over generic geometry-derived perception defaults. Explicit
    # call arguments are already present in ``resolved`` and still win because
    # the merge below uses setdefault.
    for key in keys or ["skill_args", "perception_args", "skill_inputs"]:
        value = metadata.get(key)
        if not isinstance(value, dict):
            continue
        if _has_nested_skill_args(value):
            _merge_flat_args(resolved, value)
            _merge_default_args(resolved, value.get("default"))
            _merge_default_args(resolved, value.get("*"))
            _merge_default_args(resolved, value.get(current_skill))
        else:
            _merge_default_args(resolved, value)


def _merge_default_args(resolved: dict[str, Any], defaults: Any) -> None:
    if not isinstance(defaults, dict):
        return
    for key, value in defaults.items():
        if key in {"phase_trajectories", "gripper_positions"}:
            current = resolved.get(key)
            if isinstance(current, dict) and isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    current.setdefault(nested_key, nested_value)
                continue
        resolved.setdefault(key, value)


def _merge_flat_args(resolved: dict[str, Any], defaults: dict[str, Any]) -> None:
    for key, value in defaults.items():
        if key in _SKILL_ARG_KEYS:
            continue
        resolved.setdefault(key, value)


def _has_nested_skill_args(value: dict[str, Any]) -> bool:
    return any(key in value for key in _SKILL_ARG_KEYS)


_SKILL_ARG_KEYS = {
    "*",
    "default",
    "observe",
    "move_object",
    "pick_up_object",
    "place_held_object",
    "transfer_liquid",
    "twist_control",
    "toggle_control",
    "slide_control",
    "push_pull_control",
    "insert_object",
    "swipe",
    "axis_move_abs",
    "axis_move_rel",
    "axis_home",
    "axis_stop",
    "base_move_relative",
    "navigate_to",
    "pick",
    "grasp_body",
    "grasp_handle",
    "place",
    "transfer",
    "insert",
    "insert_electrode",
    "press",
    "screen_tap",
    "screen_swipe",
    "twist",
    "pour",
    "pour_bottle",
    "capture_image",
}


_SCENE_OBJECT_ARG_KEYS = (
    "destination",
    "waste",
    "cleaning_source",
    "source_hold",
    "secondary_reference",
    "target_object",
    "waste_object",
    "cleaning_source_object",
    "src_hold_object",
)


_ARG_ALIASES = {
    "destination": "target_object",
    "held": "held_object",
    "waste": "waste_object",
    "cleaning_source": "cleaning_source_object",
    "source_hold": "src_hold_object",
}


_OWNER_OBJECT_NAMES = {
    "camera": "camera",
    "linear_slide": "linear_slide",
    "mobile_base": "mobile_base",
}


def _runtime_args_for_call(call: SkillCall) -> dict[str, Any]:
    args = dict(call.args)
    for public_key, runtime_key in _ARG_ALIASES.items():
        if public_key in args:
            args.setdefault(runtime_key, args[public_key])
    if call.skill == "observe" and call.target:
        args.setdefault("observed_object", call.target)
    return args


def _apply_placement_relation(args: dict[str, Any]) -> None:
    raw_relation = args.get("placement_relation", "")
    if raw_relation is None:
        return
    if not isinstance(raw_relation, str):
        raise ValueError("placement_relation must be a string")
    relation = raw_relation.strip().lower()
    target_pose = args.get("target_pose")
    if not relation or not isinstance(target_pose, dict):
        return
    pose = dict(target_pose)
    offset = _finite_float(args.get("placement_offset_m", 0.10), "placement_offset_m")
    if offset < 0.0:
        raise ValueError("placement_offset_m must be non-negative")
    if relation in {"near", "on_top", "inside", "drop_into", "insert_area"}:
        args["target_pose"] = pose
        return
    if relation == "left_of":
        pose["y"] = float(pose.get("y", 0.0)) + offset
    elif relation == "right_of":
        pose["y"] = float(pose.get("y", 0.0)) - offset
    elif relation == "in_front_of":
        pose["x"] = float(pose.get("x", 0.0)) + offset
    elif relation == "behind":
        pose["x"] = float(pose.get("x", 0.0)) - offset
    elif relation == "between":
        secondary = args.get("secondary_reference_pose")
        if not isinstance(secondary, dict):
            raise ValueError("placement_relation 'between' requires args.secondary_reference")
        for axis in ["x", "y", "z"]:
            pose[axis] = (
                _finite_float(pose.get(axis, 0.0), f"target_pose.{axis}")
                + _finite_float(
                    secondary.get(axis, 0.0), f"secondary_reference_pose.{axis}"
                )
            ) / 2.0
    else:
        raise ValueError(f"unsupported placement_relation: {relation}")
    args["target_pose"] = pose


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    numeric = _finite_float(value, name)
    if not numeric.is_integer() or numeric < 1.0:
        raise ValueError(f"{name} must be a positive integer")
    return int(numeric)


def _cleanup_goal_for(goal: MotionGoal) -> MotionGoal | None:
    raw = (goal.metadata or {}).get("cleanup_io")
    if raw is None:
        return None
    if not isinstance(raw, dict) or "channel" not in raw or "value" not in raw:
        raise ValueError("cleanup_io must contain channel and value")
    metadata = {
        "primitive": "DO",
        "phase": "failure_cleanup",
        "cleanup_for": (goal.metadata or {}).get("phase", goal.action),
    }
    arm_side = (goal.metadata or {}).get("arm_side")
    if arm_side is not None:
        metadata["arm_side"] = arm_side
    return MotionGoal(
        "set_do",
        io={"channel": raw["channel"], "value": raw["value"]},
        metadata=metadata,
    )


def _register_cleanup(pending: list[MotionGoal], cleanup: MotionGoal) -> None:
    key = _cleanup_key(cleanup)
    pending[:] = [item for item in pending if _cleanup_key(item) != key]
    pending.append(cleanup)


def _clear_completed_cleanup(pending: list[MotionGoal], goal: MotionGoal) -> None:
    if goal.action != "set_do" or goal.io is None:
        return
    pending[:] = [item for item in pending if item.io != goal.io]


def _cleanup_key(goal: MotionGoal) -> tuple[str, Any]:
    return goal.action, (goal.io or {}).get("channel")


def _required_scene_object_names(call: SkillCall) -> list[str]:
    names: list[str] = []
    owner_object_name = _OWNER_OBJECT_NAMES.get(call.owner)
    if owner_object_name is not None:
        names.append(owner_object_name)
    if call.target and call.target not in names:
        names.append(call.target)
    for key in _SCENE_OBJECT_ARG_KEYS:
        value = call.args.get(key)
        if isinstance(value, str) and value and value not in names:
            names.append(value)
    return names


def _call_world_provider(
    provider: Callable[..., list[WorldObject]], target_queries: Sequence[str]
) -> list[WorldObject]:
    """Pass Planner-selected object names when the provider supports queries."""

    try:
        signature = inspect.signature(provider)
    except (TypeError, ValueError):
        return provider(target_queries)
    accepts_argument = any(
        parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for parameter in signature.parameters.values()
    )
    return provider(target_queries) if accepts_argument else provider()


def _held_object_name(call: SkillCall) -> str | None:
    value = call.args.get("held", call.args.get("held_object"))
    if isinstance(value, str) and value:
        return value
    return None


def _held_objects(robot_state: RobotState) -> list[str]:
    held: list[str] = []
    for arm_state in robot_state.arms.values():
        if isinstance(arm_state, dict):
            value = arm_state.get("holding_object")
        else:
            value = getattr(arm_state, "holding_object", None)
        if isinstance(value, str) and value:
            held.append(value)
    return held


def _robot_is_holding(robot_state: RobotState, object_name: str) -> bool:
    return object_name in _held_objects(robot_state)


def _update_simulated_holding(held_objects: set[str], call: SkillCall) -> None:
    if call.skill in {"pick_up_object", "pick"} and call.target:
        held_objects.add(call.target)
        return
    if call.skill in {"place_held_object", "place"}:
        held = _held_object_name(call)
        if held:
            held_objects.discard(held)
