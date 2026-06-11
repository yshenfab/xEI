from __future__ import annotations

import re
from pathlib import Path
from robot_agent.json_utils import extract_json_object
from robot_agent.llm import DeepSeekClient, LLMError
from robot_agent.planning.task_planner.validator import validate_task_plan
from typing import Any

from robot_agent.types import ArmAssignment, RobotState, TaskPlan, TaskPlanStep, WorldObject


MAX_VALIDATION_REPAIR_ATTEMPTS = 2


class TaskPlanner:
    def __init__(self, llm: DeepSeekClient, root: Path):
        self.llm = llm
        self.root = root
        self.tool_dir = root / "robot_agent" / "planning" / "task_planner"

    def plan(
        self,
        instruction: str,
        world: list[WorldObject],
        robot_state: RobotState,
        *,
        memory_context: dict[str, Any] | None = None,
    ) -> TaskPlan:
        payload = {
            "instruction": instruction,
            "world": _semantic_world_view(world),
            "robot_state": robot_state.to_dict(),
            "memory_context": memory_context or {},
        }
        world_names = {item.name for item in world}
        if self.llm.enabled:
            try:
                task_plan = self._llm_plan_with_validation_repair(payload, world_names)
                return _finalize_task_plan(task_plan, instruction, world, robot_state)
            except ValueError as exc:
                return TaskPlan(
                    intent=instruction,
                    steps=[],
                    safety_notes=[f"LLM task planner failed validation: {exc}"],
                )
            except LLMError as exc:
                return _finalize_task_plan(
                    self._fallback(instruction, world, reason=str(exc), memory_context=memory_context),
                    instruction,
                    world,
                    robot_state,
                )
        return _finalize_task_plan(
            self._fallback(instruction, world, reason="DEEPSEEK_API_KEY is not set", memory_context=memory_context),
            instruction,
            world,
            robot_state,
        )

    def _system_prompt(self) -> str:
        prompt_dir = self.tool_dir / "prompts"
        identity = (prompt_dir / "identity.md").read_text(encoding="utf-8")
        input_contract = (prompt_dir / "input.md").read_text(encoding="utf-8")
        roles = (prompt_dir / "roles.md").read_text(encoding="utf-8")
        schema = (prompt_dir / "out_schema.json").read_text(encoding="utf-8")
        examples = (prompt_dir / "examples.md").read_text(encoding="utf-8")
        return "\n\n".join(
            [
                "You are task_planner. Return only valid JSON.",
                identity,
                f"Input:\n{input_contract}",
                roles,
                f"Output schema:\n{schema}",
                examples,
            ]
        )

    def _llm_plan_with_validation_repair(self, payload: dict[str, Any], world_names: set[str]) -> TaskPlan:
        system = self._system_prompt()
        raw = self.llm.chat_json(system=system, user=payload)
        errors: list[str] = []
        for attempt in range(MAX_VALIDATION_REPAIR_ATTEMPTS + 1):
            try:
                return validate_task_plan(extract_json_object(raw), world_names)
            except ValueError as exc:
                errors.append(str(exc))
                if attempt >= MAX_VALIDATION_REPAIR_ATTEMPTS:
                    break
                repair_system = _repair_system_prompt(
                    system,
                    previous_output=raw,
                    validation_error=str(exc),
                    attempt=attempt + 1,
                )
                try:
                    raw = self.llm.chat_json(system=repair_system, user=payload)
                except LLMError as repair_exc:
                    errors.append(f"repair attempt {attempt + 1} failed: {repair_exc}")
                    break
        raise ValueError("; ".join(errors))

    def _fallback(
        self,
        instruction: str,
        world: list[WorldObject],
        *,
        reason: str,
        memory_context: dict[str, Any] | None = None,
        allow_compound: bool = True,
    ) -> TaskPlan:
        lower = instruction.lower()
        safety_notes = [f"Using local fallback planner: {reason}"]
        last_failure = (memory_context or {}).get("last_failure")
        if last_failure:
            safety_notes.append(f"Previous failure context: {last_failure.get('message')}")
        negative_objects = _negative_object_names(lower, world)

        if allow_compound:
            compound_plan = self._fallback_compound(
                instruction,
                world,
                reason=reason,
                memory_context=memory_context,
                safety_notes=safety_notes,
            )
            if compound_plan is not None:
                return compound_plan

        if _mentions(lower, "滑轨", "线性滑轨", "导轨", "slide", "rail") and not _is_stationary_constraint_for(
            lower,
            {"滑轨", "线性滑轨", "导轨", "slide", "rail"},
        ):
            slide = _select_object(instruction, world, preferred_roles={"linear_axis"})
            if slide is None:
                return TaskPlan(
                    intent=instruction,
                    steps=[],
                    safety_notes=safety_notes + ["Cannot plan slide motion because no linear_slide object is in the world state."],
                )
            if _mentions(lower, "停止", "急停", "stop", "halt"):
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"stop slide {slide.name}",
                            target_object=slide.name,
                            constraints=["stop slide motion immediately"],
                            success_condition="slide stop command is sent",
                        )
                    ],
                    safety_notes=safety_notes,
                )
            if _mentions(lower, "回零", "归零", "home", "homing"):
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"home slide {slide.name}",
                            target_object=slide.name,
                            constraints=["keep clear of slide travel", "stop on homing error"],
                            success_condition="slide homing is completed",
                        )
                    ],
                    safety_notes=safety_notes,
                )
            distance_mm = _extract_distance_mm(instruction)
            if distance_mm is None:
                return TaskPlan(
                    intent=instruction,
                    steps=[],
                    safety_notes=safety_notes + ["Cannot plan slide move because no absolute position or relative distance was specified."],
                )
            if _slide_move_is_relative(lower):
                delta_mm = distance_mm if distance_mm < 0 else distance_mm * _slide_direction_multiplier(lower)
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"move slide {slide.name} relative {delta_mm:.3f} mm",
                            target_object=slide.name,
                            constraints=["stay within configured slide travel", "stop on execution error"],
                            motion_constraints={"slide_delta_mm": delta_mm},
                            success_condition="slide relative move is completed",
                        )
                    ],
                    safety_notes=safety_notes,
                )
            return TaskPlan(
                intent=instruction,
                steps=[
                    TaskPlanStep(
                        goal=f"move slide {slide.name} to {distance_mm:.3f} mm",
                        target_object=slide.name,
                        constraints=["stay within configured slide travel", "stop on execution error"],
                        motion_constraints={"slide_position_mm": distance_mm},
                        success_condition="slide absolute move is completed",
                    )
                ],
                safety_notes=safety_notes,
            )

        if _mentions(lower, "导航", "底盘", "移动底盘", "agv", "移动到", "去到", "navigate", "nav2", "go to") and not _is_stationary_constraint_for(
            lower,
            {"导航", "底盘", "移动底盘", "agv", "base", "mobile_base"},
        ):
            nav_target = _select_object(instruction, world, preferred_roles={"navigation_target"})
            mobile_base = _select_object(instruction, world, preferred_roles={"mobile_platform"})
            nav_object = nav_target or mobile_base
            if nav_object is None:
                return TaskPlan(
                    intent=instruction,
                    steps=[],
                    safety_notes=safety_notes + ["Cannot plan navigation because no mobile_base or navigation_goal object is in the world state."],
                )
            if _mentions(lower, "停止", "急停", "stop", "halt", "cancel"):
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"stop navigation for {nav_object.name}",
                            target_object=nav_object.name,
                            constraints=["cancel active navigation goal"],
                            success_condition="navigation stop command is sent",
                        )
                    ],
                    safety_notes=safety_notes,
                )
            base_constraints = _extract_base_relative_constraints(instruction)
            if mobile_base is not None and base_constraints:
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"move mobile base {mobile_base.name} relative",
                            target_object=mobile_base.name,
                            constraints=["use odometry feedback", "keep path clear", "stop on execution error"],
                            motion_constraints=base_constraints,
                            success_condition="mobile base relative move is completed",
                        )
                    ],
                    safety_notes=safety_notes,
                )
            nav_constraints = _extract_nav_constraints(instruction)
            if nav_target is None and not {"nav_x_m", "nav_y_m"}.issubset(nav_constraints):
                return TaskPlan(
                    intent=instruction,
                    steps=[],
                    safety_notes=safety_notes + ["Cannot plan navigation because no named navigation goal or nav_x_m/nav_y_m coordinates were specified."],
                )
            constraints = ["use map frame", "avoid people and obstacles", "stop on navigation error"]
            if nav_target is not None:
                constraints.append(f"destination: {nav_target.name}")
            return TaskPlan(
                intent=instruction,
                steps=[
                    TaskPlanStep(
                        goal=f"navigate to {nav_object.name}",
                        target_object=nav_object.name,
                        constraints=constraints,
                        motion_constraints=nav_constraints,
                        success_condition="navigation goal is reached",
                    )
                ],
                safety_notes=safety_notes,
            )

        if _mentions(lower, "拍照", "capture", "image", "视觉"):
            camera = _select_object(instruction, world, preferred_roles={"vision_sensor"})
            if camera:
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"capture image with {camera.name}",
                            target_object=camera.name,
                            constraints=["do not move the arm unless a camera pose is required"],
                            success_condition="image capture request is sent to the vision system",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "滑动", "swipe"):
            screen = _select_object(instruction, world, preferred_roles={"screen_target"})
            if screen:
                press_depth = _extract_distance_m(instruction)
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"swipe on {screen.name}",
                            target_object=screen.name,
                            constraints=["use shallow press depth", "avoid excessive force"],
                            motion_constraints={"press_depth_m": press_depth} if press_depth is not None else {},
                            success_condition="screen swipe gesture is completed",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "点击", "按", "tap", "press"):
            screen = _select_object(instruction, world, preferred_roles={"screen_target"})
            if screen:
                press_depth = _extract_distance_m(instruction)
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"tap {screen.name}",
                            target_object=screen.name,
                            constraints=["use shallow press depth", "avoid excessive force"],
                            motion_constraints={"press_depth_m": press_depth} if press_depth is not None else {},
                            success_condition="screen tap is completed",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "插电极", "插入电极", "insert electrode"):
            electrode = _select_object(instruction, world, preferred_roles={"insert_tool"}, exclude=negative_objects)
            bottle = _select_object(instruction, world, preferred_roles={"insert_target", "reaction_vessel"}, exclude=negative_objects)
            if electrode and bottle:
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"insert {electrode.name} into {bottle.name}",
                            target_object=electrode.name,
                            constraints=["approach vertically", "stop on contact anomaly", f"destination: {bottle.name}"],
                            success_condition=f"{electrode.name} is inserted into {bottle.name}",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "清洗", "clean"):
            bottle = _select_clean_target(instruction, world, exclude=negative_objects)
            if bottle:
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"clean {bottle.name}",
                            target_object=bottle.name,
                            constraints=["dump waste first", "add cleaning liquid", "dump cleaning liquid", "keep bottle stable"],
                            success_condition=f"{bottle.name} is cleaned",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "阀门", "气路", "valve"):
            valve = _select_object(instruction, world, preferred_roles={"valve"}, exclude=negative_objects)
            if valve:
                direction = "open" if _mentions(lower, "打开", "open") else "close" if _mentions(lower, "关闭", "close") else "turn"
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"{direction} {valve.name}",
                            target_object=valve.name,
                            constraints=["approach valve axis carefully", "limit torque", "stop on contact anomaly"],
                            success_condition=f"{valve.name} is {direction}ed",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "拧", "旋", "twist", "screw"):
            twist_target = _select_object(instruction, world, exclude=negative_objects)
            if twist_target:
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"twist {twist_target.name}",
                            target_object=twist_target.name,
                            constraints=["limit torque", "stop on contact anomaly"],
                            success_condition=f"{twist_target.name} twist operation is completed",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "加液", "分配", "dispense"):
            dispenser = _select_object(instruction, world, preferred_roles={"liquid_dispenser"}, exclude=negative_objects)
            target_exclude = set(negative_objects)
            if dispenser is not None:
                target_exclude.add(dispenser.name)
            target = (
                _target_object_after_marker(
                    instruction,
                    world,
                    markers=["给", "向", "入", "到", "进", "至", "into", "to"],
                    exclude=target_exclude,
                )
                or _select_object(instruction, world, preferred_roles={"reaction_vessel", "liquid_container"}, exclude=target_exclude)
            )
            if dispenser and target:
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"dispense liquid into {target.name}",
                            target_object=dispenser.name,
                            constraints=["open pump only at target", "respect requested dwell time if provided", f"destination: {target.name}"],
                            success_condition=f"liquid has been dispensed into {target.name}",
                        )
                    ],
                    safety_notes=safety_notes,
                )

        if _mentions(lower, "倒", "pour", "倾倒"):
            bottle = _source_object_for_pour(instruction, world, exclude=negative_objects) or _select_object(
                instruction,
                world,
                preferred_roles={"liquid_source", "liquid_container"},
                exclude=negative_objects,
            )
            target_exclude = set(negative_objects)
            if bottle is not None:
                target_exclude.add(bottle.name)
            target = _target_object_after_marker(
                instruction,
                world,
                markers=["给", "向", "入", "到", "进", "至", "into", "to"],
                exclude=target_exclude,
            )
            if bottle:
                constraints = ["hold container securely", "tilt slowly", "return upright after pouring"]
                if target is not None:
                    constraints.append(f"destination: {target.name}")
                return TaskPlan(
                    intent=instruction,
                    steps=[
                        TaskPlanStep(
                            goal=f"pour from {bottle.name}",
                            target_object=bottle.name,
                            constraints=constraints,
                            success_condition=f"{bottle.name} is poured" + (f" into {target.name}" if target else ""),
                        )
                    ],
                    safety_notes=safety_notes,
                )

        movable = _source_object_for_transfer(instruction, world, exclude=negative_objects) or _select_object(
            instruction,
            world,
            preferred_roles={"movable"},
            exclude=negative_objects,
        )
        surface_exclude = set(negative_objects)
        if movable is not None:
            surface_exclude.add(movable.name)
        surface = (
            _target_object_after_marker(
                instruction,
                world,
                markers=["放到", "放入", "放进", "转移到", "移到", "移入", "到", "入", "进", "onto", "into", "to"],
                exclude=surface_exclude,
            )
            or _select_object(instruction, world, preferred_roles={"surface", "place_target"}, exclude=surface_exclude)
        )
        if _mentions(lower, "place", "put", "放", "转移", "移到", "移入", "移动到", "move to", "transfer") and movable and surface and movable.name != surface.name:
            return TaskPlan(
                intent=instruction,
                steps=[
                    TaskPlanStep(
                        goal=f"transfer {movable.name} to {surface.name}",
                        target_object=movable.name,
                        constraints=["avoid collision", "keep object stable", "stop on execution error", f"destination: {surface.name}"],
                        success_condition=f"{movable.name} is stably placed on {surface.name}",
                    ),
                ],
                safety_notes=safety_notes,
            )

        selected = movable or _select_object(instruction, world)
        if selected is None:
            return TaskPlan(
                intent=instruction,
                steps=[],
                safety_notes=[f"Cannot plan because no grounded object matches the instruction. Planner fallback reason: {reason}"],
            )
        return TaskPlan(
            intent=instruction,
            steps=[
                TaskPlanStep(
                    goal=f"execute requested manipulation for {selected.name}",
                    target_object=selected.name,
                    constraints=["avoid collision", "stay within workspace", "stop on execution error"],
                    success_condition="requested manipulation completed",
                )
            ],
            safety_notes=safety_notes,
        )

    def _fallback_compound(
        self,
        instruction: str,
        world: list[WorldObject],
        *,
        reason: str,
        memory_context: dict[str, Any] | None,
        safety_notes: list[str],
    ) -> TaskPlan | None:
        segments = _compound_segments(instruction)
        if len(segments) <= 1:
            return None
        steps: list[TaskPlanStep] = []
        for segment in segments:
            segment_lower = segment.lower()
            if _is_negative_only_segment(segment_lower) or not _has_action_request(segment_lower):
                continue
            if not _segment_mentions_world_object(segment_lower, world) and not _mentions(segment_lower, "拍照", "capture", "image"):
                continue
            sub_plan = self._fallback(
                segment,
                world,
                reason=reason,
                memory_context=memory_context,
                allow_compound=False,
            )
            for step in sub_plan.steps:
                if _is_generic_fallback_step(step):
                    continue
                steps.append(step)
        if len(steps) <= 1:
            return None
        return TaskPlan(intent=instruction, steps=steps, safety_notes=safety_notes)


def _repair_system_prompt(system: str, *, previous_output: str, validation_error: str, attempt: int) -> str:
    return "\n\n".join(
        [
            system,
            "Validation repair request:",
            f"Repair attempt: {attempt}",
            "The previous JSON output failed strict validation. Return a complete corrected JSON task plan for the same input payload.",
            "Do not add, remove, or reinterpret the user's task intent except as required to satisfy the output contract.",
            f"Validation error:\n{validation_error}",
            f"Previous output:\n{previous_output}",
        ]
    )


def _select_object(
    instruction: str,
    world: list[WorldObject],
    preferred_roles: set[str] | None = None,
    exclude: set[str] | None = None,
) -> WorldObject | None:
    normalized = instruction.lower()
    excluded = exclude or set()
    best: WorldObject | None = None
    best_score = 0
    for item in world:
        if item.name in excluded:
            continue
        if preferred_roles and not item.has_role(*preferred_roles):
            continue
        score = _object_mention_score(item, normalized, role_scope=preferred_roles)
        if score > best_score:
            best = item
            best_score = score
    if best is not None:
        return best
    if preferred_roles:
        for item in world:
            if item.name in excluded:
                continue
            if preferred_roles and not item.has_role(*preferred_roles):
                continue
            if not _is_system_motion_object(item):
                return item
        return None
    for item in world:
        if item.name in excluded:
            continue
        if not _is_system_motion_object(item):
            return item
    for item in world:
        if item.name not in excluded:
            return item
    return None


def _finalize_task_plan(task_plan: TaskPlan, instruction: str, world: list[WorldObject], robot_state: RobotState | None = None) -> TaskPlan:
    task_plan = _ensure_step_ids(task_plan)
    task_plan = _normalize_system_motion_constraints(task_plan, instruction, world)
    task_plan = _normalize_arm_assignments(task_plan, instruction, world, robot_state)
    return _enforce_stationary_system_defaults(task_plan, instruction, world)


def _ensure_step_ids(task_plan: TaskPlan) -> TaskPlan:
    changed = False
    seen: set[str] = set()
    steps: list[TaskPlanStep] = []
    for index, step in enumerate(task_plan.steps):
        step_id = _normalized_step_id(step.step_id) or _default_step_id(index)
        if step_id in seen:
            step_id = _default_step_id(index)
        seen.add(step_id)
        if step_id != step.step_id:
            changed = True
        steps.append(_copy_step(step, step_id=step_id))
    if not changed:
        return task_plan
    return TaskPlan(intent=task_plan.intent, steps=steps, safety_notes=task_plan.safety_notes)


def _normalize_arm_assignments(
    task_plan: TaskPlan,
    instruction: str,
    world: list[WorldObject],
    robot_state: RobotState | None = None,
) -> TaskPlan:
    objects_by_name = {item.name: item for item in world}
    changed = False
    steps: list[TaskPlanStep] = []
    for step in task_plan.steps:
        obj = objects_by_name.get(step.target_object)
        assigned_arm, coordination, reason = _resolve_arm_assignment(step, obj, instruction, world, robot_state)
        if (
            assigned_arm != step.assigned_arm
            or coordination != step.coordination
            or reason != step.arm_assignment_reason
        ):
            changed = True
        steps.append(
            _copy_step(
                step,
                assigned_arm=assigned_arm,
                coordination=coordination,
                arm_assignment_reason=reason,
            )
        )
    if not changed:
        return task_plan
    return TaskPlan(intent=task_plan.intent, steps=steps, safety_notes=task_plan.safety_notes)


def _resolve_arm_assignment(
    step: TaskPlanStep,
    obj: WorldObject | None,
    instruction: str,
    world: list[WorldObject],
    robot_state: RobotState | None = None,
) -> tuple[ArmAssignment, str, str]:
    lower = instruction.lower()
    if obj is not None and _is_non_arm_object(obj):
        return "none", "sequential", f"{obj.name} is controlled by a non-arm executor"

    if _explicit_bimanual_request(lower) or _step_requires_bimanual(step):
        return "both", "synchronized", "user explicitly requested bimanual coordination"

    explicit_arm = _explicit_arm_request(lower)
    if explicit_arm is not None:
        return explicit_arm, "sequential", f"user explicitly requested the {explicit_arm} arm"

    default_arm = _default_arm_assignment(robot_state)
    if obj is None:
        return default_arm, "sequential", f"target object is unavailable; selected the {default_arm} default arm"

    preferred = _metadata_arm_assignment(obj)
    if preferred is not None:
        return preferred, "sequential", f"{obj.name} metadata prefers the {preferred} arm"

    arm_from_pose = _arm_from_pose_y(obj.pose)
    if arm_from_pose is not None:
        return arm_from_pose, "sequential", f"{obj.name} is in the {'positive-y/left' if arm_from_pose == 'left' else 'negative-y/right'} workspace"

    destination = _destination_from_step(step, world)
    if destination is not None:
        preferred = _metadata_arm_assignment(destination)
        if preferred is not None:
            return preferred, "sequential", f"destination {destination.name} metadata prefers the {preferred} arm"
        arm_from_destination = _arm_from_pose_y(destination.pose)
        if arm_from_destination is not None:
            return arm_from_destination, "sequential", f"destination {destination.name} is in the {'positive-y/left' if arm_from_destination == 'left' else 'negative-y/right'} workspace"

    return default_arm, "sequential", f"{obj.name} is near the centerline; selected the {default_arm} default/available arm"


def _copy_step(
    step: TaskPlanStep,
    *,
    step_id: str | None = None,
    motion_constraints: dict[str, Any] | None = None,
    assigned_arm: ArmAssignment | None = None,
    coordination: str | None = None,
    arm_assignment_reason: str | None = None,
) -> TaskPlanStep:
    return TaskPlanStep(
        goal=step.goal,
        target_object=step.target_object,
        effect_type=step.effect_type,
        primary_object=step.primary_object,
        source_object=step.source_object,
        destination_object=step.destination_object,
        tool_object=step.tool_object,
        protected_objects=list(step.protected_objects),
        constraints=step.constraints,
        motion_constraints=step.motion_constraints if motion_constraints is None else motion_constraints,
        assigned_arm=step.assigned_arm if assigned_arm is None else assigned_arm,
        coordination=step.coordination if coordination is None else coordination,  # type: ignore[arg-type]
        arm_assignment_reason=step.arm_assignment_reason if arm_assignment_reason is None else arm_assignment_reason,
        success_condition=step.success_condition,
        step_id=step.step_id if step_id is None else step_id,
    )


def _is_non_arm_object(obj: WorldObject) -> bool:
    return obj.has_role("linear_axis", "mobile_platform", "navigation_target", "vision_sensor")


def _explicit_arm_request(lower_instruction: str) -> ArmAssignment | None:
    if _mentions(lower_instruction, "左臂", "左机械臂", "left arm", "left_arm"):
        return "left"
    if _mentions(lower_instruction, "右臂", "右机械臂", "right arm", "right_arm"):
        return "right"
    return None


def _explicit_bimanual_request(lower_instruction: str) -> bool:
    return _mentions(
        lower_instruction,
        "双臂",
        "两臂",
        "左右臂",
        "左臂和右臂",
        "两个机械臂",
        "协同",
        "扶住",
        "交接",
        "both arms",
        "two arms",
        "two-arm",
        "bimanual",
        "handoff",
        "coordinated lift",
    )


def _step_requires_bimanual(step: TaskPlanStep) -> bool:
    text = " ".join([step.goal, *step.constraints]).lower()
    return _mentions(
        text,
        "requires bimanual",
        "bimanual",
        "two-arm",
        "both arms",
        "requires handoff",
        "handoff",
        "requires coordinated lift",
        "coordinated lift",
        "requires stabilization",
        "bimanual stabilization",
        "双臂",
        "两臂",
        "左右臂",
        "协同",
        "交接",
        "扶持",
        "扶住",
    )


def _metadata_arm_assignment(obj: WorldObject) -> ArmAssignment | None:
    for key in ["assigned_arm", "preferred_arm", "arm_side"]:
        value = obj.metadata.get(key)
        if value in {"left", "right", "both"}:
            return value
    return None


def _default_arm_assignment(robot_state: RobotState | None) -> ArmAssignment:
    if robot_state is not None:
        left_status = _arm_status(robot_state, "left")
        right_status = _arm_status(robot_state, "right")
        if right_status == "idle" and left_status != "idle":
            return "right"
        if left_status == "idle" and right_status != "idle":
            return "left"
        if right_status == "idle":
            return "right"
        if left_status == "idle":
            return "left"
    return "right"


def _arm_status(robot_state: RobotState, side: str) -> str | None:
    arm = robot_state.arms.get(side)
    if arm is None:
        return None
    if isinstance(arm, dict):
        status = arm.get("status")
    else:
        status = getattr(arm, "status", None)
    return str(status) if status is not None else None


def _arm_from_pose_y(pose: dict[str, Any], *, deadband_m: float = 0.06) -> ArmAssignment | None:
    try:
        y = float(pose.get("y", 0.0))
    except (TypeError, ValueError):
        return None
    if y > deadband_m:
        return "left"
    if y < -deadband_m:
        return "right"
    return None


def _destination_from_step(step: TaskPlanStep, world: list[WorldObject]) -> WorldObject | None:
    for constraint in step.constraints:
        if not isinstance(constraint, str) or "destination:" not in constraint:
            continue
        destination_name = constraint.split("destination:", 1)[1].strip()
        for item in world:
            if item.name == destination_name:
                return item
    return None


def _mentions(text: str, *needles: str) -> bool:
    return any(needle.lower() in text for needle in needles)


def _compound_segments(instruction: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", instruction.strip())
    if not normalized:
        return []
    parts = re.split(
        r"(?:[。；;]\s*|(?:^|\s)(?:then|next|finally)\s+|然后|接着|最后|先(?=(?:把|将|拿|用|对|清洗|拍照|倒|加液))|再(?=(?:把|将|拿|用|对|清洗|拍照|倒|加液)))",
        normalized,
        flags=re.IGNORECASE,
    )
    return [part.strip(" ，,：:") for part in parts if part.strip(" ，,：:")]


def _has_action_request(lower: str) -> bool:
    return _mentions(
        lower,
        "拍照",
        "capture",
        "image",
        "放",
        "转移",
        "移到",
        "移入",
        "move to",
        "transfer",
        "place",
        "put",
        "倒",
        "pour",
        "倾倒",
        "清洗",
        "clean",
        "加液",
        "分配",
        "dispense",
        "拧",
        "旋",
        "twist",
        "阀门",
        "valve",
        "插",
        "insert",
        "滑轨",
        "slide",
        "rail",
        "导航",
        "底盘",
        "navigate",
        "agv",
    )


def _is_negative_only_segment(lower: str) -> bool:
    return _mentions(lower, "不要", "别", "不触碰", "禁止", "do not", "don't", "avoid") and not _mentions(
        lower,
        "停止",
        "stop",
        "急停",
        "清洗",
        "clean",
        "拍照",
        "capture",
        "倒",
        "pour",
        "放",
        "put",
        "place",
        "转移",
        "transfer",
    )


def _is_stationary_constraint_for(lower: str, object_terms: set[str]) -> bool:
    for term in object_terms:
        term_lower = term.lower()
        if term_lower not in lower:
            continue
        for marker in ["不要移动", "不要动", "别移动", "别动", "不移动", "禁止移动", "do not move", "don't move"]:
            if marker in lower:
                return True
        if "keep" in lower and "stationary" in lower:
            return True
        if "remain" in lower and "stationary" in lower:
            return True
    return False


def _is_generic_fallback_step(step: TaskPlanStep) -> bool:
    return step.goal.startswith("execute requested manipulation for ")


def _segment_mentions_world_object(lower: str, world: list[WorldObject]) -> bool:
    return any(_object_mentioned(item, lower) for item in world)


def _enforce_stationary_system_defaults(task_plan: TaskPlan, instruction: str, world: list[WorldObject]) -> TaskPlan:
    lower = instruction.lower()
    allow_slide = _mentions(lower, "滑轨", "线性滑轨", "导轨", "slide", "rail")
    allow_nav = _mentions(lower, "导航", "底盘", "移动到", "去到", "navigate", "nav2", "go to", "agv")
    objects_by_name = {item.name: item for item in world}
    kept: list[TaskPlanStep] = []
    removed: list[str] = []
    for step in task_plan.steps:
        obj = objects_by_name.get(step.target_object)
        if obj is not None and obj.has_role("linear_axis") and not allow_slide:
            removed.append(step.target_object)
            continue
        if obj is not None and obj.has_role("mobile_platform", "navigation_target") and not allow_nav:
            removed.append(step.target_object)
            continue
        kept.append(step)
    if not removed:
        return task_plan
    notes = list(task_plan.safety_notes)
    notes.append("Removed unrequested slide/navigation steps; slide and AGV remain stationary by default.")
    return TaskPlan(intent=task_plan.intent, steps=kept, safety_notes=notes)


def _normalize_system_motion_constraints(task_plan: TaskPlan, instruction: str, world: list[WorldObject]) -> TaskPlan:
    lower = instruction.lower()
    objects_by_name = {item.name: item for item in world}
    changed = False
    normalized_steps: list[TaskPlanStep] = []
    for step in task_plan.steps:
        obj = objects_by_name.get(step.target_object)
        motion_constraints = dict(step.motion_constraints)
        if obj is not None and obj.has_role("linear_axis") and "slide_delta_mm" in motion_constraints and _slide_direction_is_explicit(lower):
            motion_constraints["slide_delta_mm"] = abs(float(motion_constraints["slide_delta_mm"])) * _slide_direction_multiplier(lower)
            changed = True
        if obj is not None and obj.has_role("mobile_platform"):
            base_constraints = _extract_base_relative_constraints(instruction)
            if base_constraints and any(key in motion_constraints for key in base_constraints):
                motion_constraints.update(base_constraints)
                changed = True
        normalized_steps.append(_copy_step(step, motion_constraints=motion_constraints))
    if not changed:
        return task_plan
    return TaskPlan(intent=task_plan.intent, steps=normalized_steps, safety_notes=task_plan.safety_notes)


_DISTANCE_RE = re.compile(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*(毫米|厘米|米|mm|cm|m|meters?|metres?)\b", re.IGNORECASE)
_NAV_COORD_RE = re.compile(r"\b(x|y|z|yaw|theta)\s*[=:： ]\s*([+-]?[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _extract_distance_m(text: str) -> float | None:
    for match in _DISTANCE_RE.finditer(text):
        value = float(match.group(1))
        unit = match.group(2).lower()
        if unit in {"毫米", "mm"}:
            return value / 1000.0
        if unit in {"厘米", "cm"}:
            return value / 100.0
        if unit in {"米", "m", "meter", "meters", "metre", "metres"}:
            return value
    return None


def _extract_distance_mm(text: str) -> float | None:
    distance_m = _extract_distance_m(text)
    if distance_m is None:
        return None
    return distance_m * 1000.0


def _slide_move_is_relative(text: str) -> bool:
    if _mentions(text, "绝对", "位置", "到", "到达", "absolute", "position"):
        return False
    return True


def _slide_direction_multiplier(text: str) -> float:
    if _mentions(text, "向后", "后退", "反向", "向下", "下降", "下滑", "back", "backward", "down", "lower", "negative"):
        return -1.0
    return 1.0


def _slide_direction_is_explicit(text: str) -> bool:
    return _mentions(
        text,
        "向后",
        "后退",
        "反向",
        "向下",
        "下降",
        "下滑",
        "向上",
        "上升",
        "上滑",
        "back",
        "backward",
        "down",
        "lower",
        "up",
        "raise",
        "positive",
        "negative",
    )


def _extract_nav_constraints(text: str) -> dict[str, Any]:
    constraints: dict[str, Any] = {}
    for key, value in _NAV_COORD_RE.findall(text):
        normalized = key.lower()
        if normalized == "theta":
            normalized = "yaw"
        if normalized in {"x", "y", "z"}:
            constraints[f"nav_{normalized}_m"] = float(value)
        elif normalized == "yaw":
            constraints["nav_yaw_rad"] = float(value)
    return constraints


def _extract_base_relative_constraints(text: str) -> dict[str, Any]:
    lower = text.lower()
    constraints: dict[str, Any] = {}
    distance_m = _extract_distance_m(text)
    if distance_m is not None:
        if _mentions(lower, "向后", "后退", "back", "backward"):
            constraints["base_delta_x_m"] = -distance_m
        elif _mentions(lower, "向左", "左移", "left"):
            constraints["base_delta_y_m"] = distance_m
        elif _mentions(lower, "向右", "右移", "right"):
            constraints["base_delta_y_m"] = -distance_m
        elif _mentions(lower, "向前", "前进", "forward", "ahead"):
            constraints["base_delta_x_m"] = distance_m
    yaw = _extract_base_yaw_rad(text)
    if yaw is not None:
        constraints["base_delta_yaw_rad"] = yaw
    if constraints:
        constraints.setdefault("base_delta_x_m", 0.0)
        constraints.setdefault("base_delta_y_m", 0.0)
        constraints.setdefault("base_delta_yaw_rad", 0.0)
    return constraints


_ANGLE_RE = re.compile(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*(度|deg|degree|degrees|rad|radian|radians)\b", re.IGNORECASE)


def _extract_base_yaw_rad(text: str) -> float | None:
    lower = text.lower()
    if not _mentions(lower, "旋转", "转向", "左转", "右转", "rotate", "turn", "yaw"):
        return None
    match = _ANGLE_RE.search(text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit in {"度", "deg", "degree", "degrees"}:
        value = value * 3.141592653589793 / 180.0
    if _mentions(lower, "右转", "向右转", "turn right", "right"):
        value = -abs(value)
    elif _mentions(lower, "左转", "向左转", "turn left", "left"):
        value = abs(value)
    return value


def _source_object_for_transfer(instruction: str, world: list[WorldObject], *, exclude: set[str] | None = None) -> WorldObject | None:
    lower = instruction.lower()
    excluded = exclude or set()
    candidates = [item for item in world if item.name not in excluded and item.has_role("movable")]
    for marker in ["放到", "放入", "放进", "转移到", "移到", "移入", "onto", "into", " to "]:
        marker_text = marker.strip()
        if marker_text not in lower:
            continue
        prefix = lower.split(marker_text, 1)[0]
        for source_marker in ["把", "将", "move", "transfer"]:
            if source_marker in prefix:
                prefix = prefix.split(source_marker, 1)[1]
                break
        if source := _best_mentioned_object(candidates, prefix):
            return source
    return None


def _source_object_for_pour(instruction: str, world: list[WorldObject], *, exclude: set[str] | None = None) -> WorldObject | None:
    lower = instruction.lower()
    excluded = exclude or set()
    candidates = [
        item
        for item in world
        if item.name not in excluded
        and item.has_role("liquid_source", "liquid_container")
        and not item.has_role("dump_target", "waste_container")
    ]
    for marker in ["向", "给", " into ", " to ", "入", "到", "进", "至"]:
        if marker.strip() not in lower:
            continue
        prefix = lower.rsplit(marker.strip(), 1)[0]
        for source_marker in ["pour from", "pour", "from", "从", "把", "将"]:
            if source_marker in prefix:
                prefix = prefix.split(source_marker, 1)[1]
                break
        if source := _best_mentioned_object(candidates, prefix):
            return source
    for marker in ["倒入", "倒到", "倒进", "pour into", "pour to"]:
        if marker not in lower:
            continue
        prefix = lower.split(marker, 1)[0]
        if source := _best_mentioned_object(candidates, prefix):
            return source
    for marker in ["把", "将"]:
        if marker in lower:
            suffix = lower.split(marker, 1)[1]
            if source := _best_mentioned_object(candidates, suffix):
                return source
    return None


def _select_clean_target(instruction: str, world: list[WorldObject], *, exclude: set[str] | None = None) -> WorldObject | None:
    lower = instruction.lower()
    excluded = exclude or set()
    best: WorldObject | None = None
    best_score = 0
    for item in world:
        if item.name in excluded:
            continue
        if item.has_role("cleaning_solution", "dump_target", "waste_container"):
            continue
        if not item.has_role("reaction_vessel", "liquid_container"):
            continue
        score = _object_mention_score(item, lower)
        if score > best_score:
            best = item
            best_score = score
    if best is not None:
        return best
    for item in world:
        if item.name in excluded:
            continue
        if item.has_role("reaction_vessel"):
            return item
    for item in world:
        if item.name in excluded:
            continue
        if item.has_role("liquid_container") and not item.has_role("cleaning_solution", "dump_target", "waste_container"):
            return item
    return None


def _target_object_after_marker(
    instruction: str,
    world: list[WorldObject],
    *,
    markers: list[str],
    exclude: set[str],
) -> WorldObject | None:
    lower = instruction.lower()
    for marker in markers:
        if marker not in lower:
            continue
        suffix = lower.rsplit(marker, 1)[1]
        best: WorldObject | None = None
        best_score = 0
        for item in world:
            if item.name in exclude:
                continue
            score = _object_mention_score(item, suffix)
            if score > best_score:
                best = item
                best_score = score
        if best is not None:
            return best
    return None


def _object_mentioned(item: WorldObject, text: str, *, role_scope: set[str] | None = None) -> bool:
    return _object_mention_score(item, text, role_scope=role_scope) > 0


def _best_mentioned_object(candidates: list[WorldObject], text: str) -> WorldObject | None:
    best: WorldObject | None = None
    best_score = 0
    for item in candidates:
        score = _object_mention_score(item, text)
        if score > best_score:
            best = item
            best_score = score
    return best


def _negative_object_names(lower: str, world: list[WorldObject]) -> set[str]:
    names: set[str] = set()
    for item in world:
        if _has_negative_object_mention(item, lower):
            names.add(item.name)
    return names


def _has_negative_object_mention(item: WorldObject, lower: str) -> bool:
    for hint in _negative_object_hints(item):
        escaped = re.escape(hint)
        if re.search(rf"(不要|别|禁止|不允许|avoid|do not|don't)[^。；;，,]*{escaped}", lower):
            return True
    return False


def _negative_object_hints(item: WorldObject) -> set[str]:
    hints = {item.name.lower()}
    aliases = item.metadata.get("aliases")
    if isinstance(aliases, list):
        hints.update(str(alias).lower() for alias in aliases if len(str(alias).strip()) >= 4)
    return hints


def _object_mention_score(item: WorldObject, text: str, *, role_scope: set[str] | None = None) -> int:
    lower = text.lower()
    score = 0
    if item.name.lower() in lower:
        score = max(score, 1000 + len(item.name))
    for hint in _metadata_text_hints(item):
        if hint in lower:
            score = max(score, 800 + len(hint))
    hints = _OBJECT_TEXT_HINTS.get(item.name, set())
    for hint in hints:
        if hint in lower:
            score = max(score, 600 + len(hint))
    for role in (role_scope or set()):
        if role not in item.roles:
            continue
        for hint in _ROLE_TEXT_HINTS.get(role, set()):
            if hint in lower:
                score = max(score, 100 + len(hint))
    return score


def _metadata_text_hints(item: WorldObject) -> set[str]:
    hints: set[str] = set()
    aliases = item.metadata.get("aliases")
    if isinstance(aliases, list):
        hints.update(str(alias).lower() for alias in aliases if str(alias).strip())
    for key in ["label", "description"]:
        value = item.metadata.get(key)
        if isinstance(value, str) and value.strip():
            hints.add(value.lower())
    return hints


def _is_system_motion_object(obj: WorldObject) -> bool:
    return obj.has_role("linear_axis", "mobile_platform", "navigation_target")


def _normalized_step_id(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _default_step_id(index: int) -> str:
    return f"step_{index + 1:03d}"


def _semantic_world_view(world: list[WorldObject]) -> list[dict[str, Any]]:
    return [
        {
            "name": item.name,
            "pose": item.pose,
            "roles": item.roles,
            "confidence": item.confidence,
            "frame_id": item.frame_id,
            "metadata": _semantic_metadata(item.metadata),
        }
        for item in world
    ]


def _semantic_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    semantic: dict[str, Any] = {}
    for key in [
        "aliases",
        "label",
        "description",
        "object_frame",
        "bbox_2d",
        "bbox_3d_size",
        "pose_point_count",
        "operation_parameters",
        "preferred_arm",
    ]:
        if key in metadata:
            semantic[key] = metadata[key]
    return semantic


_OBJECT_TEXT_HINTS = {
    "camera": {"camera", "相机", "视觉系统", "拍照"},
    "linear_slide": {"slide", "rail", "滑轨", "线性滑轨", "导轨"},
    "mobile_base": {"base", "agv", "底盘", "移动底盘", "导航"},
}

_ROLE_TEXT_HINTS = {
    "surface": {"surface", "桌面", "台面"},
    "place_target": {"target", "目标", "放到", "放入"},
    "insert_target": {"insert target", "插入目标"},
    "reaction_vessel": {"reaction vessel", "反应瓶"},
    "liquid_container": {"container", "bottle", "cup", "瓶", "杯"},
    "liquid_source": {"source", "试剂", "液体", "清洗液"},
    "cleaning_solution": {"cleaning solution", "清洗液", "等离子水"},
    "dump_target": {"waste", "废液", "倒掉"},
    "waste_container": {"waste", "废液", "废液桶"},
    "screen_target": {"screen", "屏幕", "按钮"},
    "linear_axis": {"slide", "rail", "滑轨", "导轨"},
    "mobile_platform": {"base", "agv", "底盘"},
    "navigation_target": {"navigate", "导航", "目标点"},
}
