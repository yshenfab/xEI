from __future__ import annotations

from pathlib import Path
import inspect
from typing import Any, Callable, Sequence, Union

from open.config import AgentConfig
from core.data_recorder import EpisodeRecorder, EpisodeRecorderConfig
from core.llm import DeepSeekClient
from core.memory import AgentMemory
from core.execution.executor_factory import build_motion_executor_router
from core.execution.config_values import config_bool
from core.execution.scene_origin import SceneOriginPreparationError, SceneOriginPreparer
from core.execution.state_monitor import StateMonitor
from core.runtime.embodied_skill_runtime import EmbodiedSkillRuntime, SkillRuntimeError
from core.runtime.safety import RuntimeSafetyGate, RuntimeSafetyLimits
from core.perception.world_grounding.schemas import RGBDFrame
from core.perception.grounder import WorldGrounder
from core.planning.plan_preview import render_planning_issue, render_skill_plan_preview
from core.planning.planner import Planner
from open.types import ExecutionResult, RobotState, SkillPlan, WorldObject


PlanConfirmationCallback = Callable[[str], Union[bool, str, None]]
MAX_USER_FEEDBACK_REPLANS = 2


class RobotAgent:
    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        world_grounder: WorldGrounder | None = None,
        state_monitor: StateMonitor | None = None,
        runtime: EmbodiedSkillRuntime | None = None,
        rgbd_frame_provider: Callable[[], RGBDFrame | None] | None = None,
        data_recorder: EpisodeRecorder | None = None,
        memory: AgentMemory | None = None,
        scene_origin_preparer: SceneOriginPreparer | None = None,
    ):
        self.config = config or AgentConfig.from_env()
        self.llm = DeepSeekClient(
            api_key=self.config.deepseek_api_key,
            base_url=self.config.deepseek_base_url,
            model=self.config.deepseek_model,
            timeout_s=self.config.request_timeout_s,
        )
        self.world_grounder = world_grounder or WorldGrounder.from_config(
            self.config,
            frame_provider=rgbd_frame_provider,
        )
        self.state_monitor = state_monitor or StateMonitor()
        executor = build_motion_executor_router(self.config, dry_run=self.config.dry_run)
        self.scene_origin_preparer = scene_origin_preparer or SceneOriginPreparer.from_config(
            executor,
            self.config.ros2_config.get("scene_origin", {}),
        )
        self.runtime = runtime or EmbodiedSkillRuntime(
            executor,
            safety_gate=RuntimeSafetyGate(RuntimeSafetyLimits.from_config(self.config.safety_limits)),
            skill_action_bindings=self.config.skill_action_bindings,
        )
        self.data_recorder = data_recorder or _recorder_from_config(self.config)
        self.rgbd_frame_provider = rgbd_frame_provider
        self.memory = memory or AgentMemory()
        self.planner = Planner(
            self.llm,
            self.config.project_root,
            skill_bank=self.config.skill_bank or None,
            recipe_bank=self.config.recipe_bank or None,
        )

    def run(
        self,
        instruction: str,
        *,
        confirmation_callback: PlanConfirmationCallback | None = None,
        max_user_feedback_replans: int = MAX_USER_FEEDBACK_REPLANS,
    ) -> ExecutionResult:
        pre_grounding: list[dict] = []
        try:
            pre_grounding = self.scene_origin_preparer.prepare()
        except SceneOriginPreparationError as exc:
            pre_grounding = exc.records
            robot_state = self._safe_current_state()
            result = ExecutionResult(
                ok=False,
                message=str(exc),
                pre_grounding=pre_grounding,
                world=[],
            )
            self._record(instruction, result, [], robot_state)
            return result
        except Exception as exc:
            robot_state = self._safe_current_state()
            result = ExecutionResult(
                ok=False,
                message=f"Scene origin preparation failed: {exc}",
                pre_grounding=pre_grounding,
                world=[],
            )
            self._record(instruction, result, [], robot_state)
            return result

        robot_state = self.state_monitor.current_state()
        try:
            world = _planning_world(self.world_grounder)
        except Exception as exc:
            result = ExecutionResult(
                ok=False,
                message=f"World grounding failed: {exc}",
                pre_grounding=pre_grounding,
                world=[],
            )
            self._record(instruction, result, [], robot_state)
            return result
        plan_result = self._plan_with_user_confirmation(
            instruction,
            world,
            robot_state,
            pre_grounding=pre_grounding,
            confirmation_callback=confirmation_callback,
            max_user_feedback_replans=max_user_feedback_replans,
        )
        if isinstance(plan_result, ExecutionResult):
            self._record(instruction, plan_result, world, robot_state)
            return plan_result
        plan, plan_preview, user_feedback = plan_result

        try:
            executed = self.runtime.execute(
                plan,
                world,
                world_provider=lambda target_queries=None: _ground_with_planner_queries(
                    self.world_grounder, target_queries
                ),
                robot_state_provider=self.state_monitor.current_state,
            )
        except SkillRuntimeError as exc:
            result = ExecutionResult(
                ok=False,
                message=str(exc),
                pre_grounding=pre_grounding,
                executed=exc.executed,
                world=[item.to_dict() for item in world],
                final_world=self.runtime.state.final_world,
                plan=plan.to_dict(),
                plan_preview=plan_preview,
                user_feedback=user_feedback,
                runtime_state=self.runtime.state.to_dict(),
            )
            self._record(instruction, result, world, robot_state)
            return result
        except Exception as exc:
            result = ExecutionResult(
                ok=False,
                message=str(exc),
                pre_grounding=pre_grounding,
                executed=[],
                world=[item.to_dict() for item in world],
                final_world=self.runtime.state.final_world,
                plan=plan.to_dict(),
                plan_preview=plan_preview,
                user_feedback=user_feedback,
                runtime_state=self.runtime.state.to_dict(),
            )
            self._record(instruction, result, world, robot_state)
            return result

        result = ExecutionResult(
            ok=True,
            message="Task executed successfully." if self.config.dry_run else "Task sent to robot executor.",
            pre_grounding=pre_grounding,
            executed=executed,
            world=[item.to_dict() for item in world],
            final_world=self.runtime.state.final_world,
            plan=plan.to_dict(),
            plan_preview=plan_preview,
            user_feedback=user_feedback,
            runtime_state=self.runtime.state.to_dict(),
        )
        self._record(instruction, result, world, robot_state)
        return result
    def _plan_with_user_confirmation(
        self,
        instruction: str,
        world: list[WorldObject],
        robot_state: RobotState,
        *,
        pre_grounding: list[dict],
        confirmation_callback: PlanConfirmationCallback | None,
        max_user_feedback_replans: int,
    ) -> tuple[SkillPlan, str | None, list[dict[str, Any]]] | ExecutionResult:
        user_feedback: list[dict[str, Any]] = []
        feedback_attempts = 0
        while True:
            memory_context = _memory_context_with_user_feedback(self.memory.to_context(), user_feedback)
            plan = self.planner.plan(
                instruction,
                world,
                robot_state,
                memory_context=memory_context,
            )
            if plan.unmapped_requests:
                message = _planner_coverage_failure_message(plan.unmapped_requests)
                issue_text = render_planning_issue(message, plan.unmapped_requests)
                feedback = _request_user_feedback(
                    confirmation_callback,
                    issue_text,
                    allow_confirmation=False,
                )
                if feedback:
                    user_feedback.append(_feedback_event("planner_issue", feedback, issue_text, plan))
                if feedback and feedback_attempts < max_user_feedback_replans:
                    feedback_attempts += 1
                    continue
                return ExecutionResult(
                    ok=False,
                    message=message,
                    pre_grounding=pre_grounding,
                    world=[item.to_dict() for item in world],
                    plan=plan.to_dict(),
                    plan_preview=issue_text,
                    needs_confirmation=bool(confirmation_callback and not feedback),
                    user_feedback=user_feedback,
                )
            if not plan.calls:
                message = "No executable plan was produced."
                feedback = _request_user_feedback(
                    confirmation_callback,
                    message,
                    allow_confirmation=False,
                )
                if feedback:
                    user_feedback.append(_feedback_event("empty_plan", feedback, message, plan))
                if feedback and feedback_attempts < max_user_feedback_replans:
                    feedback_attempts += 1
                    continue
                return ExecutionResult(
                    ok=False,
                    message=message,
                    pre_grounding=pre_grounding,
                    world=[item.to_dict() for item in world],
                    plan=plan.to_dict(),
                    plan_preview=message,
                    needs_confirmation=bool(confirmation_callback and not feedback),
                    user_feedback=user_feedback,
                )

            precheck_feedback = self.runtime.precheck(plan, world, robot_state=robot_state)
            if precheck_feedback is not None:
                message = _runtime_precheck_failure_message(precheck_feedback)
                issue_text = render_planning_issue(
                    message,
                    [_runtime_feedback_as_planning_issue(precheck_feedback)],
                )
                feedback = _request_user_feedback(
                    confirmation_callback,
                    issue_text,
                    allow_confirmation=False,
                )
                if feedback:
                    user_feedback.append(_feedback_event("runtime_precheck", feedback, issue_text, plan))
                if feedback and feedback_attempts < max_user_feedback_replans:
                    feedback_attempts += 1
                    continue
                return ExecutionResult(
                    ok=False,
                    message=message,
                    pre_grounding=pre_grounding,
                    world=[item.to_dict() for item in world],
                    plan=plan.to_dict(),
                    plan_preview=issue_text,
                    needs_confirmation=bool(confirmation_callback and not feedback),
                    user_feedback=user_feedback,
                    runtime_state={"status": "failed", "feedback": [precheck_feedback.to_dict()]},
                )

            preview = render_skill_plan_preview(
                plan,
                world,
                instruction=instruction,
                skill_preview_templates=self.config.skill_preview_templates,
            )
            confirmation = _request_user_feedback(
                confirmation_callback,
                preview,
                allow_confirmation=True,
            )
            if confirmation is True or confirmation_callback is None:
                return plan, preview, user_feedback
            if isinstance(confirmation, str):
                user_feedback.append(_feedback_event("plan_rejected", confirmation, preview, plan))
            if isinstance(confirmation, str) and feedback_attempts < max_user_feedback_replans:
                feedback_attempts += 1
                continue
            return ExecutionResult(
                ok=False,
                message="Plan was not confirmed by the user.",
                pre_grounding=pre_grounding,
                world=[item.to_dict() for item in world],
                plan=plan.to_dict(),
                plan_preview=preview,
                needs_confirmation=True,
                user_feedback=user_feedback,
            )

    def _record(self, instruction, result, world, robot_state) -> None:
        path = self.data_recorder.record(
            instruction=instruction,
            result=result,
            world=world,
            robot_state=robot_state,
            runtime_state=result.runtime_state,
            rgbd_frame=self._latest_rgbd_frame(),
        )
        if path is not None:
            result.data_log_path = str(path)
        self.memory.add_result(instruction, result)

    def _latest_rgbd_frame(self) -> RGBDFrame | None:
        if self.rgbd_frame_provider is None:
            return None
        try:
            return self.rgbd_frame_provider()
        except Exception:
            return None

    def _safe_current_state(self) -> RobotState:
        try:
            return self.state_monitor.current_state()
        except Exception:
            return RobotState()


def _ground_with_planner_queries(
    grounder: WorldGrounder, target_queries: Sequence[str] | None
) -> list[WorldObject]:
    method = grounder.ground
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return method(target_queries=target_queries)
    accepts_queries = "target_queries" in signature.parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    return method(target_queries=target_queries) if accepts_queries else method()


def _planning_world(grounder: WorldGrounder) -> list[WorldObject]:
    """Give Planner the registry catalog and defer camera grounding until execution."""

    planning_catalog = getattr(grounder, "planning_catalog", None)
    if callable(planning_catalog):
        return planning_catalog()
    return grounder.ground()


def _recorder_from_config(config: AgentConfig) -> EpisodeRecorder:
    episodes = config.data_logging.get("episodes", {})
    log_dir = Path(str(episodes.get("log_dir", "logs/episodes")))
    if not log_dir.is_absolute():
        log_dir = config.project_root / log_dir
    return EpisodeRecorder(
        EpisodeRecorderConfig(
            enabled=config_bool(episodes.get("enabled", False), "episodes.enabled"),
            log_dir=log_dir,
            include_rgbd_refs=config_bool(
                episodes.get("include_rgbd_refs", True),
                "episodes.include_rgbd_refs",
            ),
        )
    )


def _planner_coverage_failure_message(unmapped_requests: list[dict]) -> str:
    reason = _first_unmapped_reason(unmapped_requests)
    if reason.startswith("LLM planner failed validation:"):
        return f"Planner output validation failed: {reason.removeprefix('LLM planner failed validation:').strip()}"
    if reason.startswith("LLM planner unavailable:"):
        return reason
    if reason.startswith("LLM planner call failed:"):
        return reason
    count = len(unmapped_requests)
    noun = "request" if count == 1 else "requests"
    return f"System capability is insufficient to complete {count} {noun}."


def _first_unmapped_reason(unmapped_requests: list[dict]) -> str:
    if not unmapped_requests:
        return ""
    reason = unmapped_requests[0].get("reason", "")
    return reason if isinstance(reason, str) else ""


def _runtime_precheck_failure_message(feedback) -> str:
    return f"System capability is insufficient before execution: {feedback.message}"


def _runtime_feedback_as_planning_issue(feedback) -> dict[str, Any]:
    skill_call = feedback.skill_call if isinstance(feedback.skill_call, dict) else {}
    target = skill_call.get("target")
    candidate_objects = []
    if isinstance(target, str) and target:
        candidate_objects.append(target)
    details = feedback.details if isinstance(feedback.details, dict) else {}
    for key in ["missing_objects", "held_objects"]:
        values = details.get(key, [])
        if isinstance(values, list):
            candidate_objects.extend(str(item) for item in values if isinstance(item, str) and item)
    return {
        "request": f"prepare {skill_call.get('skill', 'planned skill')}",
        "reason": feedback.message,
        "required_capability": feedback.stage,
        "candidate_objects": sorted(set(candidate_objects)),
    }


def _request_user_feedback(
    confirmation_callback: PlanConfirmationCallback | None,
    prompt_text: str,
    *,
    allow_confirmation: bool,
) -> bool | str | None:
    if confirmation_callback is None:
        return True if allow_confirmation else None
    response = confirmation_callback(prompt_text)
    if isinstance(response, bool):
        return response if allow_confirmation and response else None
    if response is None:
        return None
    text = str(response).strip()
    if not text:
        return None
    if _is_confirmation_text(text):
        return True if allow_confirmation else None
    return text


def _is_confirmation_text(text: str) -> bool:
    normalized = text.strip().lower()
    return normalized in {
        "y",
        "yes",
        "ok",
        "okay",
        "confirm",
        "confirmed",
        "execute",
        "go",
        "确认",
        "确认执行",
        "执行",
        "可以",
        "没问题",
        "无误",
        "对",
        "好",
    }


def _memory_context_with_user_feedback(
    memory_context: dict[str, Any],
    user_feedback: list[dict[str, Any]],
) -> dict[str, Any]:
    if not user_feedback:
        return memory_context
    context = dict(memory_context)
    context["user_plan_feedback"] = list(user_feedback)
    return context


def _feedback_event(kind: str, feedback: str, prompt_text: str, plan: SkillPlan) -> dict[str, Any]:
    return {
        "kind": kind,
        "feedback": feedback,
        "shown_to_user": prompt_text,
        "plan": plan.to_dict(),
    }
