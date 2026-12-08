from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from open.config import AgentConfig, config_path, load_config_file, normalize_development_profile


SKILL_BANK_FIELDS = {
    "bank_schema_version",
    "description",
    "update_policy",
    "contract_model",
    "cross_scene_skills",
    "domain_skill_banks",
}
SKILL_CONTRACT_FIELDS = {
    "description",
    "owner",
    "target",
    "args",
    "preconditions",
    "unsupported_requests",
    "internal_process",
}
ROLE_REQUIREMENT_FIELDS = {"optional", "any_world_object", "roles_any", "roles_all", "roles_none"}
ARG_ROLE_REQUIREMENT_FIELDS = {"any_world_object", "roles_any", "roles_all", "roles_none"}
ARG_SPEC_FIELDS = {"type", "required", "values", *ARG_ROLE_REQUIREMENT_FIELDS}
ARG_TYPES = {"object", "number", "string", "boolean", "enum"}
SKILL_OWNERS = {"arm", "camera", "linear_slide", "mobile_base", "external_device", "external_service"}
PRECONDITION_FIELDS = {"type", "arg"}
PRECONDITION_TYPES = {"robot_holding"}
RECIPE_BANK_FIELDS = {"bank_schema_version", "description", "recipes"}
RECIPE_FIELDS = {"description", "parameters", "steps", "unsupported_requests"}
RECIPE_STEP_FIELDS = {"owner", "target", "skill", "args"}
RECIPE_PARAMETER_FIELDS = ARG_SPEC_FIELDS
PLACEHOLDER_ANYWHERE_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class ProfileCheck:
    name: str
    status: str
    message: str
    user_action: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def fail(self) -> bool:
        return self.status == "fail"

    def to_dict(self) -> dict[str, Any]:
        data = {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }
        if self.user_action:
            data["user_action"] = self.user_action
        return data


@dataclass
class ProfileReport:
    profile: str
    checks: list[ProfileCheck] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(check.fail for check in self.checks)

    def add(
        self,
        name: str,
        status: str,
        message: str,
        *,
        user_action: str | None = None,
        **details: Any,
    ) -> None:
        self.checks.append(
            ProfileCheck(
                name=name,
                status=status,
                message=message,
                user_action=user_action,
                details=details,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "profile": self.profile,
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
        }
        if self.summary:
            data["summary"] = self.summary
        return data


@dataclass
class CombinedProfileReport:
    reports: list[ProfileReport]

    @property
    def ok(self) -> bool:
        return all(report.ok for report in self.reports)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "profiles": [report.to_dict() for report in self.reports],
        }


class UsageProfileChecker:
    def __init__(self, config: AgentConfig):
        self.config = config
        self.profile_path = _configured_profile_path(
            config.project_root,
            "ROBOT_AGENT_USAGE_PROFILE",
            "usage_profile.yaml",
        )
        self.profile = normalize_development_profile(load_config_file(self.profile_path))
        self.skill_names = _skill_names(config.skill_bank)
        self.action_binding_names = set(config.skill_action_bindings)

    def run(self) -> ProfileReport:
        report = ProfileReport(profile="usage", summary=self.summary())
        self._check_shape(report)
        self._check_objects(report)
        return report

    def summary(self) -> dict[str, Any]:
        objects = self._usage_objects()
        role_counts: dict[str, int] = {}
        skill_counts: dict[str, int] = {}
        for item in objects:
            for role in _string_list(item.get("roles")):
                role_counts[role] = role_counts.get(role, 0) + 1
            for skill in _string_list(item.get("skills")):
                skill_counts[skill] = skill_counts.get(skill, 0) + 1
        graspable = [
            str(item["name"])
            for item in objects
            if "movable" in set(_string_list(item.get("roles")))
        ]
        place_targets = [
            str(item["name"])
            for item in objects
            if {"place_target", "surface", "dump_target"} & set(_string_list(item.get("roles")))
        ]
        return {
            "object_count": len(objects),
            "objects": [str(item["name"]) for item in objects],
            "graspable_objects": graspable,
            "place_targets": place_targets,
            "roles": dict(sorted(role_counts.items())),
            "skills": dict(sorted(skill_counts.items())),
        }

    def _usage_objects(self) -> list[dict[str, Any]]:
        object_registry = self.profile.get("object_registry", {})
        objects = object_registry.get("objects") if isinstance(object_registry, dict) else []
        if not isinstance(objects, list):
            return []
        return [item for item in objects if isinstance(item, dict) and str(item.get("name", "")).strip()]

    def _check_shape(self, report: ProfileReport) -> None:
        if not self.profile:
            report.add(
                "usage_profile",
                "fail",
                "usage profile is missing or empty",
                user_action="Create usage_profile.yaml with object_registry.objects.",
                path=str(self.profile_path),
            )
            return
        if self.profile.get("profile_type") != "scene_usage":
            report.add(
                "usage_profile",
                "warn",
                "usage profile_type is not scene_usage",
                user_action="Set profile_type to scene_usage for clarity.",
                profile_type=self.profile.get("profile_type"),
            )
        unsupported = sorted(
            set(self.profile)
            & {
                "ros2_config",
                "hardware_io",
                "safety_limits",
                "foundationpose",
                "data_logging",
                "calibration",
                "capabilities",
            }
        )
        if unsupported:
            report.add(
                "usage_scope",
                "fail",
                "usage profile contains non-usage configuration sections",
                user_action="Move these sections to their dedicated config files.",
                unsupported_sections=unsupported,
            )
            return
        report.add("usage_scope", "ok", "usage profile only contains scene/object usage sections")

    def _check_objects(self, report: ProfileReport) -> None:
        object_registry = self.profile.get("object_registry", {})
        objects = object_registry.get("objects") if isinstance(object_registry, dict) else None
        if not isinstance(objects, list) or not objects:
            report.add(
                "usage_objects",
                "fail",
                "usage profile has no object_registry.objects entries",
                user_action="Add at least one object prior with name, roles, and optional mesh paths.",
            )
            return
        names: list[str] = []
        duplicate_names: list[str] = []
        invalid_objects: list[str] = []
        unknown_skills: dict[str, list[str]] = {}
        missing_action_bindings: dict[str, list[str]] = {}
        missing_roles: list[str] = []
        missing_models: dict[str, list[str]] = {}
        removed_metadata_fields: dict[str, list[str]] = {}
        for index, item in enumerate(objects):
            if not isinstance(item, dict):
                invalid_objects.append(f"index_{index}")
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                invalid_objects.append(f"index_{index}")
                continue
            if name in names:
                duplicate_names.append(name)
            names.append(name)
            skills = _string_list(item.get("skills"))
            roles = _string_list(item.get("roles"))
            if not roles:
                missing_roles.append(name)
            unknown = sorted(set(skills) - self.skill_names)
            if unknown:
                unknown_skills[name] = unknown
            unbound = sorted(set(skills) - self.action_binding_names)
            if unbound:
                missing_action_bindings[name] = unbound
            metadata = item.get("metadata")
            if isinstance(metadata, dict):
                removed = sorted({"aliases", "label"} & set(metadata))
                if removed:
                    removed_metadata_fields[name] = removed
            missing = [
                key
                for key in ["mesh_path", "point_cloud_path"]
                if item.get(key) and not _project_file_exists(self.config.project_root, str(item[key]))
            ]
            if missing:
                missing_models[name] = missing
        if invalid_objects:
            report.add(
                "usage_objects",
                "fail",
                "some object entries are invalid",
                user_action="Each object must be a JSON object with a non-empty name.",
                invalid_objects=invalid_objects,
            )
            return
        if duplicate_names:
            report.add(
                "usage_objects",
                "fail",
                "object names must be unique",
                user_action="Rename or merge duplicate object entries.",
                duplicate_names=sorted(set(duplicate_names)),
            )
            return
        if removed_metadata_fields:
            report.add(
                "usage_metadata",
                "fail",
                "some object metadata fields are no longer supported",
                user_action="Remove metadata.label and metadata.aliases; use the object name and optional metadata.description instead.",
                removed_metadata_fields=removed_metadata_fields,
            )
            return
        if unknown_skills:
            report.add(
                "usage_skills",
                "fail",
                "some object skills are not registered in the skill bank",
                user_action="Add the skill to development_profile.yaml.skills or remove it from the object prior.",
                unknown_skills=unknown_skills,
            )
            return
        if missing_action_bindings:
            report.add(
                "usage_skill_action_bindings",
                "fail",
                "some object skills do not have action bindings",
                user_action="Set skills.<skill>.execution.action_template or remove the skills from the object prior.",
                missing_action_bindings=missing_action_bindings,
            )
            return
        if missing_roles:
            report.add(
                "usage_roles",
                "warn",
                "some objects have no roles",
                user_action="Add roles so planners can reason about object purpose.",
                objects=missing_roles,
            )
        if missing_models:
            report.add(
                "usage_models",
                "warn",
                "some referenced mesh or point-cloud paths do not exist locally",
                user_action="Add model files before strict real-scene perception, or update the paths.",
                missing_models=missing_models,
            )
        report.add("usage_objects", "ok", "usage object priors are structurally valid", object_count=len(objects))


class DevelopmentProfileChecker:
    def __init__(self, config: AgentConfig):
        self.config = config
        self.profile_path = _configured_profile_path(
            config.project_root,
            "ROBOT_AGENT_DEVELOPMENT_PROFILE",
            "development_profile.yaml",
        )
        self.profile = load_config_file(self.profile_path)
        raw_skill_bank = self.profile.get("skill_bank")
        self.skill_bank = raw_skill_bank if isinstance(raw_skill_bank, dict) else config.skill_bank
        raw_recipe_bank = self.profile.get("recipe_bank")
        self.recipe_bank = raw_recipe_bank if isinstance(raw_recipe_bank, dict) else config.recipe_bank
        self.skill_names = _skill_names(self.skill_bank)

    def run(self) -> ProfileReport:
        report = ProfileReport(profile="development")
        self._check_shape(report)
        self._check_skill_bank(report)
        self._check_recipe_bank(report)
        self._check_capabilities(report)
        self._check_skill_extensions(report)
        self._check_unified_skill_args(report)
        return report

    def _check_shape(self, report: ProfileReport) -> None:
        if not self.profile:
            report.add(
                "development_profile",
                "fail",
                "development profile is missing or empty",
                user_action="Create development_profile.yaml or disable it explicitly.",
                path=str(self.profile_path),
            )
            return
        if self.profile.get("profile_type") != "system_development":
            report.add(
                "development_profile",
                "warn",
                "development profile_type is not system_development",
                user_action="Set profile_type to system_development for clarity.",
                profile_type=self.profile.get("profile_type"),
            )
        if not isinstance(self.profile.get("capabilities"), dict):
            report.add(
                "development_capabilities",
                "fail",
                "development profile has no capabilities section",
                user_action="Add capabilities with planner, runtime, and executor settings.",
            )
            return
        if not isinstance(self.profile.get("skills"), dict) and not isinstance(self.profile.get("skill_bank"), dict):
            report.add(
                "development_skill_bank",
                "fail",
                "development profile has no skills or skill_bank section",
                user_action="Move planner-facing skills into development_profile.yaml.skills.",
            )
            return
        report.add("development_profile", "ok", "development profile is present")

    def _check_skill_bank(self, report: ProfileReport) -> None:
        if not isinstance(self.skill_bank, dict) or not self.skill_bank:
            return
        try:
            validate_skill_bank(self.skill_bank)
        except ValueError as exc:
            report.add(
                "development_skill_bank",
                "fail",
                f"skill_bank is invalid: {exc}",
                user_action="Fix development_profile.yaml.skill_bank.",
            )
            return
        report.add(
            "development_skill_bank",
            "ok",
            "development skill bank is structurally valid",
            skill_count=len(skill_bank_contracts(self.skill_bank)),
        )

    def _check_recipe_bank(self, report: ProfileReport) -> None:
        if not isinstance(self.recipe_bank, dict) or not self.recipe_bank:
            return
        try:
            validate_recipe_bank(self.recipe_bank, self.skill_bank)
        except ValueError as exc:
            report.add(
                "development_recipe_bank",
                "fail",
                f"recipe_bank is invalid: {exc}",
                user_action="Fix development_profile.yaml.recipe_bank.",
            )
            return
        recipes = self.recipe_bank.get("recipes", {})
        recipe_count = len(recipes) if isinstance(recipes, dict) else 0
        report.add(
            "development_recipe_bank",
            "ok",
            "development recipe bank is structurally valid",
            recipe_count=recipe_count,
        )

    def _check_capabilities(self, report: ProfileReport) -> None:
        capabilities = self.profile.get("capabilities", {})
        if not isinstance(capabilities, dict):
            return
        unknown_sections = sorted(set(capabilities) - _KNOWN_CAPABILITY_SECTIONS)
        if unknown_sections:
            report.add(
                "development_sections",
                "warn",
                "some capability sections are not recognized by the checker",
                user_action="Confirm these sections are handled by code.",
                unknown_sections=unknown_sections,
            )
        operation = capabilities.get("operation_parameter_planner", {})
        generated = _string_list(operation.get("generates")) if isinstance(operation, dict) else []
        unknown_generated = sorted(set(generated) - self.skill_names)
        if unknown_generated:
            report.add(
                "development_generated_skills",
                "fail",
                "operation parameter planner lists unknown generated skills",
                user_action="Update development_profile.yaml.skill_bank or remove unknown generated skills.",
                unknown_skills=unknown_generated,
            )
            return
        executors = capabilities.get("executors", {})
        if isinstance(executors, dict):
            missing_executor_names = [
                name
                for name, data in executors.items()
                if isinstance(data, dict) and not data.get("executor")
            ]
            if missing_executor_names:
                report.add(
                    "development_executors",
                    "fail",
                    "some executor entries do not name an executor",
                    user_action="Set executor for each executor capability.",
                    missing=missing_executor_names,
                )
                return
        report.add("development_capabilities", "ok", "development capability settings are structurally valid")

    def _check_skill_extensions(self, report: ProfileReport) -> None:
        if not self.skill_names:
            return
        bindings = self.profile.get("skill_action_bindings", self.profile.get("skill_runtime_bindings", {}))
        previews = self.profile.get("skill_preview_templates", {})
        external = self.profile.get("external_capabilities", {})
        if bindings is not None and not isinstance(bindings, dict):
            report.add(
                "development_skill_action_bindings",
                "fail",
                "skill_action_bindings must be an object",
                user_action="Set skill_action_bindings to a mapping keyed by skill name.",
            )
            return
        if previews is not None and not isinstance(previews, dict):
            report.add(
                "development_skill_preview_templates",
                "fail",
                "skill_preview_templates must be an object",
                user_action="Set skill_preview_templates to a mapping keyed by skill name.",
            )
            return
        if external is not None and not isinstance(external, dict):
            report.add(
                "development_external_capabilities",
                "fail",
                "external_capabilities must be an object",
                user_action="Set external_capabilities to a mapping keyed by provider name.",
            )
            return
        binding_names = set(bindings) if isinstance(bindings, dict) else set()
        unknown_bindings = sorted(binding_names - self.skill_names)
        if unknown_bindings:
            report.add(
                "development_skill_action_bindings",
                "fail",
                "action bindings include skills not registered in skill_bank",
                user_action="Add these skills to development_profile.yaml.skills, or remove the legacy bindings.",
                unknown_skills=unknown_bindings,
            )
            return
        invalid_bindings: dict[str, str] = {}
        binding_items = bindings.items() if isinstance(bindings, dict) else []
        for name, raw in binding_items:
            if not isinstance(raw, dict):
                invalid_bindings[str(name)] = "binding must be an object"
                continue
            action_template = raw.get("action_template", raw.get("template", raw.get("skill")))
            if not isinstance(action_template, str) or not action_template.strip():
                invalid_bindings[str(name)] = "missing action_template"
        if invalid_bindings:
            report.add(
                "development_skill_action_bindings",
                "fail",
                "some skills are missing action_template",
                user_action="Set skills.<skill>.execution.action_template to an existing action template.",
                invalid_bindings=invalid_bindings,
            )
            return
        teaching_errors: dict[str, str] = {}
        missing_teaching_phases: list[str] = []
        for name, raw in binding_items:
            if not isinstance(raw, dict):
                continue
            error = _teaching_config_error(raw)
            if error:
                teaching_errors[str(name)] = error
                continue
            if _teaching_required(raw) and not _teaching_default_phases(raw):
                missing_teaching_phases.append(str(name))
        if teaching_errors:
            report.add(
                "development_teaching_phases",
                "fail",
                "some teaching phase configurations are invalid",
                user_action="Set skills.<skill>.teaching.phases to a non-empty list of phase names.",
                invalid_teaching=teaching_errors,
            )
            return
        if missing_teaching_phases:
            report.add(
                "development_teaching_phases",
                "fail",
                "some teachable skills do not declare default teaching phases",
                user_action="Add skills.<skill>.teaching.phases, or set teaching.required=false if the skill is not taught by drag teaching.",
                missing_skills=sorted(missing_teaching_phases),
            )
            return
        preview_names = set(previews) if isinstance(previews, dict) else set()
        unknown_previews = sorted(preview_names - self.skill_names)
        if unknown_previews:
            report.add(
                "development_skill_preview_templates",
                "fail",
                "preview templates include skills not registered in skill_bank",
                user_action="Add these skills to development_profile.yaml.skill_bank or remove the preview templates.",
                unknown_skills=unknown_previews,
            )
            return
        missing_bindings = sorted(self.skill_names - binding_names)
        if missing_bindings:
            report.add(
                "development_skill_action_bindings",
                "warn",
                "some registered skills do not declare action bindings",
                user_action="Add bindings when a skill should execute, or leave missing only for planning-only diagnostics.",
                missing_skills=missing_bindings,
            )
        report.add("development_skill_extensions", "ok", "skill action bindings and optional preview templates are consistent")

    def _check_unified_skill_args(self, report: ProfileReport) -> None:
        skills = self.profile.get("skills")
        if not isinstance(skills, dict):
            return
        schemas = _action_template_arg_schemas_from_unified_skills(skills)
        unknown_args: dict[str, dict[str, Any]] = {}
        for name, skill in skills.items():
            if not isinstance(skill, dict):
                continue
            template = _skill_action_template(skill)
            args_schema = skill.get("args")
            if not template or not isinstance(args_schema, dict):
                continue
            canonical = schemas.get(template)
            if not isinstance(canonical, dict):
                continue
            unknown = sorted(set(args_schema) - set(canonical))
            if unknown:
                unknown_args[str(name)] = {
                    "action_template": template,
                    "unknown_args": unknown,
                }
        if unknown_args:
            report.add(
                "development_skill_args",
                "warn",
                "some skill args are not declared by the selected action_template",
                user_action=(
                    "Start from the GUI-filled args template for the selected execution action. "
                    "Template-specific runtime args should match that schema; new runtime args require core support."
                ),
                unknown_args=unknown_args,
            )


def _skill_action_template(skill: dict[str, Any]) -> str | None:
    execution = skill.get("execution")
    if isinstance(execution, dict):
        raw_template = execution.get("action_template")
        if isinstance(raw_template, str) and raw_template.strip():
            return raw_template.strip()
    raw_template = skill.get("action_template")
    if isinstance(raw_template, str) and raw_template.strip():
        return raw_template.strip()
    return None


def _action_template_arg_schemas_from_unified_skills(skills: dict[str, Any]) -> dict[str, Any]:
    schemas: dict[str, Any] = {}
    fallback_schemas: dict[str, Any] = {}
    for name, skill in skills.items():
        if not isinstance(skill, dict):
            continue
        template = _skill_action_template(skill)
        args_schema = skill.get("args")
        if not template or not isinstance(args_schema, dict):
            continue
        fallback_schemas.setdefault(template, args_schema)
        if str(name) == template:
            schemas[template] = args_schema
    for template, schema in fallback_schemas.items():
        schemas.setdefault(template, schema)
    return schemas


def combined_profile_report(config: AgentConfig, profile: str) -> CombinedProfileReport:
    reports: list[ProfileReport] = []
    if profile in {"all", "usage"}:
        reports.append(UsageProfileChecker(config).run())
    if profile in {"all", "development"}:
        reports.append(DevelopmentProfileChecker(config).run())
    return CombinedProfileReport(reports)


def skill_bank_contracts(skill_bank: dict[str, Any]) -> dict[str, dict[str, Any]]:
    contracts: dict[str, dict[str, Any]] = {}
    for name, contract, _path in _iter_skill_bank_contracts(skill_bank):
        if isinstance(contract, dict):
            contracts[name] = contract
    return contracts


def validate_skill_bank(skill_bank: dict[str, Any]) -> None:
    if not isinstance(skill_bank, dict):
        raise ValueError("skill bank must be an object")
    _reject_extra_fields(skill_bank, SKILL_BANK_FIELDS, "skill bank")
    if not isinstance(skill_bank.get("cross_scene_skills"), dict):
        raise ValueError("skill bank cross_scene_skills must be an object")
    if not isinstance(skill_bank.get("domain_skill_banks"), dict):
        raise ValueError("skill bank domain_skill_banks must be an object")
    _validate_domain_banks(skill_bank["domain_skill_banks"])

    seen: dict[str, str] = {}
    entries = list(_iter_skill_bank_contracts(skill_bank))
    if not entries:
        raise ValueError("skill bank must define at least one skill")
    for name, contract, path in entries:
        if name in seen:
            raise ValueError(f"skill bank defines duplicate skill {name!r} at {seen[name]} and {path}")
        seen[name] = path
        _validate_skill_contract(name, contract, path)


def validate_recipe_bank(recipe_bank: dict[str, Any] | None, skill_bank: dict[str, Any]) -> None:
    if not recipe_bank:
        return
    if not isinstance(recipe_bank, dict):
        raise ValueError("recipe bank must be an object")
    _reject_extra_fields(recipe_bank, RECIPE_BANK_FIELDS, "recipe bank")
    recipes = recipe_bank.get("recipes", {})
    if not isinstance(recipes, dict):
        raise ValueError("recipe bank recipes must be an object")

    contracts = skill_bank_contracts(skill_bank)
    for name, recipe in recipes.items():
        path = f"recipes.{name}"
        if not isinstance(name, str) or not name.strip():
            raise ValueError("recipe bank contains an empty recipe name")
        if not isinstance(recipe, dict):
            raise ValueError(f"recipe bank {path} must be an object")
        _reject_extra_fields(recipe, RECIPE_FIELDS, f"recipe bank {path}")
        description = recipe.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"recipe bank {path} description must be a non-empty string")
        parameters = recipe.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError(f"recipe bank {path} parameters must be an object")
        _validate_arg_specs(parameters, path, prefix="recipe bank", allowed=RECIPE_PARAMETER_FIELDS)
        steps = recipe.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"recipe bank {path} steps must be a non-empty list")
        for index, step in enumerate(steps):
            _validate_recipe_step(step, index, recipe_name=str(name), parameters=parameters, contracts=contracts)
        _validate_string_list_field(recipe.get("unsupported_requests"), f"recipe bank {path} unsupported_requests")


def _iter_skill_bank_contracts(skill_bank: dict[str, Any]):
    cross_scene = skill_bank.get("cross_scene_skills", {})
    if isinstance(cross_scene, dict):
        for name, contract in cross_scene.items():
            yield str(name), contract, f"cross_scene_skills.{name}"
    domain_banks = skill_bank.get("domain_skill_banks", {})
    if isinstance(domain_banks, dict):
        for domain_name, domain in domain_banks.items():
            if not isinstance(domain, dict) or not isinstance(domain.get("skills"), dict):
                continue
            for name, contract in domain["skills"].items():
                yield str(name), contract, f"domain_skill_banks.{domain_name}.skills.{name}"


def _validate_domain_banks(domain_banks: dict[str, Any]) -> None:
    for domain_name, domain in domain_banks.items():
        context = f"skill bank domain_skill_banks.{domain_name}"
        if not isinstance(domain_name, str) or not domain_name.strip():
            raise ValueError("skill bank domain_skill_banks contains an empty domain name")
        if not isinstance(domain, dict):
            raise ValueError(f"{context} must be an object")
        _reject_extra_fields(domain, {"description", "skills"}, context)
        description = domain.get("description")
        if description is not None and (not isinstance(description, str) or not description.strip()):
            raise ValueError(f"{context} description must be a non-empty string")
        if not isinstance(domain.get("skills"), dict):
            raise ValueError(f"{context} skills must be an object")


def _validate_skill_contract(name: str, contract: Any, path: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"skill bank {path} has an empty skill name")
    if not isinstance(contract, dict):
        raise ValueError(f"skill bank {path} must be an object")
    _reject_extra_fields(contract, SKILL_CONTRACT_FIELDS, f"skill bank {path}")

    description = contract.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"skill bank {path} description must be a non-empty string")
    owner = _require_string(contract.get("owner"), f"skill bank {path} owner")
    if owner not in SKILL_OWNERS:
        raise ValueError(f"skill bank {path} owner must be one of: {', '.join(sorted(SKILL_OWNERS))}")

    target = contract.get("target")
    if not isinstance(target, dict):
        raise ValueError(f"skill bank {path} target must be an object")
    _validate_role_requirements(target, f"skill bank {path} target", reject_extra=True)
    if not bool(target.get("optional", False)) and not _has_positive_role_requirement(target):
        raise ValueError(f"skill bank {path} target must declare role requirements or optional true")

    args = contract.get("args")
    if not isinstance(args, dict):
        raise ValueError(f"skill bank {path} args must be an object")
    _validate_arg_specs(args, path, prefix="skill bank", allowed=ARG_SPEC_FIELDS)
    _validate_preconditions(contract.get("preconditions"), args, path)
    _validate_string_list_field(contract.get("unsupported_requests"), f"skill bank {path} unsupported_requests")
    _validate_string_list_field(contract.get("internal_process"), f"skill bank {path} internal_process")


def _validate_arg_specs(specs: dict[str, Any], path: str, *, prefix: str, allowed: set[str]) -> None:
    for key, spec in specs.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{prefix} {path} args contains an empty arg name")
        context = f"{prefix} {path} args.{key}" if prefix == "skill bank" else f"{prefix} {path} parameters.{key}"
        if not isinstance(spec, dict):
            raise ValueError(f"{context} must be an object")
        _reject_extra_fields(spec, allowed, context)
        arg_type = _require_string(spec.get("type"), f"{context}.type")
        if arg_type not in ARG_TYPES:
            raise ValueError(f"{context}.type must be one of: {', '.join(sorted(ARG_TYPES))}")
        if not isinstance(spec.get("required"), bool):
            raise ValueError(f"{context}.required must be boolean")
        _validate_role_requirements(spec, context)
        if arg_type != "object" and set(spec).intersection(ARG_ROLE_REQUIREMENT_FIELDS):
            raise ValueError(f"{context} role requirements are only valid for object args")
        if arg_type == "object" and not _has_positive_role_requirement(spec):
            raise ValueError(f"{context} must declare object role requirements")
        if arg_type == "enum":
            values = spec.get("values")
            if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
                raise ValueError(f"{context}.values must be a non-empty list of strings")
        elif "values" in spec:
            raise ValueError(f"{context}.values is only valid for enum args")


def _validate_preconditions(preconditions: Any, args: dict[str, Any], path: str) -> None:
    if preconditions is None:
        return
    if not isinstance(preconditions, list):
        raise ValueError(f"skill bank {path} preconditions must be a list")
    for index, raw in enumerate(preconditions):
        context = f"skill bank {path} preconditions[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context} must be an object")
        _require_fields(raw, ["type", "arg"], context=context)
        _reject_extra_fields(raw, PRECONDITION_FIELDS, context)
        precondition_type = _require_string(raw["type"], f"{context}.type")
        if precondition_type not in PRECONDITION_TYPES:
            raise ValueError(f"{context}.type must be one of: {', '.join(sorted(PRECONDITION_TYPES))}")
        arg = _require_string(raw["arg"], f"{context}.arg")
        arg_spec = args.get(arg)
        if not isinstance(arg_spec, dict) or arg_spec.get("type") != "object":
            raise ValueError(f"{context}.arg must reference a declared object arg")


def _validate_recipe_step(
    step: Any,
    step_index: int,
    *,
    recipe_name: str,
    parameters: dict[str, Any],
    contracts: dict[str, dict[str, Any]],
) -> None:
    context = f"recipe bank recipes.{recipe_name}.steps[{step_index}]"
    if not isinstance(step, dict):
        raise ValueError(f"{context} must be an object")
    _require_fields(step, ["owner", "target", "skill", "args"], context=context)
    _reject_extra_fields(step, RECIPE_STEP_FIELDS, context)
    owner = _require_string(step["owner"], f"{context}.owner")
    skill = _require_string(step["skill"], f"{context}.skill")
    contract = contracts.get(skill)
    if contract is None:
        raise ValueError(f"{context}.skill references unregistered skill: {skill}")
    expected_owner = contract.get("owner")
    if isinstance(expected_owner, str) and expected_owner.strip() and owner != expected_owner:
        raise ValueError(f"{context}.skill {skill!r} must use owner {expected_owner!r}")
    _validate_recipe_placeholders(step.get("target"), parameters, f"{context}.target")
    if step["target"] is None and not bool(contract.get("target", {}).get("optional", False)):
        raise ValueError(f"{context}.target is required by skill {skill!r}")
    args = step.get("args")
    if not isinstance(args, dict):
        raise ValueError(f"{context}.args must be an object")
    arg_contracts = _arg_contracts(contract)
    unknown_args = sorted(set(args) - set(arg_contracts))
    if unknown_args:
        raise ValueError(f"{context}.args uses undeclared skill arg(s): {', '.join(unknown_args)}")
    missing_required = [
        key
        for key, spec in arg_contracts.items()
        if isinstance(spec, dict) and bool(spec.get("required", False)) and key not in args
    ]
    if missing_required:
        raise ValueError(f"{context}.args missing required skill arg(s): {', '.join(sorted(missing_required))}")
    _validate_recipe_placeholders(args, parameters, f"{context}.args")


def _validate_recipe_placeholders(value: Any, parameters: dict[str, Any], context: str) -> None:
    names: list[str] = []
    if isinstance(value, str):
        names = PLACEHOLDER_ANYWHERE_RE.findall(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_recipe_placeholders(item, parameters, f"{context}.{key}")
        return
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_recipe_placeholders(item, parameters, f"{context}[{index}]")
        return
    unknown = sorted(set(names) - set(parameters))
    if unknown:
        raise ValueError(f"{context} references unknown recipe parameter(s): {', '.join(unknown)}")


def _validate_role_requirements(spec: dict[str, Any], context: str, *, reject_extra: bool = False) -> None:
    if reject_extra:
        _reject_extra_fields(spec, ROLE_REQUIREMENT_FIELDS, context)
    for key in ["optional", "any_world_object"]:
        if key in spec and not isinstance(spec[key], bool):
            raise ValueError(f"{context}.{key} must be boolean")
    for key in ["roles_any", "roles_all", "roles_none"]:
        if key in spec and not _is_nonempty_string_list(spec[key]):
            raise ValueError(f"{context}.{key} must be a non-empty list of strings")


def _has_positive_role_requirement(spec: dict[str, Any]) -> bool:
    return bool(spec.get("any_world_object", False)) or bool(_string_set(spec.get("roles_any"))) or bool(_string_set(spec.get("roles_all")))


def _is_nonempty_string_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item.strip() for item in value)


def _arg_contracts(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    args = contract.get("args", {})
    if not isinstance(args, dict):
        return {}
    return {str(key): value for key, value in args.items() if str(key).strip() and isinstance(value, dict)}


def _string_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {str(item) for item in value if str(item).strip()}


def _validate_string_list_field(value: Any, context: str) -> None:
    if value is None:
        return
    if not _is_nonempty_string_list(value):
        raise ValueError(f"{context} must be a non-empty list of strings")


def _require_fields(data: dict[str, Any], fields: list[str], *, context: str) -> None:
    missing = [field for field in fields if field not in data]
    if missing:
        raise ValueError(f"{context} missing required field(s): {', '.join(missing)}")


def _reject_extra_fields(data: dict[str, Any], allowed: set[str], context: str) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise ValueError(f"{context} contains unsupported field(s): {', '.join(extra)}")


def _require_string(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string")
    if not value.strip():
        raise ValueError(f"{context} must not be empty")
    return value


def _configured_profile_path(project_root: Path, env_name: str, default_name: str) -> Path:
    local_env = _load_local_env(project_root)
    raw_path = os.getenv(env_name, local_env.get(env_name, default_name))
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = config_path(project_root, str(path))
    return path


def _teaching_required(binding: dict[str, Any]) -> bool:
    teaching = binding.get("teaching")
    if isinstance(teaching, dict) and "required" in teaching:
        return bool(teaching.get("required"))
    operation = binding.get("operation_parameters")
    if isinstance(operation, dict) and bool(operation.get("enabled")):
        return True
    action_template = binding.get("action_template", binding.get("template", binding.get("skill")))
    return isinstance(action_template, str) and action_template in _TEACHABLE_ACTION_TEMPLATES


def _teaching_default_phases(binding: dict[str, Any]) -> list[str]:
    teaching = binding.get("teaching")
    if not isinstance(teaching, dict):
        return []
    phases = teaching.get("default_phases")
    if not isinstance(phases, list):
        return []
    result = []
    for phase in phases:
        if isinstance(phase, str) and phase.strip():
            result.append(phase.strip())
        elif isinstance(phase, dict) and str(phase.get("phase", "")).strip():
            result.append(str(phase["phase"]).strip())
    return result


def _teaching_config_error(binding: dict[str, Any]) -> str | None:
    teaching = binding.get("teaching")
    if teaching is None:
        return None
    if not isinstance(teaching, dict):
        return "teaching must be an object"
    phases = teaching.get("default_phases")
    if phases is None:
        return None
    if not isinstance(phases, list) or not phases:
        return "default_phases must be a non-empty list"
    for index, phase in enumerate(phases):
        if isinstance(phase, str):
            if phase.strip():
                continue
            return f"default_phases[{index}] is empty"
        if isinstance(phase, dict):
            if str(phase.get("phase", "")).strip():
                continue
            return f"default_phases[{index}].phase is missing"
        return f"default_phases[{index}] must be a string or object"
    return None


def _load_local_env(project_root: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for name in [".env", "deepseek.env"]:
        path = project_root / name
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key:
                values[key] = value.strip().strip('"').strip("'")
    return values


def _skill_names(data: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    cross_scene = data.get("cross_scene_skills", {})
    if isinstance(cross_scene, dict):
        names.update(str(name) for name in cross_scene)
    domain_banks = data.get("domain_skill_banks", {})
    if isinstance(domain_banks, dict):
        for domain in domain_banks.values():
            if isinstance(domain, dict) and isinstance(domain.get("skills"), dict):
                names.update(str(name) for name in domain["skills"])
    legacy = data.get("skills", {})
    if isinstance(legacy, dict):
        names.update(str(name) for name in legacy)
    return names


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item)]


def _project_file_exists(project_root: Path, raw_path: str) -> bool:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.exists()


_KNOWN_CAPABILITY_SECTIONS = {
    "world_grounding",
    "operation_parameter_planner",
    "planner",
    "task_planner",
    "runtime",
    "executors",
    "safety",
}


_TEACHABLE_ACTION_TEMPLATES = {
    "grasp_body",
    "grasp_handle",
    "insert",
    "insert_electrode",
    "insert_object",
    "move_object",
    "pick",
    "pick_up_object",
    "place",
    "place_held_object",
    "pour",
    "pour_bottle",
    "press",
    "push_pull_control",
    "screen_swipe",
    "screen_tap",
    "slide_control",
    "swipe",
    "toggle_control",
    "transfer",
    "transfer_liquid",
    "twist",
    "twist_control",
}
