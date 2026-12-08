from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from core.agent import RobotAgent
from core.calibration import CalibrationVerifier
from core.calibration.wizard import CalibrationWizard
from core.preflight import PreflightChecker
from core.startup_check import StartupChecker
from open.config import AgentConfig
from open.profile_checks import (
    CombinedProfileReport,
    DevelopmentProfileChecker,
    ProfileCheck,
    ProfileReport,
    UsageProfileChecker,
)
from open.cli import _print_profile_report, _usage_edit_main


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "usage-edit":
        return _usage_edit_main(raw_argv[1:])

    parser = argparse.ArgumentParser(
        description="Run the LLM-controlled robot agent.",
        epilog="Subcommands: usage-edit list|show|upsert|delete",
    )
    parser.add_argument("instruction", nargs="*", help="Natural-language robot task instruction.")
    parser.add_argument("--real", action="store_true", help="Disable dry-run and call the real MoveIt adapter.")
    parser.add_argument("--json", action="store_true", help="Print the full execution result as JSON.")
    parser.add_argument("--confirm-plan", action="store_true", help="Show a deterministic plan preview and ask for confirmation before runtime execution.")
    parser.add_argument("--startup-check", action="store_true", help="Run the full startup readiness check and exit.")
    parser.add_argument("--preflight", action="store_true", help="Run startup deployment checks and exit.")
    parser.add_argument("--calibration-check", action="store_true", help="Run post-assembly calibration verification and exit.")
    parser.add_argument("--calibration-wizard", action="store_true", help="Run an interactive calibration entry wizard.")
    parser.add_argument("--usage-check", action="store_true", help="Validate the day-to-day object usage profile and exit.")
    parser.add_argument("--usage-summary", action="store_true", help="Print a summary of current scene objects and capabilities.")
    parser.add_argument("--development-check", action="store_true", help="Validate the development profile and exit.")
    parser.add_argument(
        "--profile-check",
        nargs="?",
        const="all",
        choices=["all", "calibration", "usage", "development"],
        help="Validate profile configuration. Optionally choose calibration, usage, or development.",
    )
    args = parser.parse_args(raw_argv)

    config = AgentConfig.from_env(dry_run=not args.real)
    selected_modes = [
        name
        for name, enabled in {
            "--startup-check": args.startup_check,
            "--preflight": args.preflight,
            "--calibration-check": args.calibration_check,
            "--calibration-wizard": args.calibration_wizard,
            "--usage-check": args.usage_check,
            "--usage-summary": args.usage_summary,
            "--development-check": args.development_check,
            "--profile-check": args.profile_check is not None,
        }.items()
        if enabled
    ]
    if len(selected_modes) > 1:
        parser.error(f"choose only one mode: {', '.join(selected_modes)}")
    if args.startup_check:
        report = StartupChecker(config, calibration_probe=_calibration_runtime_probe(config)).run()
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"startup_ready: {report.ready}")
            print(f"startup_level: {report.level}")
            for check in report.checks:
                print(f"{check.status}: {check.group}.{check.name} - {check.message}")
                if check.user_action:
                    print(f"  action: {check.user_action}")
        return 0 if report.ready else 1
    if args.preflight:
        report = PreflightChecker(config).run()
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"preflight_ok: {report.ok}")
            for check in report.checks:
                print(f"{check.status}: {check.name} - {check.message}")
        return 0 if report.ok else 1
    if args.calibration_check:
        report = CalibrationVerifier(config, runtime_probe=_calibration_runtime_probe(config)).run()
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"calibration_ok: {report.ok}")
            for check in report.checks:
                print(f"{check.status}: {check.name} - {check.message}")
                if check.user_action:
                    print(f"  action: {check.user_action}")
        return 0 if report.ok else 1
    if args.calibration_wizard:
        if args.json:
            result = CalibrationWizard(config, input_fn=_silent_input, output_fn=lambda _: None).run()
        else:
            result = CalibrationWizard(config).run()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"ok: {result.get('ok', False)}")
            print(f"message: {result.get('message', '')}")
            if result.get("path"):
                print(f"path: {result['path']}")
        return 0 if result.get("ok", False) else 1
    if args.usage_check:
        report = UsageProfileChecker(config).run()
        _print_profile_report(report, as_json=args.json)
        return 0 if report.ok else 1
    if args.usage_summary:
        summary = UsageProfileChecker(config).summary()
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(f"objects: {', '.join(summary['objects'])}")
            print(f"graspable: {', '.join(summary['graspable_objects'])}")
            print(f"place_targets: {', '.join(summary['place_targets'])}")
            print(f"skills: {', '.join(summary['skills'])}")
        return 0
    if args.development_check:
        report = DevelopmentProfileChecker(config).run()
        _print_profile_report(report, as_json=args.json)
        return 0 if report.ok else 1
    if args.profile_check is not None:
        report = _combined_runtime_profile_report(config, args.profile_check)
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"profile_ok: {report.ok}")
            for profile_report in report.reports:
                print(f"{profile_report.profile}: {'ok' if profile_report.ok else 'fail'}")
                for check in profile_report.checks:
                    print(f"  {check.status}: {check.name} - {check.message}")
                    if check.user_action:
                        print(f"    action: {check.user_action}")
        return 0 if report.ok else 1

    if not args.instruction:
        parser.error("instruction is required unless a check or wizard mode is used")
    agent = RobotAgent(config)
    result = agent.run(
        " ".join(args.instruction),
        confirmation_callback=_interactive_plan_confirmation if args.confirm_plan and not args.json else None,
    )

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"ok: {result.ok}")
        print(f"message: {result.message}")
        if result.plan_preview:
            print("plan_preview:")
            print(result.plan_preview)
        print(f"motions: {len(result.executed)}")
        if result.plan:
            print("plan:")
            print(json.dumps(result.plan, ensure_ascii=False, indent=2))
    return 0 if result.ok else 1


def _combined_runtime_profile_report(config: AgentConfig, profile: str) -> CombinedProfileReport:
    reports: list[ProfileReport] = []
    if profile in {"all", "calibration"}:
        calibration_report = CalibrationVerifier(config).run()
        reports.append(
            ProfileReport(
                profile="calibration",
                checks=[
                    ProfileCheck(
                        name=check.name,
                        status=check.status,
                        message=check.message,
                        user_action=check.user_action,
                        details=check.details,
                    )
                    for check in calibration_report.checks
                ],
            )
        )
    if profile in {"all", "usage"}:
        reports.append(UsageProfileChecker(config).run())
    if profile in {"all", "development"}:
        reports.append(DevelopmentProfileChecker(config).run())
    return CombinedProfileReport(reports)


def _calibration_runtime_probe(config: AgentConfig):
    try:
        from core.calibration.ros_probe import collect_ros2_calibration_probe
    except Exception:
        return None
    try:
        return collect_ros2_calibration_probe(config)
    except Exception:
        return None


def _silent_input(_: str) -> str:
    return input()


def _interactive_plan_confirmation(prompt_text: str) -> str:
    print(prompt_text)
    print()
    return input("输入“确认”执行，或输入修改意见重新规划：")


if __name__ == "__main__":
    raise SystemExit(main())
