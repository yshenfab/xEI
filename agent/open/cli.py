from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from open.config import AgentConfig
from open.profile_checks import (
    DevelopmentProfileChecker,
    UsageProfileChecker,
    combined_profile_report,
)
from open.usage_editor import (
    UsageEditResult,
    UsageProfileEditor,
    parse_metadata_assignment,
    parse_metadata_value,
)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "usage-edit":
        return _usage_edit_main(raw_argv[1:])

    parser = argparse.ArgumentParser(
        description="Open-layer profile and usage tools.",
        epilog="Runtime robot commands are provided by robot-agent.",
    )
    parser.add_argument("args", nargs="*", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    parser.add_argument("--usage-check", action="store_true", help="Validate the day-to-day object usage profile and exit.")
    parser.add_argument("--usage-summary", action="store_true", help="Print a summary of current scene objects and capabilities.")
    parser.add_argument("--development-check", action="store_true", help="Validate the development profile and exit.")
    parser.add_argument(
        "--profile-check",
        nargs="?",
        const="all",
        choices=["all", "usage", "development"],
        help="Validate open-layer profile configuration. Optionally choose usage or development.",
    )
    args = parser.parse_args(raw_argv)

    if args.args:
        parser.error("open.cli only supports usage/profile tools; use robot-agent for robot runtime commands")
    config = AgentConfig.from_env(dry_run=True)
    selected_modes = [
        name
        for name, enabled in {
            "--usage-check": args.usage_check,
            "--usage-summary": args.usage_summary,
            "--development-check": args.development_check,
            "--profile-check": args.profile_check is not None,
        }.items()
        if enabled
    ]
    if len(selected_modes) > 1:
        parser.error(f"choose only one mode: {', '.join(selected_modes)}")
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
        report = combined_profile_report(config, args.profile_check)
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

    parser.error("choose an open-layer mode or use the usage-edit subcommand")


def _usage_edit_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m open.cli usage-edit",
        description="Edit scene objects stored in usage_profile.yaml.",
    )
    parser.add_argument("--json", action="store_true", help="Print result as JSON.")
    parser.add_argument("--profile", help="Usage profile path. Defaults to ROBOT_AGENT_USAGE_PROFILE or open/profiles/usage_profile.yaml.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", dest="json_after", help=argparse.SUPPRESS)

    subparsers.add_parser("list", parents=[common], help="List usage objects.")

    show_parser = subparsers.add_parser("show", parents=[common], help="Show one usage object.")
    show_parser.add_argument("name")

    upsert_parser = subparsers.add_parser("upsert", parents=[common], help="Add or update one usage object.")
    upsert_parser.add_argument("name")
    upsert_parser.add_argument("--role", action="append", dest="roles", help="Object role. Repeat to set multiple roles.")
    upsert_parser.add_argument("--skill", action="append", dest="skills", help="Object skill. Repeat to set multiple skills.")
    upsert_parser.add_argument("--mesh-path")
    upsert_parser.add_argument("--point-cloud-path")
    upsert_parser.add_argument("--description")
    upsert_parser.add_argument(
        "--metadata",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Metadata field. VALUE is parsed as JSON when possible.",
    )
    upsert_parser.add_argument(
        "--metadata-json",
        action="append",
        default=[],
        help="JSON object merged into metadata.",
    )
    upsert_parser.add_argument("--dry-run", action="store_true", help="Preview without writing.")

    delete_parser = subparsers.add_parser("delete", parents=[common], help="Delete one usage object.")
    delete_parser.add_argument("name")
    delete_parser.add_argument("--yes", action="store_true", help="Confirm deletion.")
    delete_parser.add_argument("--dry-run", action="store_true", help="Preview without writing.")

    args = parser.parse_args(argv)
    as_json = bool(args.json or getattr(args, "json_after", False))
    previous_usage_profile = os.environ.get("ROBOT_AGENT_USAGE_PROFILE")
    if args.profile:
        os.environ["ROBOT_AGENT_USAGE_PROFILE"] = args.profile
    try:
        config = AgentConfig.from_env(dry_run=True)
        editor = UsageProfileEditor(config)
        if args.action == "list":
            result = editor.list_objects()
        elif args.action == "show":
            result = editor.show_object(args.name)
        elif args.action == "upsert":
            result = editor.upsert_object(
                name=args.name,
                roles=args.roles,
                skills=args.skills,
                mesh_path=args.mesh_path,
                point_cloud_path=args.point_cloud_path,
                metadata=_metadata_from_args(args),
                description=args.description,
                dry_run=args.dry_run,
            )
        elif args.action == "delete":
            result = editor.delete_object(name=args.name, yes=args.yes, dry_run=args.dry_run)
        else:
            parser.error("unknown usage-edit action")
        if args.action in {"upsert", "delete"} and result.ok and not result.dry_run:
            validation_config = AgentConfig.from_env(dry_run=True)
            validation = UsageProfileChecker(validation_config).run()
            result.validation = validation.to_dict()
            result.ok = result.ok and validation.ok
            if not validation.ok:
                result.message = "usage object saved, but usage validation failed"
        _print_usage_edit_result(result, as_json=as_json)
        return 0 if result.ok else 1
    except ValueError as exc:
        result = {
            "ok": False,
            "action": getattr(args, "action", "usage-edit"),
            "message": str(exc),
        }
        if as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"error: {exc}")
        return 1
    finally:
        if args.profile:
            if previous_usage_profile is None:
                os.environ.pop("ROBOT_AGENT_USAGE_PROFILE", None)
            else:
                os.environ["ROBOT_AGENT_USAGE_PROFILE"] = previous_usage_profile


def _metadata_from_args(args: argparse.Namespace) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for raw in args.metadata_json:
        value = parse_metadata_value(raw)
        if not isinstance(value, dict):
            raise ValueError("--metadata-json must be a JSON object")
        metadata.update(value)
    for raw in args.metadata:
        key, value = parse_metadata_assignment(raw)
        metadata[key] = value
    return metadata


def _print_usage_edit_result(result: UsageEditResult, *, as_json: bool) -> None:
    payload = result.to_dict()
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(f"ok: {result.ok}")
    print(f"message: {result.message}")
    print(f"path: {result.path}")
    if result.object_count is not None:
        print(f"objects: {result.object_count}")
    if result.action == "list":
        for item in result.details.get("objects", []):
            print(f"- {item.get('name')}")
    elif result.object is not None:
        print(json.dumps(result.object, ensure_ascii=False, indent=2))


def _print_profile_report(report, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return
    print(f"{report.profile}_ok: {report.ok}")
    for check in report.checks:
        print(f"{check.status}: {check.name} - {check.message}")
        if check.user_action:
            print(f"  action: {check.user_action}")
    if report.summary:
        print(f"objects: {', '.join(report.summary.get('objects', []))}")

if __name__ == "__main__":
    raise SystemExit(main())
