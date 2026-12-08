from __future__ import annotations

import argparse
import json
from typing import Sequence

from open.config import AgentConfig
from open.profile_checks import (
    CombinedProfileReport,
    DevelopmentProfileChecker,
    ProfileCheck,
    ProfileReport,
    UsageProfileChecker,
    combined_profile_report,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Robot Agent open-layer profiles.",
    )
    parser.add_argument(
        "--profile",
        choices=["open", "usage", "development", "all"],
        default="open",
        help="open checks usage+development and is the default for first-time users; all is an alias for open.",
    )
    parser.add_argument("--plain", action="store_true", help="Print a compact text report instead of JSON.")
    args = parser.parse_args(argv)

    config = AgentConfig.from_env(dry_run=True)
    report = _build_report(config, args.profile)
    if args.plain:
        _print_plain(report)
    else:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


def _build_report(config: AgentConfig, profile: str) -> CombinedProfileReport:
    if profile in {"open", "all"}:
        return CombinedProfileReport(
            [
                UsageProfileChecker(config).run(),
                DevelopmentProfileChecker(config).run(),
                _open_layer_guidance_report(),
            ]
        )
    return combined_profile_report(config, profile)


def _open_layer_guidance_report() -> ProfileReport:
    return ProfileReport(
        profile="open_layer",
        checks=[
            ProfileCheck(
                name="open_layer_scope",
                status="ok",
                message="open-layer validation covers usage and development profiles",
                user_action="Run robot-agent --profile-check all before real robot deployment.",
                details={"default_profile": "open", "runtime_profile_check": "robot-agent --profile-check all"},
            )
        ],
    )


def _print_plain(report: CombinedProfileReport) -> None:
    print(f"ok: {report.ok}")
    for profile_report in report.reports:
        print(f"{profile_report.profile}: {'ok' if profile_report.ok else 'fail'}")
        for check in profile_report.checks:
            print(f"  {check.status}: {check.name} - {check.message}")
            if check.user_action:
                print(f"    action: {check.user_action}")


if __name__ == "__main__":
    raise SystemExit(main())
