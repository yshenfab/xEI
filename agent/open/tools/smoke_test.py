from __future__ import annotations

import argparse
import json
from typing import Sequence

from open.interfaces import (
    DryRunExecutor,
    FunctionProvider,
    StaticPerceptionProvider,
    call_provider,
    execute_goal,
    ground_world,
    motion_goal,
    world_object,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a self-contained smoke test for the Robot Agent open layer.")
    parser.add_argument("--plain", action="store_true", help="Print a compact text report instead of JSON.")
    args = parser.parse_args(argv)

    report = run_smoke_test()
    if args.plain:
        print(f"ok: {report['ok']}")
        for check in report["checks"]:
            print(f"{check['status']}: {check['name']} - {check['message']}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def run_smoke_test() -> dict[str, object]:
    checks: list[dict[str, object]] = []

    executor = DryRunExecutor()
    execution_result = execute_goal(
        executor,
        motion_goal(
            "move_to",
            pose={"x": 0.3, "y": 0.0, "z": 0.4, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
        ),
    )
    checks.append(
        {
            "name": "dry_run_executor",
            "status": "ok" if execution_result["ok"] else "fail",
            "message": execution_result["message"],
            "details": execution_result,
        }
    )

    scale = FunctionProvider({"weigh": lambda payload: {"ok": True, "mass_g": 12.3, "sample": payload["sample"]}})
    provider_result = call_provider(scale, "weigh", {"sample": "demo_tube"})
    checks.append(
        {
            "name": "function_provider",
            "status": "ok" if provider_result.get("ok") else "fail",
            "message": provider_result.get("message", ""),
            "details": provider_result,
        }
    )

    perception = StaticPerceptionProvider(
        [
            world_object(
                "demo_tube",
                {"x": 0.35, "y": 0.05, "z": 0.08, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                roles=["movable", "sample_container"],
                skills=["pick_up_object", "move_object"],
            )
        ]
    )
    world = ground_world(perception, {"source": "open_smoke_test"})
    checks.append(
        {
            "name": "static_perception_provider",
            "status": "ok" if world["objects"] else "fail",
            "message": "static world state returned",
            "details": world,
        }
    )

    return {
        "ok": all(check["status"] == "ok" for check in checks),
        "checks": checks,
    }


if __name__ == "__main__":
    raise SystemExit(main())
