from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from open.tools.clean_cache import clean_generated_files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run open-layer checks and unit tests, then remove generated cache files.",
    )
    parser.add_argument("--skip-unit-tests", action="store_true", help="Run only open-layer smoke/profile checks.")
    parser.add_argument("--keep-cache", action="store_true", help="Do not remove generated cache files after checks.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    agent_root = repo_root / "agent"
    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_pythonpath(agent_root, env.get("PYTHONPATH"))

    commands: list[list[str]] = [
        [sys.executable, "-m", "open.tools.smoke_test", "--plain"],
        [sys.executable, "-m", "open.tools.validate_profiles", "--plain"],
        [sys.executable, "-m", "open.cli", "--usage-summary", "--json"],
    ]
    if not args.skip_unit_tests:
        commands.append([sys.executable, "-m", "unittest", "discover", "-s", str(agent_root / "tests")])

    exit_code = 0
    try:
        for command in commands:
            print(f"\n$ {' '.join(command)}")
            completed = subprocess.run(command, cwd=repo_root, env=env)
            if completed.returncode != 0:
                exit_code = completed.returncode
                break
    finally:
        if not args.keep_cache:
            removed = clean_generated_files(repo_root)
            print(f"\ncache cleanup: removed {len(removed)} generated item(s)")
    return exit_code


def _prepend_pythonpath(path: Path, current: str | None) -> str:
    value = str(path)
    if not current:
        return value
    parts = current.split(os.pathsep)
    if value in parts:
        return current
    return os.pathsep.join([value, current])


if __name__ == "__main__":
    raise SystemExit(main())
