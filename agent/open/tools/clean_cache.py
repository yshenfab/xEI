from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence


CACHE_DIR_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
CACHE_FILE_NAMES = {".DS_Store"}
CACHE_FILE_SUFFIXES = {".pyc", ".pyo"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remove generated Python and macOS cache files.")
    parser.add_argument("--root", type=Path, default=_default_repo_root(), help="Directory to clean. Defaults to repo root.")
    parser.add_argument("--dry-run", action="store_true", help="Only report files that would be removed.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable cleanup report.")
    args = parser.parse_args(argv)

    removed = clean_generated_files(args.root, dry_run=args.dry_run)
    report = {"ok": True, "dry_run": args.dry_run, "removed_count": len(removed), "removed": removed}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        action = "would remove" if args.dry_run else "removed"
        print(f"{action}: {len(removed)} generated cache item(s)")
        for path in removed:
            print(path)
    return 0


def clean_generated_files(root: Path | None = None, *, dry_run: bool = False) -> list[str]:
    root = (root or _default_repo_root()).resolve()
    removed: list[str] = []
    for path in sorted(root.rglob("*")):
        if _inside_git_dir(path):
            continue
        if path.is_dir() and path.name in CACHE_DIR_NAMES:
            removed.append(str(path))
            if not dry_run:
                shutil.rmtree(path, ignore_errors=True)
            continue
        if path.is_file() and (path.name in CACHE_FILE_NAMES or path.suffix in CACHE_FILE_SUFFIXES):
            removed.append(str(path))
            if not dry_run:
                path.unlink(missing_ok=True)
    return removed


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _inside_git_dir(path: Path) -> bool:
    return ".git" in path.parts


if __name__ == "__main__":
    raise SystemExit(main())
