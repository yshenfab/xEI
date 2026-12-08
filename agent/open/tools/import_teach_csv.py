from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from open.config import DEFAULT_USAGE_PROFILE, load_config_file, profile_root
from open.teaching.teach_csv_importer import apply_teach_patch, dump_config, import_teach_csv


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert OpenArm drag-teach CSV waypoints into usage-profile taught offsets.",
    )
    parser.add_argument("--csv", required=True, help="Drag-teach CSV file with waypoint rows.")
    parser.add_argument(
        "--annotation",
        required=True,
        help=(
            "YAML/JSON annotation describing object mobility, teach-time pose "
            "source, skill, phases, and teach-time object pose."
        ),
    )
    parser.add_argument("--profile", help="Usage profile to patch when --apply is set. Defaults to agent/open/profiles/usage_profile.yaml.")
    parser.add_argument("--output", help="Write generated patch or updated profile to this file. Defaults to stdout.")
    parser.add_argument("--apply", action="store_true", help="Apply the generated patch to the usage profile instead of printing only the patch.")
    parser.add_argument("--format", choices=["json", "yaml"], default="yaml", help="Output format.")
    args = parser.parse_args(argv)

    csv_path = Path(args.csv).expanduser()
    annotation_path = Path(args.annotation).expanduser()
    result = import_teach_csv(csv_path, annotation_path)
    output_data = result.patch

    if args.apply:
        profile_path = Path(args.profile).expanduser() if args.profile else profile_root(Path(__file__).resolve().parents[2]) / DEFAULT_USAGE_PROFILE
        output_data = apply_teach_patch(load_config_file(profile_path), result.patch)
        if args.output is None:
            args.output = str(profile_path)

    text = dump_config(output_data, fmt=args.format)
    if args.output:
        Path(args.output).expanduser().write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
