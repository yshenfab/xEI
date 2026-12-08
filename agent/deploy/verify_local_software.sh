#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
python_bin="${ROBOT_VERIFY_PYTHON:-python3}"

cd "$repo_root"

"$python_bin" -m compileall -q agent perception
PYTHONPATH="$repo_root/agent${PYTHONPATH:+:$PYTHONPATH}" \
  "$python_bin" -m pytest -q agent/tests
PYTHONPATH="$repo_root/agent:$repo_root/perception${PYTHONPATH:+:$PYTHONPATH}" \
  "$python_bin" -m pytest -q \
    perception/foundationpose_service/tests \
    perception/offline_object_modeling/tests \
    perception/tag_localizer/tests \
    perception/yoloe_service/tests

if "$python_bin" -m ruff --version >/dev/null 2>&1; then
  "$python_bin" -m ruff check agent/core agent/open agent/tests perception
fi

while IFS= read -r -d '' script; do
  bash -n "$script"
done < <(find agent -type f -name '*.sh' -print0)

if command -v xmllint >/dev/null 2>&1; then
  while IFS= read -r -d '' document; do
    xmllint --noout "$document"
  done < <(
    find agent \
      -type f \
      \( -name 'package.xml' -o -name '*.xacro' -o -name '*plugins.xml' -o -name '*controllers.xml' \) \
      -print0
  )
fi

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git diff --check
fi
echo "LOCAL_SOFTWARE_VERIFICATION_OK"
