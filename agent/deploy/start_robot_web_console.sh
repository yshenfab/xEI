#!/usr/bin/env bash
set -eo pipefail

eureka_root="${EUREKA_ROOT:-/home/openarm/eureka}"
source "$eureka_root/agent/deploy/ros_environment.sh"

export PYTHONPATH="$eureka_root/agent:$eureka_root${PYTHONPATH:+:${PYTHONPATH}}"
export ROBOT_AGENT_RUNTIME_PROFILE="$eureka_root/agent/open/profiles/runtime_live_profile.yaml"

cd "$eureka_root"
exec /usr/bin/python3 -m core.gui.web_console \
  --host "${ROBOT_CONSOLE_HOST:-0.0.0.0}" \
  --port "${ROBOT_CONSOLE_PORT:-8765}" \
  --allow-real
