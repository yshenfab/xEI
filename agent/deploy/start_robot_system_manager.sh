#!/usr/bin/env bash
set -eo pipefail

eureka_root="${EUREKA_ROOT:-/home/openarm/eureka}"
source "$eureka_root/agent/deploy/ros_environment.sh"

export PYTHONPATH="$eureka_root/agent:$eureka_root${PYTHONPATH:+:${PYTHONPATH}}"
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export ROBOT_AGENT_RUNTIME_PROFILE="$eureka_root/agent/open/profiles/runtime_live_profile.yaml"
export ROBOT_AGENT_DRY_RUN=false

cd "$eureka_root"
exec /usr/bin/python3 -m core.system_manager --host 127.0.0.1 --port 8770 serve
