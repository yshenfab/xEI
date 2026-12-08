#!/usr/bin/env bash
set -euo pipefail

repo_root="${1:-${EUREKA_ROOT:-/home/openarm/eureka}}"

"$repo_root/agent/deploy/build_robot_ros_overlay.sh" "$repo_root"

if grep -En "openarm_drag_teach|ros2_control_node|openarm_controllers" \
  "$repo_root/agent/core/system_components.py" \
  "$repo_root/agent/deploy/start_robot_system_manager.sh" \
  "$repo_root/agent/deploy/ros_environment.sh"
then
  echo "Robot Agent deployment still contains a mechanical-arm hardware startup path" >&2
  exit 4
fi

echo "ROBOT_ROS_ENVIRONMENT_VERIFICATION_OK"
