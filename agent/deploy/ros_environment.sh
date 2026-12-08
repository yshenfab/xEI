#!/usr/bin/env bash
# Deterministic Robot Agent ROS environment. Mechanical-arm packages are
# intentionally absent: OpenArm owns ros2_control in its separate overlay.

robot_agent_root="${EUREKA_ROOT:-${ROBOT_AGENT_ROOT:-/home/openarm/eureka}}"

unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
restore_nounset=false
case $- in
  *u*) restore_nounset=true; set +u ;;
esac
source /opt/ros/humble/setup.bash
for setup_file in \
  /home/openarm/ros2_ws2/install/local_setup.bash \
  /home/openarm/agilex_ws/install/local_setup.bash \
  /home/openarm/ws_livox/install/local_setup.bash \
  "$robot_agent_root/ros2_overlay/install/local_setup.bash"
do
  if [[ -f "$setup_file" ]]; then
    source "$setup_file"
  fi
done
if [[ "$restore_nounset" == true ]]; then
  set -u
fi

export PYTHONPATH="$robot_agent_root/agent:$robot_agent_root${PYTHONPATH:+:${PYTHONPATH}}"

check_ros_prefix() {
  local package=$1
  local expected=$2
  local actual
  actual="$(ros2 pkg prefix "$package" 2>/dev/null)" || {
    echo "Required ROS package is unavailable: $package" >&2
    return 1
  }
  if [[ "$actual" != "$expected" ]]; then
    echo "Unsafe ROS overlay for $package: expected=$expected actual=$actual" >&2
    return 1
  fi
}

check_ros_prefix openei_slide_driver \
  "$robot_agent_root/ros2_overlay/install/openei_slide_driver"
