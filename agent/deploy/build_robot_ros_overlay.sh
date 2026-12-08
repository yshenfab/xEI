#!/usr/bin/env bash
set -euo pipefail

repo_root="${1:-${EUREKA_ROOT:-/home/openarm/eureka}}"
overlay_root="$repo_root/ros2_overlay"
agent_ros_sources="$repo_root/agent/ros2"

for required_path in \
  "$agent_ros_sources" \
  "$agent_ros_sources/openei_slide_driver/package.xml"
do
  if [[ ! -e "$required_path" ]]; then
    echo "Required ROS source is missing: $required_path" >&2
    exit 2
  fi
done

unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
set +u
source /opt/ros/humble/setup.bash
for setup_file in \
  /home/openarm/ros2_ws2/install/local_setup.bash \
  /home/openarm/agilex_ws/install/local_setup.bash \
  /home/openarm/ws_livox/install/local_setup.bash \
  /home/openarm/openarm_official_ws/install/local_setup.bash
do
  if [[ -f "$setup_file" ]]; then
    source "$setup_file"
  fi
done
set -u

mkdir -p "$overlay_root"
colcon --log-base "$overlay_root/log" build \
  --base-paths "$agent_ros_sources/openei_slide_driver" \
  --build-base "$overlay_root/build" \
  --install-base "$overlay_root/install" \
  --symlink-install \
  --packages-select openei_slide_driver \
  --event-handlers console_direct+

set +u
source "$overlay_root/install/local_setup.bash"
set -u
for package in openei_slide_driver
do
  expected="$overlay_root/install/$package"
  actual="$(ros2 pkg prefix "$package")"
  if [[ "$actual" != "$expected" ]]; then
    echo "Unexpected package prefix: package=$package expected=$expected actual=$actual" >&2
    exit 3
  fi
done

echo "Robot Agent auxiliary ROS overlay complete: $overlay_root/install"
