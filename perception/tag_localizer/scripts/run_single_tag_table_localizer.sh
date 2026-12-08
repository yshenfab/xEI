#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/../../.." && pwd)"
params_file="${TABLE_LOCALIZER_PARAMS:-${project_root}/perception/tag_localizer/config/single_tag_table_lab3090.yaml}"
run_dir="${TABLE_LOCALIZER_RUN_DIR:-${project_root}/logs/table_localizer}"
mkdir -p "${run_dir}"

source /opt/ros/humble/setup.bash
if [[ -f /home/openarm/robot_agent_ws/install/setup.bash ]]; then
  source /home/openarm/robot_agent_ws/install/setup.bash
fi
set -u
export PYTHONPATH="${project_root}/perception${PYTHONPATH:+:${PYTHONPATH}}"

camera_pid=""
localizer_pid=""
cleanup() {
  if [[ -n "${localizer_pid}" ]]; then
    kill "${localizer_pid}" 2>/dev/null || true
    wait "${localizer_pid}" 2>/dev/null || true
  fi
  if [[ -n "${camera_pid}" ]]; then
    kill "${camera_pid}" 2>/dev/null || true
    wait "${camera_pid}" 2>/dev/null || true
  fi
}
on_signal() {
  exit 0
}
trap cleanup EXIT
trap on_signal INT TERM

if ! ros2 topic list 2>/dev/null | grep -qx '/camera/camera/color/image_raw'; then
  ros2 launch realsense2_camera rs_launch.py \
    enable_depth:=false \
    enable_color:=true \
    rgb_camera.color_profile:=1280x720x15 \
    >"${run_dir}/realsense.log" 2>&1 &
  camera_pid=$!
fi

for _ in $(seq 1 30); do
  if ros2 topic list 2>/dev/null | grep -qx '/camera/camera/color/image_raw'; then
    break
  fi
  sleep 0.5
done
if ! ros2 topic list 2>/dev/null | grep -qx '/camera/camera/color/image_raw'; then
  echo "D435 color topic did not become available" >&2
  exit 2
fi

python3 -m tag_localizer.ros2_single_tag_table_node \
  --ros-args --params-file "${params_file}" &
localizer_pid=$!
wait "${localizer_pid}"
