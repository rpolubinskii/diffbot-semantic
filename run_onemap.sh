#!/usr/bin/env bash
# Launch diffbot-semantic with the OneMap backend.
#
# The onemap backend needs three things the plain `uv run` does not provide:
#   1. ROS 2 sourced          -> rclpy, message_filters, sensor/nav message types
#   2. OneMap on PYTHONPATH   -> the `mapping`, `vision_models`, `onemap_utils` packages
#   3. the 3.12 venv          -> torch/CUDA, SED open_clip fork, detectron2, planning_utils_cpp
#
# The venv must be synced with the onemap extra (`uv sync --extra onemap`); it is
# mutually exclusive with the dualmap extra (both ship an `open_clip_torch` dist).
#
# Usage:  ./run_onemap.sh [--config path]
# Override the ROS distro with: ROS_SETUP=/opt/ros/<distro>/setup.bash ./run_onemap.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

source "${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
export PYTHONPATH="$HERE/third_party/OneMap:${PYTHONPATH:-}"
# rerun-sdk's viewer binary lives in the venv bin; needed when use_rerun = true.
export PATH="$HERE/.venv/bin:$PATH"

exec ./.venv/bin/diffbot-semantic "$@"
