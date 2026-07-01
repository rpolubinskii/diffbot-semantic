#!/usr/bin/env bash
# Launch diffbot-semantic with the DualMap backend.
#
# The dualmap backend needs three things the plain `uv run` does not provide:
#   1. ROS 2 sourced        -> rclpy, cv_bridge, sensor/nav message types
#   2. DualMap on PYTHONPATH -> the `dualmap`, `utils`, `applications` packages
#   3. the 3.12 venv         -> torch/CUDA, open_clip, mobileclip, ultralytics, ...
#
# Usage:  ./run_dualmap.sh [--config path]
# Override the ROS distro with: ROS_SETUP=/opt/ros/<distro>/setup.bash ./run_dualmap.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

source "${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
export PYTHONPATH="$HERE/third_party/DualMap:${PYTHONPATH:-}"

exec ./.venv/bin/diffbot-semantic "$@"
