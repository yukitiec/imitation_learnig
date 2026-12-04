#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/gello:/gello/third_party/oculus_reader:${PYTHONPATH:-}"
export CMAKE_PREFIX_PATH="/usr/local:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/lib/x86_64-linux-gnu:/usr/lib:${LD_LIBRARY_PATH:-}"

if [[ -f /opt/ros/humble/setup.bash ]]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi

if [[ -f /gello/setup.py || -f /gello/pyproject.toml ]]; then
  python3 -m pip install --no-cache-dir -e /gello >/tmp/gello_editable_install.log 2>&1 || {
    cat /tmp/gello_editable_install.log >&2
    exit 1
  }
fi

if [[ -d /gello/third_party/DynamixelSDK/python ]]; then
  python3 -m pip install --no-cache-dir -e \
    /gello/third_party/DynamixelSDK/python \
    >/tmp/dynamixel_editable_install.log 2>&1 || {
      cat /tmp/dynamixel_editable_install.log >&2
      exit 1
    }
fi

if [[ -f /gello/ros2_ws/install/setup.bash ]]; then
  # shellcheck disable=SC1091
  source /gello/ros2_ws/install/setup.bash
fi

exec "$@"
