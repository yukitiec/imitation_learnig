#!/usr/bin/env bash
set -Eeuo pipefail

readonly WORKSPACE="${HOME}/imitation_ws"
readonly DISPLAY_VALUE="${DISPLAY:-:0}"

if command -v xhost >/dev/null 2>&1; then
  xhost +SI:localuser:root >/dev/null
else
  printf '[run-imitation] WARNING: xhost not found; GUI windows may be unavailable.\n' >&2
fi

cd "${WORKSPACE}"
export DISPLAY="${DISPLAY_VALUE}"
exec python3 scripts/launch.py runtime --name imitation_runtime_yuki
