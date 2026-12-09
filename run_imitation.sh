#!/usr/bin/env bash
set -Eeuo pipefail

readonly WORKSPACE="${IMITATION_WORKSPACE:-${HOME}/imitation_ws}"
readonly CONTAINER_NAME="${IMITATION_CONTAINER_NAME:-imitation_runtime_${USER:-$(id -u)}}"

if [[ ! -d "${WORKSPACE}" ]]; then
  printf '[run-imitation] ERROR: workspace not found: %s\n' "${WORKSPACE}" >&2
  exit 1
fi

cd "${WORKSPACE}"

launch_args=(runtime --name "${CONTAINER_NAME}")

# Enable X11 only when the host has an active display. launch.py grants and
# revokes the narrow localuser:root xhost permission around docker run.
if [[ -n "${DISPLAY:-}" && -d /tmp/.X11-unix ]]; then
  launch_args+=(--gui)
else
  launch_args+=(--no-gui)
  printf '[run-imitation] INFO: no X11 display detected; starting headless.\n' >&2
fi

exec python3 scripts/launch.py "${launch_args[@]}" "$@"
