#!/usr/bin/env bash
set -Eeuo pipefail

readonly WORKSPACE_ROOT="${IMITATION_WS_ROOT:-/workspace}"
readonly ROS_SETUP="/opt/ros/humble/setup.bash"
readonly ROS_WORKSPACE_SETUP="${WORKSPACE_ROOT}/install/setup.bash"
readonly LEROBOT_ROOT="${LEROBOT_ROOT:-${WORKSPACE_ROOT}/external/lerobot}"

log() { printf '[imitation-entrypoint] %s\n' "$*"; }
warn() { printf '[imitation-entrypoint] WARNING: %s\n' "$*" >&2; }

prepend_path() {
  local name="$1" value="$2" current="${!1:-}"
  case ":${current}:" in
    *":${value}:"*) ;;
    *) printf -v "${name}" '%s%s%s' "${value}" "${current:+:}" "${current}"; export "${name}" ;;
  esac
}

source_setup() {
  local file="$1" required="${2:-false}" status=0
  if [[ ! -f "${file}" ]]; then
    [[ "${required}" == true ]] && { warn "Required setup is missing: ${file}"; return 1; }
    warn "Optional setup is missing: ${file}"
    return 0
  fi
  set +u
  # shellcheck disable=SC1090
  source "${file}" || status=$?
  set -u
  return "${status}"
}

install_editable() {
  local root="$1" label="$2" extras="${3:-}"
  [[ -f "${root}/pyproject.toml" || -f "${root}/setup.py" ]] || {
    warn "${label} checkout not found at ${root}"; return 0;
  }
  local spec="${root}${extras}"
  log "Refreshing editable ${label} installation from ${spec}"
  python3 -m pip install --disable-pip-version-check --no-cache-dir --no-deps --editable "${spec}"
}

prepend_path PYTHONPATH "${WORKSPACE_ROOT}/src"
prepend_path PYTHONPATH "${LEROBOT_ROOT}/src"
prepend_path CMAKE_PREFIX_PATH /usr/local
prepend_path LD_LIBRARY_PATH /usr/local/lib
prepend_path LD_LIBRARY_PATH /usr/local/lib/x86_64-linux-gnu

if [[ -f "${ROS_SETUP}" ]]; then
  source_setup "${ROS_SETUP}" true
  source_setup "${ROS_WORKSPACE_SETUP}" false
fi

# LeRobot is intentionally not copied into the image. The pinned host checkout
# is mounted at /workspace/external and refreshed here.
install_editable "${LEROBOT_ROOT}" "LeRobot"

# Install local Python ROS packages editable only when their packaging metadata
# exists. C++ packages remain managed by colcon.
for package_root in "${WORKSPACE_ROOT}"/src/*; do
  [[ -d "${package_root}" ]] || continue
  if [[ -f "${package_root}/setup.py" || -f "${package_root}/pyproject.toml" ]]; then
    install_editable "${package_root}" "$(basename "${package_root}")"
  fi
done

if [[ $# -eq 0 ]]; then set -- bash; fi
cd "${WORKSPACE_ROOT}"
log "Starting: $*"
exec "$@"
