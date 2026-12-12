#!/usr/bin/env bash
set -Eeuo pipefail

readonly WORKSPACE_ROOT="${IMITATION_WS_ROOT:-/workspace}"
readonly ROS_DISTRO="${ROS_DISTRO:-humble}"
readonly ROS_SETUP="/opt/ros/${ROS_DISTRO}/setup.bash"
readonly ROS_WORKSPACE_SETUP="${WORKSPACE_ROOT}/install/setup.bash"
readonly LEROBOT_ROOT="${LEROBOT_ROOT:-${WORKSPACE_ROOT}/external/lerobot}"
readonly ENTRYPOINT_CACHE_DIR="${WORKSPACE_ROOT}/.cache/entrypoint"
readonly INSTALL_WORKSPACE_PYTHON="${INSTALL_WORKSPACE_PYTHON:-1}"
readonly REQUIRE_ALL_WORKSPACE_PACKAGES="${REQUIRE_ALL_WORKSPACE_PACKAGES:-0}"

log() { printf '[imitation-entrypoint] %s\n' "$*"; }
warn() { printf '[imitation-entrypoint] WARNING: %s\n' "$*" >&2; }
die() { printf '[imitation-entrypoint] ERROR: %s\n' "$*" >&2; exit 1; }

on_error()
{
  local status=$?
  printf '[imitation-entrypoint] ERROR: command failed at line %s (status %s)\n' "${1:-unknown}" "$status" >&2
  exit "$status"
}
trap 'on_error "${LINENO}"' ERR

prepend_path()
{
  local variable_name="$1" new_entry="$2"
  local current_value="${!variable_name:-}"
  case ":${current_value}:" in
    *":${new_entry}:"*) return 0 ;;
  esac
  printf -v "$variable_name" '%s%s%s' "$new_entry" "${current_value:+:}" "$current_value"
  export "$variable_name"
}

source_setup()
{
  local setup_file="$1" required="${2:-false}" status=0
  if [[ ! -f "$setup_file" ]]; then
    [[ "$required" == true ]] && die "Required setup file is missing: $setup_file"
    log "Optional setup file is absent: $setup_file"
    return 0
  fi
  log "Sourcing $setup_file"
  set +u
  # shellcheck disable=SC1090
  source "$setup_file" || status=$?
  set -u
  (( status == 0 )) || die "Failed to source $setup_file (status $status)"
}

has_python_metadata()
{
  [[ -f "$1/pyproject.toml" || -f "$1/setup.py" ]]
}

project_fingerprint()
{
  local project_root="$1"
  local -a metadata_files=()
  local metadata_file
  while IFS= read -r -d '' metadata_file; do
    metadata_files+=("$metadata_file")
  done < <(
    find "$project_root" -maxdepth 2 -type f \
      \( -name pyproject.toml -o -name setup.cfg -o -name setup.py \) \
      -print0 | sort -z
  )
  (( ${#metadata_files[@]} > 0 )) || die "No Python packaging metadata under $project_root"
  sha256sum "${metadata_files[@]}" | sha256sum | awk '{print $1}'
}

console_command_available()
{
  [[ -z "${1:-}" ]] || command -v "$1" >/dev/null 2>&1
}

python_module_available()
{
  [[ -z "${1:-}" ]] && return 0
  MODULE_NAME="$1" python3 - <<'PY' >/dev/null 2>&1
import importlib.util
import os
import sys
sys.exit(0 if importlib.util.find_spec(os.environ['MODULE_NAME']) else 1)
PY
}

# Avoid accepting a stale executable from another package installation.
console_entry_point_matches()
{
  local distribution="$1" expected_command="$2"
  [[ -z "$expected_command" ]] && return 0
  DISTRIBUTION_NAME="$distribution" COMMAND_NAME="$expected_command" python3 - <<'PY' >/dev/null 2>&1
from importlib.metadata import distribution, PackageNotFoundError
import os
import sys
try:
    entries = distribution(os.environ['DISTRIBUTION_NAME']).entry_points
except PackageNotFoundError:
    sys.exit(1)
sys.exit(0 if any(ep.group == 'console_scripts' and ep.name == os.environ['COMMAND_NAME'] for ep in entries) else 1)
PY
}

install_editable_if_needed()
{
  local project_root="$1" label="$2"
  local expected_command="${3:-}" expected_module="${4:-}"
  local distribution="${5:-$label}"
  if [[ ! -d "$project_root" ]]; then
    warn "Skipping $label: directory is absent: $project_root"
    return 0
  fi
  if ! has_python_metadata "$project_root"; then
    warn "Skipping $label: neither pyproject.toml nor setup.py exists: $project_root"
    return 0
  fi

  mkdir -p "$ENTRYPOINT_CACHE_DIR"
  local fingerprint stamp previous
  fingerprint="$(project_fingerprint "$project_root")"
  stamp="${ENTRYPOINT_CACHE_DIR}/$(basename "$project_root").sha256"
  previous="$(cat "$stamp" 2>/dev/null || true)"

  if [[ "$fingerprint" == "$previous" ]] \
    && console_command_available "$expected_command" \
    && python_module_available "$expected_module" \
    && console_entry_point_matches "$distribution" "$expected_command"; then
    log "Editable $label installation is current"
    return 0
  fi

  if [[ "$fingerprint" == "$previous" ]]; then
    warn "$label metadata unchanged but installation is incomplete"
    [[ -n "$expected_command" ]] && warn "Expected command: $expected_command"
    [[ -n "$expected_module" ]] && warn "Expected Python module: $expected_module"
  fi

  log "Refreshing editable $label installation from $project_root"
  python3 -m pip install \
    --disable-pip-version-check \
    --root-user-action=ignore \
    --no-cache-dir \
    --no-deps \
    --editable "$project_root"

  console_command_available "$expected_command" \
    || die "Editable $label install did not create command: $expected_command"
  python_module_available "$expected_module" \
    || die "Editable $label install did not expose module: $expected_module"
  console_entry_point_matches "$distribution" "$expected_command" \
    || die "Editable $label install did not register console entry point: $expected_command"
  printf '%s\n' "$fingerprint" > "$stamp"
}

configure_environment()
{
  prepend_path PYTHONPATH "${WORKSPACE_ROOT}/src"
  prepend_path PYTHONPATH "${LEROBOT_ROOT}/src"
  prepend_path CMAKE_PREFIX_PATH /usr/local
  prepend_path LD_LIBRARY_PATH /usr/local/lib
  prepend_path LD_LIBRARY_PATH /usr/local/lib64
  prepend_path LD_LIBRARY_PATH /usr/local/lib/x86_64-linux-gnu
  prepend_path LD_LIBRARY_PATH /usr/lib

  export HF_HOME="${HF_HOME:-${WORKSPACE_ROOT}/.cache/huggingface}"
  export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ROOT}/.cache/torch}"
  export MPLCONFIGDIR="${MPLCONFIGDIR:-${WORKSPACE_ROOT}/.cache/matplotlib}"
  mkdir -p "$ENTRYPOINT_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" \
    "$MPLCONFIGDIR" "${WORKSPACE_ROOT}/datasets" "${WORKSPACE_ROOT}/outputs"
}

install_workspace_packages()
{
  if [[ -d "$LEROBOT_ROOT" ]]; then
    install_editable_if_needed "$LEROBOT_ROOT" LeRobot lerobot-train lerobot lerobot
  else
    warn "Local LeRobot checkout not found: $LEROBOT_ROOT"
  fi

  # Explicitly select only the known workspace packages. This prevents
  # accidentally installing unrelated source directories as Python projects.
  local name command path
  for name in act_pkg touch_pkg diffusion_pkg flow_pkg; do
    path="${WORKSPACE_ROOT}/src/${name}"
    case "$name" in
      act_pkg) command=act_runner ;;
      touch_pkg) command=touch_runner ;;
      diffusion_pkg) command=diffusion_runner ;;
      flow_pkg) command=flow_runner ;;
    esac
    install_editable_if_needed "$path" "$name" "$command" "$name" "$name"
  done
}

verify_python_environment()
{
  REQUIRE_ALL_WORKSPACE_PACKAGES="$REQUIRE_ALL_WORKSPACE_PACKAGES" \
  WORKSPACE_ROOT="$WORKSPACE_ROOT" python3 - <<'PY'
import importlib.util
import os
import sys
from pathlib import Path

required = ['torch', 'lerobot']
root = Path(os.environ['WORKSPACE_ROOT']) / 'src'
for name in ('act_pkg', 'touch_pkg', 'diffusion_pkg', 'flow_pkg'):
    if (root / name).is_dir() or os.environ['REQUIRE_ALL_WORKSPACE_PACKAGES'] == '1':
        required.append(name)
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f'Missing required Python modules: {missing}')
import setuptools
import torch
version = tuple(map(int, setuptools.__version__.split('.')[:2]))
if not (71, 0) <= version < (80, 0):
    raise SystemExit(f'setuptools must satisfy >=71,<80; found {setuptools.__version__}')
print(f'[imitation-entrypoint] Python: {sys.version.split()[0]}')
print(f'[imitation-entrypoint] setuptools: {setuptools.__version__}')
print(f'[imitation-entrypoint] PyTorch: {torch.__version__}')
print(f'[imitation-entrypoint] CUDA available: {torch.cuda.is_available()}')
PY
  if [[ -f "$ROS_SETUP" ]]; then
    python3 - <<'PY'
import cairo
import cv_bridge
import rclpy
print('[imitation-entrypoint] ROS Python imports: OK')
PY
  fi
}

main()
{
  configure_environment
  if [[ -f "$ROS_SETUP" ]]; then
    source_setup "$ROS_SETUP" true
    source_setup "$ROS_WORKSPACE_SETUP" false
  fi
  if [[ "$INSTALL_WORKSPACE_PYTHON" == 1 ]]; then
    install_workspace_packages
  else
    log 'Skipping editable Python installation (INSTALL_WORKSPACE_PYTHON=0)'
  fi
  verify_python_environment
  if [[ $# -eq 0 ]]; then set -- bash; fi
  cd "$WORKSPACE_ROOT"
  log "Starting: $*"
  exec "$@"
}

main "$@"
