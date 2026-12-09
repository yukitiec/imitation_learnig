#!/usr/bin/env bash
set -Eeuo pipefail

readonly WORKSPACE_ROOT="${IMITATION_WS_ROOT:-/workspace}"
readonly ROS_DISTRO="${ROS_DISTRO:-humble}"
readonly ROS_SETUP="/opt/ros/${ROS_DISTRO}/setup.bash"
readonly ROS_WORKSPACE_SETUP="${WORKSPACE_ROOT}/install/setup.bash"
readonly LEROBOT_ROOT="${LEROBOT_ROOT:-${WORKSPACE_ROOT}/external/lerobot}"
readonly ENTRYPOINT_CACHE_DIR="${WORKSPACE_ROOT}/.cache/entrypoint"

log() { printf '[imitation-entrypoint] %s\n' "$*"; }
warn() { printf '[imitation-entrypoint] WARNING: %s\n' "$*" >&2; }
die() { printf '[imitation-entrypoint] ERROR: %s\n' "$*" >&2; exit 1; }

on_error()
{
  local status=$?
  local line="${1:-unknown}"
  printf '[imitation-entrypoint] ERROR: command failed at line %s (status %s)\n' \
    "${line}" "${status}" >&2
  exit "${status}"
}
trap 'on_error "${LINENO}"' ERR

prepend_path()
{
  local variable_name="$1"
  local new_entry="$2"
  local current_value="${!variable_name:-}"
  case ":${current_value}:" in
    *":${new_entry}:"*) return 0 ;;
  esac
  printf -v "${variable_name}" '%s%s%s' \
    "${new_entry}" "${current_value:+:}" "${current_value}"
  export "${variable_name}"
}

source_setup()
{
  local setup_file="$1"
  local required="${2:-false}"
  local status=0
  if [[ ! -f "${setup_file}" ]]; then
    [[ "${required}" == true ]] && die "Required setup file is missing: ${setup_file}"
    log "Optional setup file is absent: ${setup_file}"
    return 0
  fi
  log "Sourcing ${setup_file}"
  set +u
  # shellcheck disable=SC1090
  source "${setup_file}" || status=$?
  set -u
  (( status == 0 )) || die "Failed to source ${setup_file} (status ${status})"
}

project_fingerprint()
{
  local project_root="$1"
  local metadata_files=()
  while IFS= read -r -d '' metadata_file; do
    metadata_files+=("${metadata_file}")
  done < <(
    find "${project_root}" -maxdepth 2 -type f \
      \( -name pyproject.toml -o -name setup.cfg -o -name setup.py \) \
      -print0 | sort -z
  )
  (( ${#metadata_files[@]} > 0 )) || die "No packaging metadata under ${project_root}"
  sha256sum "${metadata_files[@]}" | sha256sum | awk '{print $1}'
}

console_command_available()
{
  local command_name="${1:-}"
  [[ -z "${command_name}" ]] || command -v "${command_name}" >/dev/null 2>&1
}

python_module_available()
{
  local module_name="${1:-}"
  [[ -z "${module_name}" ]] || MODULE_NAME="${module_name}" python3 - <<'PY' >/dev/null 2>&1
import importlib.util
import os
import sys
sys.exit(0 if importlib.util.find_spec(os.environ["MODULE_NAME"]) else 1)
PY
}

install_editable_if_needed()
{
  local project_root="$1"
  local label="$2"
  local expected_command="${3:-}"
  local expected_module="${4:-}"

  if [[ ! -d "${project_root}" ]]; then
    warn "Skipping ${label}: directory is absent: ${project_root}"
    return 0
  fi
  if [[ ! -f "${project_root}/pyproject.toml" ]]; then
    warn "Skipping ${label}: pyproject.toml is absent: ${project_root}"
    return 0
  fi

  mkdir -p "${ENTRYPOINT_CACHE_DIR}"
  local fingerprint stamp previous
  fingerprint="$(project_fingerprint "${project_root}")"
  stamp="${ENTRYPOINT_CACHE_DIR}/$(basename "${project_root}").sha256"
  previous="$(cat "${stamp}" 2>/dev/null || true)"

  if [[ "${fingerprint}" == "${previous}" ]] \
    && console_command_available "${expected_command}" \
    && python_module_available "${expected_module}"
  then
    log "Editable ${label} installation is current"
    return 0
  fi

  if [[ "${fingerprint}" == "${previous}" ]]; then
    warn "${label} metadata is unchanged, but its installation is incomplete"
    [[ -n "${expected_command}" ]] && warn "Expected command: ${expected_command}"
    [[ -n "${expected_module}" ]] && warn "Expected Python module: ${expected_module}"
  fi

  log "Refreshing editable ${label} installation from ${project_root}"
  python3 -m pip install \
    --disable-pip-version-check \
    --root-user-action=ignore \
    --no-cache-dir \
    --no-deps \
    --use-pep517 \
    --editable "${project_root}"

  console_command_available "${expected_command}" \
    || die "Editable ${label} install did not create command: ${expected_command}"
  python_module_available "${expected_module}" \
    || die "Editable ${label} install did not expose module: ${expected_module}"
  printf '%s\n' "${fingerprint}" > "${stamp}"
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

  mkdir -p "${ENTRYPOINT_CACHE_DIR}" "${HF_HOME}" "${TORCH_HOME}" \
    "${MPLCONFIGDIR}" "${WORKSPACE_ROOT}/datasets" "${WORKSPACE_ROOT}/outputs"
}

install_workspace_packages()
{
  install_editable_if_needed "${LEROBOT_ROOT}" LeRobot lerobot-train lerobot

  local package_root package_name expected_command
  for package_root in "${WORKSPACE_ROOT}"/src/*; do
    [[ -d "${package_root}" && -f "${package_root}/pyproject.toml" ]] || continue
    package_name="$(basename "${package_root}")"
    expected_command=""
    case "${package_name}" in
      act_pkg) expected_command=act_runner ;;
      touch_pkg) expected_command=touch_runner ;;
      diffusion_pkg) expected_command=diffusion_runner ;;
    esac
    install_editable_if_needed \
      "${package_root}" "${package_name}" "${expected_command}" "${package_name}"
  done
}

verify_python_environment()
{
  # This image intentionally mixes ROS packages managed by apt with ML packages
  # managed by pip. pip check can report false negatives for Debian metadata,
  # especially python3-cairo/PyGObject. Verify the modules actually used.
  python3 - <<'PY'
import importlib.util
import sys

required = ("torch", "lerobot", "act_pkg")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing required Python modules: {missing}")

import setuptools
import torch

version = tuple(map(int, setuptools.__version__.split(".")[:2]))
if not (71, 0) <= version < (80, 0):
    raise SystemExit(
        f"setuptools must satisfy >=71,<80; found {setuptools.__version__}"
    )

print(f"[imitation-entrypoint] Python: {sys.version.split()[0]}")
print(f"[imitation-entrypoint] setuptools: {setuptools.__version__}")
print(f"[imitation-entrypoint] PyTorch: {torch.__version__}")
print(f"[imitation-entrypoint] CUDA available: {torch.cuda.is_available()}")
PY

  if [[ -f "${ROS_SETUP}" ]]; then
    python3 - <<'PY'
import cairo
import cv_bridge
import rclpy
print("[imitation-entrypoint] ROS Python imports: OK")
PY
  fi
}

main()
{
  configure_environment
  if [[ -f "${ROS_SETUP}" ]]; then
    source_setup "${ROS_SETUP}" true
    source_setup "${ROS_WORKSPACE_SETUP}" false
  fi

  install_workspace_packages
  verify_python_environment

  if [[ $# -eq 0 ]]; then set -- bash; fi
  cd "${WORKSPACE_ROOT}"
  log "Starting: $*"
  exec "$@"
}

main "$@"
