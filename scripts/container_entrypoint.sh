#!/usr/bin/env bash
set -Eeuo pipefail
WORKSPACE_ROOT="${IMITATION_WS_ROOT:-/workspace}"
ROS_DISTRO="${ROS_DISTRO:-humble}"
LEROBOT_ROOT="${LEROBOT_ROOT:-${WORKSPACE_ROOT}/external/lerobot}"
CACHE_DIR="${WORKSPACE_ROOT}/.cache/entrypoint"
INSTALL_WORKSPACE_PYTHON="${INSTALL_WORKSPACE_PYTHON:-1}"
REQUIRE_ALL_WORKSPACE_PACKAGES="${REQUIRE_ALL_WORKSPACE_PACKAGES:-0}"
log() { printf '[imitation-entrypoint] %s\n' "$*"; }
warn() { printf '[imitation-entrypoint] WARNING: %s\n' "$*" >&2; }
die() { printf '[imitation-entrypoint] ERROR: %s\n' "$*" >&2; exit 1; }
prepend_path() {
    local key="$1" value="$2" current="${!1:-}"
    case ":${current}:" in *":${value}:"*) return 0 ;; esac
    printf -v "$key" '%s%s%s' "$value" "${current:+:}" "$current"
    export "$key"
}
source_setup() {
    local file="$1" status=0
    [[ -f "$file" ]] || return 0
    log "Sourcing $file"
    set +u
    source "$file" || status=$?
    set -u
    (( status == 0 )) || die "Failed to source $file (status $status)"
}
configure_environment() {
    prepend_path PATH "${WORKSPACE_ROOT}/install/lib/flow_pkg"
    prepend_path PATH "${WORKSPACE_ROOT}/install/flow_pkg/lib/flow_pkg"
    prepend_path PYTHONPATH "${WORKSPACE_ROOT}/src"
    prepend_path PYTHONPATH "${LEROBOT_ROOT}/src"
    prepend_path CMAKE_PREFIX_PATH /usr/local
    # MPC_STEP1_ACADOS: expose optional compiled solver libraries.
    if [[ -f /opt/acados/lib/libacados.so ]]; then
        export ACADOS_SOURCE_DIR=/opt/acados
        prepend_path LD_LIBRARY_PATH /opt/acados/lib
    fi
    for lib in /usr/local/lib /usr/local/lib64 /usr/local/lib/x86_64-linux-gnu /usr/lib; do
        prepend_path LD_LIBRARY_PATH "$lib"
    done
    export HF_HOME="${HF_HOME:-${WORKSPACE_ROOT}/.cache/huggingface}"
    export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ROOT}/.cache/torch}"
    export MPLCONFIGDIR="${MPLCONFIGDIR:-${WORKSPACE_ROOT}/.cache/matplotlib}"
    mkdir -p "$CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" \
        "${WORKSPACE_ROOT}/datasets" "${WORKSPACE_ROOT}/outputs"
}
fingerprint() {
    local root="$1" file
    local -a files=()
    while IFS= read -r -d '' file; do files+=("$file"); done < <(
        find "$root" -maxdepth 2 -type f \
            \( -name pyproject.toml -o -name setup.py -o -name setup.cfg \) \
            -print0 | sort -z
    )
    (( ${#files[@]} )) || die "No package metadata in $root"
    sha256sum "${files[@]}" | sha256sum | awk '{print $1}'
}
check_distribution() {
    local distribution="$1" command="$2" module="$3"
    DIST_NAME="$distribution" CMD_NAME="$command" MOD_NAME="$module" python3 - <<'PY'
import importlib.util
import os
from importlib.metadata import PackageNotFoundError, distribution
try:
    dist = distribution(os.environ['DIST_NAME'])
except PackageNotFoundError:
    raise SystemExit(1)
command = os.environ['CMD_NAME']
if command and not any(e.group == 'console_scripts' and e.name == command for e in dist.entry_points):
    raise SystemExit(1)
module = os.environ['MOD_NAME']
if module and importlib.util.find_spec(module) is None:
    raise SystemExit(1)
PY
}
install_editable_if_needed() {
    local root="$1" name="$2" command="$3" module="$4" distribution="$5"
    [[ -d "$root" ]] || return 0
    if [[ ! -f "$root/setup.py" && ! -f "$root/pyproject.toml" ]]; then
        warn "Skipping $name: no Python packaging metadata in $root"
        return 0
    fi
    local current stamp previous
    current="$(fingerprint "$root")"
    stamp="${CACHE_DIR}/${name}.sha256"
    previous="$(cat "$stamp" 2>/dev/null || true)"
    if [[ "$current" == "$previous" ]] \
        && check_distribution "$distribution" "$command" "$module" \
        && { [[ -z "$command" ]] || command -v "$command" >/dev/null 2>&1; }; then
        log "$name installation is current"
        return 0
    fi
    log "Installing editable $name (--no-deps): $root"
    # No dependency resolution: protects the pinned CUDA/ROS Python stack.
    python3 -m pip install --no-cache-dir --no-deps --no-build-isolation --editable "$root"
    check_distribution "$distribution" "$command" "$module" \
        || die "$name entry point/module verification failed"
    if [[ -n "$command" ]]; then
        command -v "$command" >/dev/null 2>&1 \
            || die "Executable $command not found after installing $name"
    fi
    printf '%s\n' "$current" > "$stamp"
}
install_workspace_packages() {
    # Image already installs /opt/lerobot; avoid reinstalling the checkout on every start.
    if ! python3 -c 'import lerobot' >/dev/null 2>&1 && [[ -d "$LEROBOT_ROOT" ]]; then
        install_editable_if_needed "$LEROBOT_ROOT" lerobot '' lerobot lerobot
    fi
    local name command
    for name in act_pkg touch_pkg diffusion_pkg flow_pkg; do
        case "$name" in
            act_pkg) command= ;;
            touch_pkg) command= ;;
            diffusion_pkg) command= ;;
            flow_pkg) command= ;;
        esac
        install_editable_if_needed "${WORKSPACE_ROOT}/src/${name}" \
            "$name" "$command" "$name" "$name"
    done
    # MPC is runtime-only and may not yet declare a console script.
    if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
        install_editable_if_needed "${WORKSPACE_ROOT}/src/mpc_pkg" \
            mpc_pkg '' mpc_pkg mpc_pkg
        if [[ -f "${WORKSPACE_ROOT}/src/mpc_pkg/mpc_pkg/step2_tracking.py" ]]; then
            python3 -c 'import mpc_pkg.step2_tracking' \
                || die 'mpc_pkg.step2_tracking import failed'
        fi
    fi
}
verify_environment() {
    WORKSPACE_ROOT="$WORKSPACE_ROOT" REQUIRE_ALL_WORKSPACE_PACKAGES="$REQUIRE_ALL_WORKSPACE_PACKAGES" python3 - <<'PY'
import importlib.util
import os
from pathlib import Path
import setuptools
import torch
root = Path(os.environ['WORKSPACE_ROOT']) / 'src'
required = ['torch', 'lerobot']
for name in ('act_pkg', 'touch_pkg', 'diffusion_pkg', 'flow_pkg', 'mpc_pkg'):
    if (root / name).is_dir() or os.environ['REQUIRE_ALL_WORKSPACE_PACKAGES'] == '1':
        required.append(name)
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f'Missing Python modules: {missing}')
version = tuple(int(x) for x in setuptools.__version__.split('.')[:2])
if not (71, 0) <= version < (80, 0):
    raise SystemExit(f'Unexpected setuptools version: {setuptools.__version__}')
print(f'[imitation-entrypoint] PyTorch: {torch.__version__}; setuptools: {setuptools.__version__}')
PY
    if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
        python3 -c 'import rclpy; from cv_bridge import CvBridge; import cairo' \
            || die 'ROS Python imports failed'
        # MPC_STEP1_SMOKE: core symbolic and geometric APIs, no solver generation.
        python3 - <<'PY_MPC'
import casadi as ca
import mujoco
x = ca.SX.sym('q', 6)
assert ca.jacobian(ca.dot(x, x), x).shape == (1, 6)
assert hasattr(mujoco, 'mj_geomDistance')
print('[imitation-entrypoint] MPC dependencies ready:', ca.__version__, mujoco.__version__)
PY_MPC
    fi
}
main() {
    configure_environment
    if [[ -d "${WORKSPACE_ROOT}/external/lerobot" ]]; then
        touch "${WORKSPACE_ROOT}/external/lerobot/COLCON_IGNORE"
    fi
    if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
        source_setup "/opt/ros/${ROS_DISTRO}/setup.bash"
        source_setup "${WORKSPACE_ROOT}/install/setup.bash"
    fi
    if [[ "$INSTALL_WORKSPACE_PYTHON" == 1 ]]; then
        install_workspace_packages
    else
        log 'Skipping workspace editable installs (INSTALL_WORKSPACE_PYTHON=0)'
    fi
    verify_environment
    (( $# )) || set -- bash
    cd "$WORKSPACE_ROOT"
    log "Starting: $*"
    exec "$@"
}
main "$@"
