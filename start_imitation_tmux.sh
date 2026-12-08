#!/usr/bin/env bash
set -Eeuo pipefail

readonly SESSION="${IMITATION_TMUX_SESSION:-imitation}"
readonly WINDOW_NAME="runtime"
readonly CONTAINER_NAME="${IMITATION_CONTAINER_NAME:-imitation_runtime_yuki}"
readonly HOST_WORKSPACE="${IMITATION_HOST_WORKSPACE:-${HOME}/imitation_ws}"
readonly RUN_SCRIPT="${HOST_WORKSPACE}/run_imitation.sh"
readonly ROS_SETUP="/opt/ros/humble/setup.bash"
readonly WORKSPACE_SETUP="/workspace/install/setup.bash"
readonly CONTAINER_TIMEOUT_SEC="${IMITATION_CONTAINER_TIMEOUT_SEC:-60}"

log() { printf '[start-imitation-tmux] %s\n' "$*"; }
fail() { printf '[start-imitation-tmux] ERROR: %s\n' "$*" >&2; exit 1; }
require_command() { command -v "$1" >/dev/null 2>&1 || fail "Required command not found: $1"; }

require_command tmux
require_command docker
[[ -x "${RUN_SCRIPT}" ]] || fail "Missing executable: ${RUN_SCRIPT}"
[[ "${CONTAINER_TIMEOUT_SEC}" =~ ^[0-9]+$ ]] || fail "Timeout must be an integer"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  log "Removing existing session: ${SESSION}"
  tmux kill-session -t "${SESSION}"
fi

tmux new-session -d -x 240 -y 60 -s "${SESSION}" -n "${WINDOW_NAME}"
readonly WINDOW_TARGET="${SESSION}:${WINDOW_NAME}"
PANE_DOCKER="$(tmux display-message -p -t "${WINDOW_TARGET}.0" '#{pane_id}')"
PANE_UR="$(tmux split-window -h -p 50 -t "${PANE_DOCKER}" -P -F '#{pane_id}')"
PANE_INFERENCE="$(tmux split-window -v -p 67 -t "${PANE_DOCKER}" -P -F '#{pane_id}')"
PANE_FILTER="$(tmux split-window -v -p 50 -t "${PANE_INFERENCE}" -P -F '#{pane_id}')"
PANE_MONITOR="$(tmux split-window -v -p 67 -t "${PANE_UR}" -P -F '#{pane_id}')"
PANE_CAMERA="$(tmux split-window -v -p 50 -t "${PANE_MONITOR}" -P -F '#{pane_id}')"

tmux set-window-option -t "${WINDOW_TARGET}" synchronize-panes off
tmux set-option -t "${SESSION}" pane-border-status top
tmux set-option -t "${SESSION}" pane-border-format ' #{pane_index}: #{pane_title} '
tmux select-pane -t "${PANE_DOCKER}" -T "Runtime container"
tmux select-pane -t "${PANE_UR}" -T "UR driver"
tmux select-pane -t "${PANE_INFERENCE}" -T "ACT inference"
tmux select-pane -t "${PANE_FILTER}" -T "Command filter"
tmux select-pane -t "${PANE_MONITOR}" -T "Services / monitoring"
tmux select-pane -t "${PANE_CAMERA}" -T "Camera / logger"

tmux send-keys -t "${PANE_DOCKER}" "cd '${HOST_WORKSPACE}' && exec '${RUN_SCRIPT}'" C-m

read -r -d '' ENTER_CONTAINER <<EOF || true
set -eo pipefail
echo 'Waiting for ${CONTAINER_NAME}...'
deadline=\$((SECONDS + ${CONTAINER_TIMEOUT_SEC}))
until [[ "\$(docker inspect --format '{{.State.Running}}' '${CONTAINER_NAME}' 2>/dev/null || true)" == true ]]; do
  if (( SECONDS >= deadline )); then
    echo 'Timed out waiting for ${CONTAINER_NAME}' >&2
    exec bash
  fi
  sleep 1
done
exec docker exec -it '${CONTAINER_NAME}' bash -lc '
  set -eo pipefail
  set +u
  source "${ROS_SETUP}"
  if [[ -f "${WORKSPACE_SETUP}" ]]; then source "${WORKSPACE_SETUP}"; else echo "Missing ${WORKSPACE_SETUP}" >&2; fi
  set -u
  cd /workspace
  exec bash
'
EOF

for pane in "${PANE_UR}" "${PANE_INFERENCE}" "${PANE_FILTER}" "${PANE_MONITOR}" "${PANE_CAMERA}"; do
  tmux send-keys -t "${pane}" "${ENTER_CONTAINER}" C-m
done

tmux select-pane -t "${PANE_UR}"
log "Created session '${SESSION}'. Attach with: tmux attach -t ${SESSION}"
exec tmux attach-session -t "${SESSION}"
