#!/usr/bin/env bash
set -Eeuo pipefail

readonly SESSION="${GELLO_TMUX_SESSION:-gello}"
readonly WINDOW_NAME="gello"
readonly CONTAINER_NAME="${GELLO_CONTAINER_NAME:-gello_yuki}"
readonly HOST_WORKSPACE="${GELLO_HOST_WORKSPACE:-${HOME}/batting_ws}"
readonly RUN_SCRIPT="${HOST_WORKSPACE}/run_gello.sh"
readonly ROS_SETUP="/opt/ros/humble/setup.bash"
readonly WORKSPACE_SETUP="/gello/ros2_ws/install/setup.bash"
readonly CONTAINER_TIMEOUT_SEC="${GELLO_CONTAINER_TIMEOUT_SEC:-60}"

log() {
  printf '[start-gello-tmux] %s\n' "$*"
}

fail() {
  printf '[start-gello-tmux] ERROR: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "Required command not found: $1"
}

require_command tmux
require_command docker
[[ -x "${RUN_SCRIPT}" ]] || fail "Launch script is missing or not executable: ${RUN_SCRIPT}"
[[ "${CONTAINER_TIMEOUT_SEC}" =~ ^[0-9]+$ ]] || fail "GELLO_CONTAINER_TIMEOUT_SEC must be an integer"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  log "Removing existing tmux session: ${SESSION}"
  tmux kill-session -t "${SESSION}"
fi

# A detached tmux session otherwise starts with a small default geometry,
# commonly 80x24. Six panes cannot always be created within that geometry,
# which causes: "no space for new pane".
# Give the detached window a large virtual size before splitting it.
tmux new-session \
  -d \
  -x 240 \
  -y 60 \
  -s "${SESSION}" \
  -n "${WINDOW_NAME}"

readonly WINDOW_TARGET="${SESSION}:${WINDOW_NAME}"

# Capture stable tmux pane IDs. Pane indices can be renumbered after splits,
# whereas IDs such as %0 and %1 remain stable for the life of each pane.
PANE_DOCKER="$(tmux display-message -p -t "${WINDOW_TARGET}.0" '#{pane_id}')"
PANE_UR="$(tmux split-window -h -p 50 -t "${PANE_DOCKER}" -P -F '#{pane_id}')"

# Split each column into three equal-height rows:
# first 1/3 + 2/3, then divide the 2/3 pane in half.
PANE_GELLO="$(tmux split-window -v -p 67 -t "${PANE_DOCKER}" -P -F '#{pane_id}')"
PANE_SERVICES="$(tmux split-window -v -p 50 -t "${PANE_GELLO}" -P -F '#{pane_id}')"

PANE_SAFETY="$(tmux split-window -v -p 67 -t "${PANE_UR}" -P -F '#{pane_id}')"
PANE_CAMERA="$(tmux split-window -v -p 50 -t "${PANE_SAFETY}" -P -F '#{pane_id}')"

# Keep accidental broadcast typing disabled.
tmux set-window-option -t "${WINDOW_TARGET}" synchronize-panes off

# Show stable role labels on pane borders.
tmux set-option -t "${SESSION}" pane-border-status top
tmux set-option -t "${SESSION}" pane-border-format ' #{pane_index}: #{pane_title} '

tmux select-pane -t "${PANE_DOCKER}" -T "Docker container"
tmux select-pane -t "${PANE_UR}" -T "UR driver"
tmux select-pane -t "${PANE_GELLO}" -T "GELLO publisher"
tmux select-pane -t "${PANE_SAFETY}" -T "Safety controller"
tmux select-pane -t "${PANE_SERVICES}" -T "Services / monitoring"
tmux select-pane -t "${PANE_CAMERA}" -T "Camera / logger"

# Pane 0 owns the interactive docker run command.
tmux send-keys \
  -t "${PANE_DOCKER}" \
  "cd '${HOST_WORKSPACE}' && exec '${RUN_SCRIPT}'" \
  C-m

# Prepare a shell-safe command for all panes that enter the running container.
# ROS-generated setup files can reference unset variables, so nounset is
# disabled while they are sourced.
read -r -d '' CONTAINER_COMMAND <<EOF || true
set -eo pipefail

echo "Waiting for Docker container: ${CONTAINER_NAME}"
deadline=\$((SECONDS + ${CONTAINER_TIMEOUT_SEC}))

until [[ "\$(docker inspect --format '{{.State.Running}}' '${CONTAINER_NAME}' 2>/dev/null || true)" == "true" ]]; do
  if (( SECONDS >= deadline )); then
    echo "Error: timed out after ${CONTAINER_TIMEOUT_SEC}s waiting for ${CONTAINER_NAME}" >&2
    exec bash
  fi
  sleep 1
done

echo "Entering ${CONTAINER_NAME}..."
exec docker exec -it '${CONTAINER_NAME}' bash -lc '
  set -eo pipefail
  set +u
  source "${ROS_SETUP}"
  if [[ -f "${WORKSPACE_SETUP}" ]]; then
    source "${WORKSPACE_SETUP}"
  else
    echo "Warning: ROS workspace setup is missing: ${WORKSPACE_SETUP}" >&2
  fi
  set -u
  cd /gello
  exec bash
'
EOF

for pane_id in \
  "${PANE_UR}" \
  "${PANE_GELLO}" \
  "${PANE_SAFETY}" \
  "${PANE_SERVICES}" \
  "${PANE_CAMERA}"
do
  tmux send-keys -t "${pane_id}" "${CONTAINER_COMMAND}" C-m
done

# Select the UR-driver pane as the initial working pane.
tmux select-pane -t "${PANE_UR}"

log "Created a 2-column x 3-row tmux workspace in session '${SESSION}'."
log "Attach later with: tmux attach-session -t ${SESSION}"
exec tmux attach-session -t "${SESSION}"
