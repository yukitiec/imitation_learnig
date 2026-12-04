#!/usr/bin/env bash
set -euo pipefail

SESSION="gello"
WINDOW="0"
CONTAINER_NAME="${GELLO_CONTAINER_NAME:-gello_yuki}"

HOST_WORKSPACE="${HOME}/batting_ws"
RUN_SCRIPT="${HOST_WORKSPACE}/run_gello.sh"

ROS_SETUP="/opt/ros/humble/setup.bash"
WORKSPACE_SETUP="/gello/ros2_ws/install/setup.bash"

# Seconds to wait for the Docker container to become available.
CONTAINER_TIMEOUT_SEC=60


# =============================================================================
# Validation
# =============================================================================

if ! command -v tmux >/dev/null 2>&1; then
    echo "Error: tmux is not installed."
    echo "Install it with: sudo apt-get install tmux"
    exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
    echo "Error: docker is not installed or is not in PATH."
    exit 1
fi

if [[ ! -x "${RUN_SCRIPT}" ]]; then
    echo "Error: GELLO launch script is missing or not executable:"
    echo "  ${RUN_SCRIPT}"
    echo
    echo "Fix with:"
    echo "  chmod +x ${RUN_SCRIPT}"
    exit 1
fi


# =============================================================================
# Remove an old tmux session
# =============================================================================

if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "Removing existing tmux session: ${SESSION}"
    tmux kill-session -t "${SESSION}"
fi


# =============================================================================
# Create six panes
#
# The tiled layout normally becomes:
#
#   +----------------------+----------------------+
#   | Pane 0               | Pane 1               |
#   +----------------------+----------------------+
#   | Pane 2               | Pane 3               |
#   +----------------------+----------------------+
#   | Pane 4               | Pane 5               |
#   +----------------------+----------------------+
#
# Pane numbering can depend on tmux configuration, so all commands below use
# the pane indices reported after applying the tiled layout.
# =============================================================================

tmux new-session \
    -d \
    -s "${SESSION}" \
    -n "gello"

# Pane 0 -> panes 0 and 1.
tmux split-window \
    -h \
    -p 50 \
    -t "${SESSION}:${WINDOW}.0"

# Add four more panes.
tmux split-window \
    -v \
    -t "${SESSION}:${WINDOW}.0"

tmux split-window \
    -v \
    -t "${SESSION}:${WINDOW}.1"

tmux split-window \
    -v \
    -t "${SESSION}:${WINDOW}.2"

tmux split-window \
    -v \
    -t "${SESSION}:${WINDOW}.3"

# Arrange the six panes as evenly as possible.
tmux select-layout \
    -t "${SESSION}:${WINDOW}" \
    tiled

# Reapply equal sizing whenever the terminal is resized.
tmux set-hook \
    -t "${SESSION}" \
    client-resized \
    "select-layout -t ${SESSION}:${WINDOW} tiled"

# Prevent accidental input broadcast.
tmux set-window-option \
    -t "${SESSION}:${WINDOW}" \
    synchronize-panes \
    off

# Enable pane-border labels.
tmux set-option \
    -t "${SESSION}" \
    pane-border-status \
    top

tmux set-option \
    -t "${SESSION}" \
    pane-border-format \
    " #{pane_index}: #{pane_title} "


# =============================================================================
# Pane 0: start the Docker container
# =============================================================================

tmux select-pane \
    -t "${SESSION}:${WINDOW}.0" \
    -T "Docker container"

tmux send-keys \
    -t "${SESSION}:${WINDOW}.0" \
    "cd '${HOST_WORKSPACE}' && '${RUN_SCRIPT}'" \
    C-m


# =============================================================================
# Panes 1-5: wait for the container, enter it, and source ROS
# =============================================================================

CONTAINER_COMMAND=$(cat <<EOF
echo "Waiting for Docker container: ${CONTAINER_NAME}"

deadline=\$((SECONDS + ${CONTAINER_TIMEOUT_SEC}))

until docker inspect \
    --format '{{.State.Running}}' \
    '${CONTAINER_NAME}' \
    2>/dev/null | grep -q '^true\$'
do
    if (( SECONDS >= deadline )); then
        echo "Error: timed out waiting for ${CONTAINER_NAME}"
        exec bash
    fi

    sleep 1
done

echo "Entering ${CONTAINER_NAME}..."

docker exec -it \
    '${CONTAINER_NAME}' \
    bash -lc '
        source "${ROS_SETUP}"

        if [[ -f "${WORKSPACE_SETUP}" ]]; then
            source "${WORKSPACE_SETUP}"
        else
            echo "Warning: ROS workspace has not been built:"
            echo "  ${WORKSPACE_SETUP}"
        fi

        cd /gello
        exec bash
    '
EOF
)

for pane in 1 2 3 4 5; do
    tmux send-keys \
        -t "${SESSION}:${WINDOW}.${pane}" \
        "${CONTAINER_COMMAND}" \
        C-m
done


# =============================================================================
# Pane titles
# =============================================================================

tmux select-pane \
    -t "${SESSION}:${WINDOW}.1" \
    -T "UR driver"

tmux select-pane \
    -t "${SESSION}:${WINDOW}.2" \
    -T "GELLO publisher"

tmux select-pane \
    -t "${SESSION}:${WINDOW}.3" \
    -T "Safety controller"

tmux select-pane \
    -t "${SESSION}:${WINDOW}.4" \
    -T "Services and monitoring"

tmux select-pane \
    -t "${SESSION}:${WINDOW}.5" \
    -T "Camera and logger"


# =============================================================================
# Select the UR-driver pane and attach
# =============================================================================

tmux select-pane \
    -t "${SESSION}:${WINDOW}.1"

tmux attach-session \
    -t "${SESSION}"