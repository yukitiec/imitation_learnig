#!/bin/bash

SESSION=gello

# Kill old session
tmux kill-session -t ${SESSION} 2>/dev/null

# Create session
tmux new-session -d -s ${SESSION}

# ------------------------------------------------------------------
# Create a TRUE 2x2 layout
# ------------------------------------------------------------------

# Split pane 0 -> pane 1
tmux split-window -h -p 50 -t ${SESSION}:0.0

# Split pane 0 -> pane 2
tmux split-window -v -p 50 -t ${SESSION}:0.0

# Split pane 1 -> pane 3
tmux split-window -v -p 50 -t ${SESSION}:0.1

# Equalize
tmux select-layout -t ${SESSION}:0 tiled

# Keep equal on resize
tmux set-hook -t ${SESSION} client-resized \
'select-layout -t '"${SESSION}"':0 tiled'

# ------------------------------------------------------------------
# Pane 0
# ------------------------------------------------------------------

tmux send-keys -t ${SESSION}:0.0 \
'cd ~/batting_ws && ./run_gello.sh' C-m

sleep 2

# ------------------------------------------------------------------
# Common docker command
# ------------------------------------------------------------------

COMMON='cd ~/batting_ws && docker exec -it gello_yuki bash'

# ------------------------------------------------------------------
# Panes 1,2,3
# ------------------------------------------------------------------

tmux send-keys -t ${SESSION}:0.1 "$COMMON" C-m
tmux send-keys -t ${SESSION}:0.2 "$COMMON" C-m
tmux send-keys -t ${SESSION}:0.3 "$COMMON" C-m

sleep 2

for pane in 1 2 3
do
    tmux send-keys -t ${SESSION}:0.${pane} \
'source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash' C-m
done

# Disable accidental broadcast typing
tmux setw -t ${SESSION}:0 synchronize-panes off

# Select pane 1
tmux select-pane -t ${SESSION}:0.1

# Attach
tmux attach-session -t ${SESSION}