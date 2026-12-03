#!/bin/bash

SESSION=gello

tmux kill-session -t ${SESSION} 2>/dev/null

# Create first pane
tmux new-session -d -s ${SESSION}

tmux send-keys -t ${SESSION}:0.0 \
'cd ~/batting_ws && ./run_gello.sh' C-m

# Create remaining panes
tmux split-window -h -p 50 \
    'cd ~/batting_ws && docker exec -it gello_yuki bash'

tmux split-window -v -p 50 -t ${SESSION}:0.0 \
    'cd ~/batting_ws && docker exec -it gello_yuki bash'

tmux split-window -v -p 50 -t ${SESSION}:0.1 \
    'cd ~/batting_ws && docker exec -it gello_yuki bash'

tmux select-layout -t ${SESSION}:0 tiled

tmux set-hook -t ${SESSION} client-resized \
'select-layout -t gello:0 tiled'

# Give docker shells time to start
sleep 2

# Source ROS in each docker pane
for pane in 1 2 3; do
    tmux send-keys -t ${SESSION}:0.${pane} \
'source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash' C-m
done

# Important: disable synchronize-panes if enabled
tmux setw -t ${SESSION}:0 synchronize-panes off

# Select pane 1
tmux select-pane -t ${SESSION}:0.1

tmux attach-session -t ${SESSION}