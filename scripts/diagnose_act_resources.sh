#!/usr/bin/env bash
set -u
printf '=== Memory ===\n'; free -h
printf '\n=== Cgroup memory ===\n'
for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.events; do
  if [[ -r "$f" ]]; then echo "$f"; cat "$f"; fi
done
printf '\n=== Swap ===\n'; swapon --show || true
printf '\n=== Shared memory ===\n'; df -h /dev/shm || true
printf '\n=== GPU ===\n'; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true
printf '\n=== Checkpoint ===\n'; du -sh /workspace/outputs/act/batting_v1/seed_0/checkpoints/best 2>/dev/null || true
printf '\n=== Kernel OOM (may need host privileges) ===\n'; dmesg 2>/dev/null | grep -Ei 'out of memory|killed process|oom-kill' | tail -n 12 || true
