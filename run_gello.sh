#!/usr/bin/env bash
set -euo pipefail

#give x11 authority.
xhost +SI:localuser:root

cd gello_software

source .venv/bin/activate

python scripts/launch.py