#!/usr/bin/env bash
set -Eeuo pipefail
# Run inside the training container, not the robot runtime container.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ulimit -c 0
config="${1:-/workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml}"
exec act_runner evaluate --config "$config"
