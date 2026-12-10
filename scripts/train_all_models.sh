#!/usr/bin/env bash
set -Eeuo pipefail

# Unified seed-0 training launcher for:
#   1. Baseline ACT
#   2. Force-conditioned ACT
#   3. Force-dreaming ACT, lambda_F in {0.01, 0.05, 0.1}
#   4. Baseline Diffusion Policy
#   5. Force-conditioned Diffusion Policy
#   6. Force-dreaming Diffusion Policy, lambda_F in {0.01, 0.05, 0.1}
#
# Run from the host:
#   ./scripts/train_all_models.sh
#
# Optional environment variables:
#   SEED=0
#   OVERWRITE=1
#   KEEP_CONTAINER=0
#   CONTAINER_NAME=imitation_training_all_models
#   MAX_STEPS=10               # smoke test; omit for full training
#   MODELS=act,force_act       # comma-separated subset
#   LAMBDAS="0.01 0.05 0.1"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="${ROOT}/scripts/launch.py"
SEED="${SEED:-0}"
OVERWRITE="${OVERWRITE:-1}"
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"
CONTAINER_NAME="${CONTAINER_NAME:-imitation_training_all_models}"
MAX_STEPS="${MAX_STEPS:-}"
MODELS="${MODELS:-act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion}"
LAMBDAS="${LAMBDAS:-0.01 0.05 0.1}"

if [[ ! -f "${LAUNCHER}" ]]; then
  printf 'ERROR: launcher not found: %s\n' "${LAUNCHER}" >&2
  exit 2
fi
if ! [[ "${SEED}" =~ ^[0-9]+$ ]]; then
  printf 'ERROR: SEED must be a non-negative integer, got: %s\n' "${SEED}" >&2
  exit 2
fi
if [[ -n "${MAX_STEPS}" ]] && ! [[ "${MAX_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'ERROR: MAX_STEPS must be a positive integer, got: %s\n' "${MAX_STEPS}" >&2
  exit 2
fi

selected() {
  local name="$1"
  [[ ",${MODELS}," == *",${name},"* ]]
}

run_name="training_$(date +%Y%m%d_%H%M%S)"
log_dir="${ROOT}/outputs/training_logs/${run_name}"
mkdir -p "${log_dir}"
summary="${log_dir}/summary.tsv"
printf 'model\tlambda_force\tseed\tstatus\tlog\n' > "${summary}"

common_overwrite=()
if [[ "${OVERWRITE}" == "1" ]]; then
  common_overwrite+=(--overwrite)
fi
common_steps=()
if [[ -n "${MAX_STEPS}" ]]; then
  common_steps+=(--max-steps "${MAX_STEPS}")
fi

# Build one command script that runs inside one training container. A single
# container avoids reinstalling editable packages and reinitializing CUDA for
# every model. Each run is logged separately and failure stops the sequence.
inner_script="${log_dir}/run_inside_container.sh"
cat > "${inner_script}" <<'INNER'
#!/usr/bin/env bash
set -Eeuo pipefail

SEED="__SEED__"
OVERWRITE="__OVERWRITE__"
MAX_STEPS="__MAX_STEPS__"
MODELS="__MODELS__"
LAMBDAS="__LAMBDAS__"
LOG_DIR="__LOG_DIR__"
SUMMARY="${LOG_DIR}/summary.tsv"

selected() {
  local name="$1"
  [[ ",${MODELS}," == *",${name},"* ]]
}

run_logged() {
  local model="$1"
  local lambda_force="$2"
  shift 2
  local suffix="${model}"
  if [[ -n "${lambda_force}" ]]; then
    suffix="${suffix}_lambda_${lambda_force}"
  fi
  local log="${LOG_DIR}/${suffix}.log"
  printf '\n===== START %s lambda=%s seed=%s =====\n' "${model}" "${lambda_force:-n/a}" "${SEED}" | tee -a "${log}"
  if "$@" 2>&1 | tee -a "${log}"; then
    printf '%s\t%s\t%s\tPASS\t%s\n' "${model}" "${lambda_force:-}" "${SEED}" "${log}" >> "${SUMMARY}"
  else
    local status=${PIPESTATUS[0]}
    printf '%s\t%s\t%s\tFAIL(%s)\t%s\n' "${model}" "${lambda_force:-}" "${SEED}" "${status}" "${log}" >> "${SUMMARY}"
    return "${status}"
  fi
}

ow=()
[[ "${OVERWRITE}" == "1" ]] && ow+=(--overwrite)
steps=()
[[ -n "${MAX_STEPS}" ]] && steps+=(--max-steps "${MAX_STEPS}")

printf 'Python package preflight\n'
python3 - <<'PY'
import act_pkg
import diffusion_pkg
import touch_pkg
print("act_pkg:", act_pkg.__file__)
print("touch_pkg:", touch_pkg.__file__)
print("diffusion_pkg:", diffusion_pkg.__file__)
PY

if selected act; then
  run_logged act "" \
    act_runner train \
    --config /workspace/src/act_pkg/config/train_act.yaml \
    --seed "${SEED}" \
    "${steps[@]}" \
    "${ow[@]}"
fi

if selected force_act; then
  run_logged force_act "" \
    touch_runner train \
    --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
    --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
    --seed "${SEED}" \
    "${steps[@]}" \
    "${ow[@]}"
fi

if selected force_dream_act; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_act "${lambda_force}" \
      touch_runner dream-train \
      --config /workspace/src/touch_pkg/config/step8_force_dreaming.yaml \
      --lambda-force "${lambda_force}" \
      --seed "${SEED}" \
      "${steps[@]}" \
      "${ow[@]}"
  done
fi

if selected diffusion; then
  run_logged diffusion "" \
    diffusion_runner train \
    --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml \
    --seed "${SEED}" \
    "${steps[@]}" \
    "${ow[@]}"
fi

if selected force_diffusion; then
  run_logged force_diffusion "" \
    diffusion_runner train \
    --config /workspace/src/diffusion_pkg/config/train_force_diffusion.yaml \
    --seed "${SEED}" \
    "${steps[@]}" \
    "${ow[@]}"
fi

if selected force_dream_diffusion; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_diffusion "${lambda_force}" \
      diffusion_runner dream-train \
      --config /workspace/src/diffusion_pkg/config/train_force_dreaming_diffusion.yaml \
      --lambda-force "${lambda_force}" \
      --seed "${SEED}" \
      "${steps[@]}" \
      "${ow[@]}"
  done
fi

printf '\nAll selected training runs completed.\n'
column -t -s $'\t' "${SUMMARY}" 2>/dev/null || cat "${SUMMARY}"
INNER

# Safely replace placeholders. Values are controlled by this script and paths
# are workspace-local; slash delimiters are avoided for LOG_DIR.
python3 - "${inner_script}" "${SEED}" "${OVERWRITE}" "${MAX_STEPS}" "${MODELS}" "${LAMBDAS}" "/workspace/outputs/training_logs/${run_name}" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text()
keys = ("SEED", "OVERWRITE", "MAX_STEPS", "MODELS", "LAMBDAS", "LOG_DIR")
for key, value in zip(keys, sys.argv[2:], strict=True):
    if "\n" in value:
        raise ValueError(f"Invalid newline in {key}")
    text = text.replace(f"__{key}__", value)
path.write_text(text)
PY
chmod +x "${inner_script}"

launch_args=(training --name "${CONTAINER_NAME}" --replace)
if [[ "${KEEP_CONTAINER}" == "1" ]]; then
  launch_args+=(--keep)
fi

printf 'Training log directory: %s\n' "${log_dir}"
printf 'Selected models: %s\n' "${MODELS}"
printf 'Seed: %s\n' "${SEED}"
printf 'Lambda values: %s\n' "${LAMBDAS}"
printf 'Max steps: %s\n' "${MAX_STEPS:-full training}"

cd "${ROOT}"
python3 "${LAUNCHER}" "${launch_args[@]}" -- \
  bash "/workspace/outputs/training_logs/${run_name}/run_inside_container.sh"

printf '\nFinal summary: %s\n' "${summary}"
column -t -s $'\t' "${summary}" 2>/dev/null || cat "${summary}"
