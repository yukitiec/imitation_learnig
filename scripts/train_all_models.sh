#!/usr/bin/env bash
set -Eeuo pipefail

# Unified seed training for ACT, Diffusion Policy, and Conditional Flow Matching.
# Includes baseline, force-conditioned, and force-dreaming variants (9 families).
# Host: sudo --preserve-env=WANDB_API_KEY,HF_TOKEN ./scripts/train_all_models.sh
# Optional: SEED=0 OVERWRITE=1 KEEP_CONTAINER=0 MAX_STEPS=10
# MODELS=act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,flow,force_flow,force_dream_flow
# LAMBDAS="0.001 0.005" CONTAINER_NAME=imitation_training_all_models

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="${ROOT}/scripts/launch.py"
SEED="${SEED:-0}"
OVERWRITE="${OVERWRITE:-1}"
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"
CONTAINER_NAME="${CONTAINER_NAME:-imitation_training_all_models}"
MAX_STEPS="${MAX_STEPS:-}"
MODELS="${MODELS:-act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,flow,force_flow,force_dream_flow}"
LAMBDAS="${LAMBDAS:-0.001 0.005}"

[[ -f "${LAUNCHER}" ]] || { echo "Missing launcher: ${LAUNCHER}" >&2; exit 2; }
[[ "${SEED}" =~ ^[0-9]+$ ]] || { echo 'SEED must be nonnegative integer' >&2; exit 2; }
[[ -z "${MAX_STEPS}" || "${MAX_STEPS}" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_STEPS must be positive integer' >&2; exit 2; }
[[ "${OVERWRITE}" =~ ^[01]$ && "${KEEP_CONTAINER}" =~ ^[01]$ ]] || { echo 'OVERWRITE and KEEP_CONTAINER must be 0 or 1' >&2; exit 2; }
[[ "${CONTAINER_NAME}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo 'Invalid container name' >&2; exit 2; }
[[ "${MODELS}" =~ ^[a-z_,]+$ ]] || { echo 'Invalid MODELS list' >&2; exit 2; }
[[ "${LAMBDAS}" =~ ^[0-9.eE+\ -]+$ ]] || { echo 'Invalid LAMBDAS' >&2; exit 2; }
for value in ${LAMBDAS}; do
  [[ "${value}" =~ ^(0|[0-9]+)(\.[0-9]+)?([eE][+-]?[0-9]+)?$ ]] || { echo "Invalid lambda: ${value}" >&2; exit 2; }
done

run_name="training_$(date +%Y%m%d_%H%M%S)_$$"
log_dir="${ROOT}/outputs/training_logs/${run_name}"
mkdir -p "${log_dir}"
summary="${log_dir}/summary.tsv"
printf 'model\tlambda_force\tseed\tstatus\tlog\n' > "${summary}"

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

selected() { [[ ",${MODELS}," == *",$1,"* ]]; }
run_logged() {
  local model="$1" lambda_force="$2" suffix log status
  shift 2
  suffix="${model}"
  [[ -z "${lambda_force}" ]] || suffix="${suffix}_lambda_${lambda_force}"
  log="${LOG_DIR}/${suffix}.log"
  printf '\n===== START %s lambda=%s seed=%s =====\n' "${model}" "${lambda_force:-n/a}" "${SEED}" | tee -a "${log}"
  if "$@" 2>&1 | tee -a "${log}"; then
    printf '%s\t%s\t%s\tPASS\t%s\n' "${model}" "${lambda_force}" "${SEED}" "${log}" >> "${SUMMARY}"
  else
    status=${PIPESTATUS[0]}
    printf '%s\t%s\t%s\tFAIL(%s)\t%s\n' "${model}" "${lambda_force}" "${SEED}" "${status}" "${log}" >> "${SUMMARY}"
    return "${status}"
  fi
}

ow=()
[[ "${OVERWRITE}" != 1 ]] || ow+=(--overwrite)
steps=()
[[ -z "${MAX_STEPS}" ]] || steps+=(--max-steps "${MAX_STEPS}")

python3 - <<'PY'
import act_pkg, diffusion_pkg, touch_pkg, flow_pkg
for module in (act_pkg, diffusion_pkg, touch_pkg, flow_pkg):
    print(module.__name__, module.__file__)
PY

if selected act; then
  run_logged act '' act_runner train --config /workspace/src/act_pkg/config/train_act.yaml --seed "${SEED}" "${steps[@]}" "${ow[@]}"
fi
if selected force_act; then
  run_logged force_act '' touch_runner train --config /workspace/src/touch_pkg/config/step7_force_act.yaml --act-config /workspace/src/touch_pkg/config/train_force_act.yaml --seed "${SEED}" "${steps[@]}" "${ow[@]}"
fi
if selected force_dream_act; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_act "${lambda_force}" touch_runner dream-train --config /workspace/src/touch_pkg/config/step8_force_dreaming.yaml --lambda-force "${lambda_force}" --seed "${SEED}" "${steps[@]}" "${ow[@]}"
  done
fi
if selected diffusion; then
  run_logged diffusion '' diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml --seed "${SEED}" "${steps[@]}" "${ow[@]}"
fi
if selected force_diffusion; then
  run_logged force_diffusion '' diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_force_diffusion.yaml --seed "${SEED}" "${steps[@]}" "${ow[@]}"
fi
if selected force_dream_diffusion; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_diffusion "${lambda_force}" diffusion_runner dream-train --config /workspace/src/diffusion_pkg/config/train_force_dreaming_diffusion.yaml --lambda-force "${lambda_force}" --seed "${SEED}" "${steps[@]}" "${ow[@]}"
  done
fi
if selected flow; then
  run_logged flow '' flow_runner train --config /workspace/src/flow_pkg/config/train_baseline.yaml --seed "${SEED}" "${steps[@]}" "${ow[@]}"
fi
if selected force_flow; then
  run_logged force_flow '' flow_runner train --config /workspace/src/flow_pkg/config/train_force.yaml --seed "${SEED}" "${steps[@]}" "${ow[@]}"
fi
if selected force_dream_flow; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_flow "${lambda_force}" flow_runner train --config /workspace/src/flow_pkg/config/train_force_dreaming.yaml --lambda-force "${lambda_force}" --seed "${SEED}" "${steps[@]}" "${ow[@]}"
  done
fi
printf '\nAll selected training runs completed.\n'
column -t -s $'\t' "${SUMMARY}" 2>/dev/null || cat "${SUMMARY}"
INNER

python3 - "${inner_script}" "${SEED}" "${OVERWRITE}" "${MAX_STEPS}" "${MODELS}" "${LAMBDAS}" "/workspace/outputs/training_logs/${run_name}" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text(encoding='utf-8')
for key, value in zip(('SEED','OVERWRITE','MAX_STEPS','MODELS','LAMBDAS','LOG_DIR'),sys.argv[2:],strict=True):
    if any(char in value for char in ('\n','\r','"','\\','$','`')):
        raise ValueError(f'Invalid character in {key}')
    text = text.replace(f'__{key}__', value)
path.write_text(text, encoding='utf-8')
PY
chmod +x "${inner_script}"
launch_args=(training --name "${CONTAINER_NAME}" --replace)
[[ "${KEEP_CONTAINER}" != 1 ]] || launch_args+=(--keep)
printf 'Training logs: %s\nModels: %s\nSeed: %s\nLambdas: %s\nSteps: %s\n' "${log_dir}" "${MODELS}" "${SEED}" "${LAMBDAS}" "${MAX_STEPS:-full}"
cd "${ROOT}"
python3 "${LAUNCHER}" "${launch_args[@]}" -- bash "/workspace/outputs/training_logs/${run_name}/run_inside_container.sh"
printf '\nFinal summary: %s\n' "${summary}"
column -t -s $'\t' "${summary}" 2>/dev/null || cat "${summary}"
