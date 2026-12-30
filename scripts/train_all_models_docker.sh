#!/usr/bin/env bash
set -Eeuo pipefail

# Unified in-container seed training for ACT, Diffusion Policy, and Flow Matching.
# Runs directly inside the training Docker image (no host launch.py wrapper).
# Covers baseline, force-conditioned, and force-dreaming variants (9 model families).
#
# Usage (inside training Docker container):
#   ./scripts/train_all_models_docker.sh
#
# Optional environment variables:
#   SEED=0                   Random seed (default: 2)
#   OVERWRITE=1              Pass --overwrite to trainers (0 or 1, default: 1)
#   DRY_RUN=0                Pass --dry-run to validate without training (0 or 1, default: 0)
#   MAX_STEPS=10             Override training steps for smoke tests (default: full config)
#   MODELS=act,force_act,... Comma-separated subset of the 9 model families
#   LAMBDAS="0.001 0.002"    Space-separated lambda_force sweep values (default: "0.05 0.01")
#   WORKSPACE_ROOT=/workspace Override workspace directory (auto-detected by default)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${WORKSPACE_ROOT:-}" ]]; then
  ROOT="${WORKSPACE_ROOT}"
elif [[ -d "${SCRIPT_DIR}/../src" ]]; then
  ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -d "/workspace/src" ]]; then
  ROOT="/workspace"
else
  ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

SEED="${SEED:-2}"
OVERWRITE="${OVERWRITE:-1}"
DRY_RUN="${DRY_RUN:-0}"
MAX_STEPS="${MAX_STEPS:-}"
MODELS="${MODELS:-act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,flow,force_flow,force_dream_flow}"
LAMBDAS="${LAMBDAS:-0.05 0.01}"

VALID_MODELS=(
  act
  force_act
  force_dream_act
  diffusion
  force_diffusion
  force_dream_diffusion
  flow
  force_flow
  force_dream_flow
)

# --- Input validation ---------------------------------------------------------
[[ -d "${ROOT}/src" ]] || { echo "Missing workspace src directory: ${ROOT}/src" >&2; exit 2; }
[[ "${SEED}" =~ ^[0-9]+$ ]] || { echo "SEED must be a nonnegative integer: ${SEED}" >&2; exit 2; }
[[ -z "${MAX_STEPS}" || "${MAX_STEPS}" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_STEPS must be a positive integer: ${MAX_STEPS}" >&2; exit 2; }
[[ "${OVERWRITE}" =~ ^[01]$ ]] || { echo "OVERWRITE must be 0 or 1: ${OVERWRITE}" >&2; exit 2; }
[[ "${DRY_RUN}" =~ ^[01]$ ]] || { echo "DRY_RUN must be 0 or 1: ${DRY_RUN}" >&2; exit 2; }
[[ "${MODELS}" =~ ^[a-z_,]+$ ]] || { echo "Invalid MODELS list: ${MODELS}" >&2; exit 2; }
[[ "${LAMBDAS}" =~ ^[0-9.eE+\ -]+$ ]] || { echo "Invalid LAMBDAS: ${LAMBDAS}" >&2; exit 2; }

IFS=',' read -r -a requested_models <<< "${MODELS}"
for candidate in "${requested_models[@]}"; do
  valid=0
  for allowed in "${VALID_MODELS[@]}"; do
    if [[ "${candidate}" == "${allowed}" ]]; then
      valid=1
      break
    fi
  done
  if [[ "${valid}" -ne 1 ]]; then
    echo "Unknown model '${candidate}' in MODELS. Valid options: ${VALID_MODELS[*]}" >&2
    exit 2
  fi
done

for value in ${LAMBDAS}; do
  [[ "${value}" =~ ^(0|[0-9]+)(\.[0-9]+)?([eE][+-]?[0-9]+)?$ ]] || {
    echo "Invalid lambda_force value: ${value}" >&2
    exit 2
  }
done

# --- Logging & summary setup --------------------------------------------------
run_name="training_$(date +%Y%m%d_%H%M%S)_$$"
LOG_DIR="${ROOT}/outputs/training_logs/${run_name}"
mkdir -p "${LOG_DIR}"
SUMMARY="${LOG_DIR}/summary.tsv"
printf 'model\tlambda_force\tseed\tstatus\tlog\n' > "${SUMMARY}"

print_summary() {
  local exit_code=$?
  printf '\nFinal summary (%s): %s\n' "$([[ ${exit_code} -eq 0 ]] && echo 'OK' || echo "EXIT ${exit_code}")" "${SUMMARY}"
  if [[ -f "${SUMMARY}" ]]; then
    column -t -s $'\t' "${SUMMARY}" 2>/dev/null || cat "${SUMMARY}"
  fi
  return "${exit_code}"
}
trap print_summary EXIT

selected() { [[ ",${MODELS}," == *",$1,"* ]]; }

run_logged() {
  local model="$1" lambda_force="$2" suffix log status
  shift 2
  suffix="${model}"
  [[ -z "${lambda_force}" ]] || suffix="${suffix}_lambda_${lambda_force}"
  log="${LOG_DIR}/${suffix}.log"

  printf '\n===== START %s lambda=%s seed=%s =====\n' \
    "${model}" "${lambda_force:-n/a}" "${SEED}" | tee -a "${log}"

  if "$@" 2>&1 | tee -a "${log}"; then
    printf '%s\t%s\t%s\tPASS\t%s\n' "${model}" "${lambda_force:-n/a}" "${SEED}" "${log}" >> "${SUMMARY}"
  else
    status=${PIPESTATUS[0]}
    printf '%s\t%s\t%s\tFAIL(%s)\t%s\n' "${model}" "${lambda_force:-n/a}" "${SEED}" "${status}" "${log}" >> "${SUMMARY}"
    return "${status}"
  fi
}

# Build common optional CLI flags safely for set -u.
common_flags=()
[[ -z "${MAX_STEPS}" ]] || common_flags+=(--max-steps "${MAX_STEPS}")
[[ "${OVERWRITE}" != 1 ]] || common_flags+=(--overwrite)
[[ "${DRY_RUN}" != 1 ]] || common_flags+=(--dry-run)

printf 'Workspace:     %s\nTraining logs: %s\nModels:        %s\nSeed:          %s\nLambdas:       %s\nSteps:         %s\nOverwrite:     %s\nDry run:       %s\n\n' \
  "${ROOT}" "${LOG_DIR}" "${MODELS}" "${SEED}" "${LAMBDAS}" "${MAX_STEPS:-full}" "${OVERWRITE}" "${DRY_RUN}"

# Verify all four imitation-learning packages are importable inside the container.
python3 - <<'PY'
import act_pkg, diffusion_pkg, touch_pkg, flow_pkg
for module in (act_pkg, diffusion_pkg, touch_pkg, flow_pkg):
    print(module.__name__, module.__file__)
PY

cd "${ROOT}"

# --- 1. ACT family (act_pkg + touch_pkg) --------------------------------------
if selected act; then
  run_logged act '' \
    act_runner train \
    --config "${ROOT}/src/act_pkg/config/train_act.yaml" \
    --seed "${SEED}" \
    ${common_flags[@]+"${common_flags[@]}"}
fi

if selected force_act; then
  run_logged force_act '' \
    touch_runner train \
    --config "${ROOT}/src/touch_pkg/config/step7_force_act.yaml" \
    --act-config "${ROOT}/src/touch_pkg/config/train_force_act.yaml" \
    --seed "${SEED}" \
    ${common_flags[@]+"${common_flags[@]}"}
fi

if selected force_dream_act; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_act "${lambda_force}" \
      touch_runner dream-train \
      --config "${ROOT}/src/touch_pkg/config/step8_force_dreaming.yaml" \
      --lambda-force "${lambda_force}" \
      --seed "${SEED}" \
      ${common_flags[@]+"${common_flags[@]}"}
  done
fi

# --- 2. Diffusion Policy family (diffusion_pkg) -------------------------------
if selected diffusion; then
  run_logged diffusion '' \
    diffusion_runner train \
    --config "${ROOT}/src/diffusion_pkg/config/train_diffusion.yaml" \
    --seed "${SEED}" \
    ${common_flags[@]+"${common_flags[@]}"}
fi

if selected force_diffusion; then
  run_logged force_diffusion '' \
    diffusion_runner train \
    --config "${ROOT}/src/diffusion_pkg/config/train_force_diffusion.yaml" \
    --seed "${SEED}" \
    ${common_flags[@]+"${common_flags[@]}"}
fi

if selected force_dream_diffusion; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_diffusion "${lambda_force}" \
      diffusion_runner dream-train \
      --config "${ROOT}/src/diffusion_pkg/config/train_force_dreaming_diffusion.yaml" \
      --lambda-force "${lambda_force}" \
      --seed "${SEED}" \
      ${common_flags[@]+"${common_flags[@]}"}
  done
fi

# --- 3. Conditional Flow Matching family (flow_pkg) ---------------------------
if selected flow; then
  run_logged flow '' \
    flow_runner train \
    --config "${ROOT}/src/flow_pkg/config/train_baseline.yaml" \
    --seed "${SEED}" \
    ${common_flags[@]+"${common_flags[@]}"}
fi

if selected force_flow; then
  run_logged force_flow '' \
    flow_runner train \
    --config "${ROOT}/src/flow_pkg/config/train_force.yaml" \
    --seed "${SEED}" \
    ${common_flags[@]+"${common_flags[@]}"}
fi

if selected force_dream_flow; then
  for lambda_force in ${LAMBDAS}; do
    run_logged force_dream_flow "${lambda_force}" \
      flow_runner train \
      --config "${ROOT}/src/flow_pkg/config/train_force_dreaming.yaml" \
      --lambda-force "${lambda_force}" \
      --seed "${SEED}" \
      ${common_flags[@]+"${common_flags[@]}"}
  done
fi

printf '\nAll selected training runs completed.\n'
