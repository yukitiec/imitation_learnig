#!/usr/bin/env bash
set -Eeuo pipefail

# Unified offline evaluation launcher for six model families.
# Run from the host:
#   ./scripts/eval_all_models.sh
# If Docker requires sudo:
#   sudo --preserve-env=WANDB_API_KEY,HF_TOKEN ./scripts/eval_all_models.sh
#
# Optional environment variables:
#   MODELS=act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion
#   KEEP_CONTAINER=0
#   CONTINUE_ON_ERROR=0
#   CONTAINER_NAME=imitation_training_eval_all_models

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="${ROOT}/scripts/launch.py"
MODELS="${MODELS:-act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion}"
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
CONTAINER_NAME="${CONTAINER_NAME:-imitation_training_eval_all_models}"

if [[ ! -f "${LAUNCHER}" ]]; then
  printf 'ERROR: launcher not found: %s\n' "${LAUNCHER}" >&2
  exit 2
fi
if [[ "${KEEP_CONTAINER}" != "0" && "${KEEP_CONTAINER}" != "1" ]]; then
  printf 'ERROR: KEEP_CONTAINER must be 0 or 1\n' >&2
  exit 2
fi
if [[ "${CONTINUE_ON_ERROR}" != "0" && "${CONTINUE_ON_ERROR}" != "1" ]]; then
  printf 'ERROR: CONTINUE_ON_ERROR must be 0 or 1\n' >&2
  exit 2
fi

run_name="evaluation_$(date +%Y%m%d_%H%M%S)"
log_dir="${ROOT}/outputs/evaluation_logs/${run_name}"
mkdir -p "${log_dir}"
summary="${log_dir}/summary.tsv"
printf 'model\tstatus\tduration_sec\tlog\n' > "${summary}"

inner_script="${log_dir}/run_inside_container.sh"
cat > "${inner_script}" <<'INNER'
#!/usr/bin/env bash
set -Eeuo pipefail

MODELS="__MODELS__"
CONTINUE_ON_ERROR="__CONTINUE_ON_ERROR__"
LOG_DIR="__LOG_DIR__"
SUMMARY="${LOG_DIR}/summary.tsv"
FAILURES=0

selected() {
  local name="$1"
  [[ ",${MODELS}," == *",${name},"* ]]
}

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    printf 'ERROR: required config not found: %s\n' "${path}" >&2
    return 2
  fi
}

run_logged() {
  local model="$1"
  shift
  local log="${LOG_DIR}/${model}.log"
  local started ended duration status
  started="$(date +%s)"
  printf '\n===== START EVALUATION %s =====\n' "${model}" | tee -a "${log}"
  if "$@" 2>&1 | tee -a "${log}"; then
    status="PASS"
  else
    local command_status=${PIPESTATUS[0]}
    status="FAIL(${command_status})"
    FAILURES=$((FAILURES + 1))
  fi
  ended="$(date +%s)"
  duration=$((ended - started))
  printf '%s\t%s\t%s\t%s\n' "${model}" "${status}" "${duration}" "${log}" >> "${SUMMARY}"
  printf '===== END EVALUATION %s: %s (%ss) =====\n' "${model}" "${status}" "${duration}" | tee -a "${log}"
  if [[ "${status}" != "PASS" && "${CONTINUE_ON_ERROR}" != "1" ]]; then
    return 1
  fi
}

printf 'Python package and command preflight\n'
python3 - <<'PY'
import importlib.util
import shutil

requirements = {
    "act_pkg": "act_runner",
    "touch_pkg": "touch_runner",
    "diffusion_pkg": "diffusion_runner",
}
for package, command in requirements.items():
    spec = importlib.util.find_spec(package)
    if spec is None:
        raise SystemExit(f"Missing Python package: {package}")
    executable = shutil.which(command)
    if executable is None:
        raise SystemExit(f"Missing command: {command}")
    print(package, "locations:", list(spec.submodule_search_locations or []))
    print(command, "executable:", executable)
PY

if selected act; then
  config=/workspace/src/act_pkg/config/evaluate_act.yaml
  require_file "${config}"
  run_logged act \
    act_runner evaluate \
    --config "${config}"
fi

if selected force_act; then
  config=/workspace/src/touch_pkg/config/evaluate_force_act.yaml
  dataset_config=/workspace/src/touch_pkg/config/dataset_force_act.yaml
  step7_config=/workspace/src/touch_pkg/config/step7_force_act.yaml
  require_file "${config}"; require_file "${dataset_config}"; require_file "${step7_config}"
  run_logged force_act \
    touch_runner evaluate \
    --config "${config}" \
    --dataset-config "${dataset_config}" \
    --step7-config "${step7_config}"
fi

if selected force_dream_act; then
  config=/workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml
  dataset_config=/workspace/src/touch_pkg/config/dataset_force_act.yaml
  step7_config=/workspace/src/touch_pkg/config/step7_force_act.yaml
  require_file "${config}"; require_file "${dataset_config}"; require_file "${step7_config}"
  run_logged force_dream_act \
    touch_runner evaluate \
    --config "${config}" \
    --dataset-config "${dataset_config}" \
    --step7-config "${step7_config}"
fi

if selected diffusion; then
  config=/workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml
  require_file "${config}"
  run_logged diffusion \
    diffusion_runner evaluate \
    --config "${config}"
fi

if selected force_diffusion; then
  config=/workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml
  require_file "${config}"
  run_logged force_diffusion \
    diffusion_runner evaluate \
    --config "${config}"
fi

if selected force_dream_diffusion; then
  config=/workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
  require_file "${config}"
  run_logged force_dream_diffusion \
    diffusion_runner evaluate \
    --config "${config}"
fi

printf '\nEvaluation summary\n'
column -t -s $'\t' "${SUMMARY}" 2>/dev/null || cat "${SUMMARY}"
if (( FAILURES > 0 )); then
  printf 'ERROR: %s evaluation(s) failed.\n' "${FAILURES}" >&2
  exit 1
fi
INNER

python3 - "${inner_script}" "${MODELS}" "${CONTINUE_ON_ERROR}" "/workspace/outputs/evaluation_logs/${run_name}" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
for key, value in zip(
    ("MODELS", "CONTINUE_ON_ERROR", "LOG_DIR"),
    sys.argv[2:],
    strict=True,
):
    if "\n" in value:
        raise ValueError(f"Invalid newline in {key}")
    text = text.replace(f"__{key}__", value)
path.write_text(text, encoding="utf-8")
PY
chmod +x "${inner_script}"

launch_args=(training --name "${CONTAINER_NAME}" --replace)
if [[ "${KEEP_CONTAINER}" == "1" ]]; then
  launch_args+=(--keep)
fi

printf 'Evaluation log directory: %s\n' "${log_dir}"
printf 'Selected models: %s\n' "${MODELS}"
printf 'Continue on error: %s\n' "${CONTINUE_ON_ERROR}"

cd "${ROOT}"
set +e
python3 "${LAUNCHER}" "${launch_args[@]}" -- \
  bash "/workspace/outputs/evaluation_logs/${run_name}/run_inside_container.sh"
status=$?
set -e

printf '\nFinal summary: %s\n' "${summary}"
column -t -s $'\t' "${summary}" 2>/dev/null || cat "${summary}"
exit "${status}"
