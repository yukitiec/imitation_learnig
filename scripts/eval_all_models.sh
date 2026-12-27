#!/usr/bin/env bash
set -Eeuo pipefail
# Host launcher for memory-safe, sequential offline evaluations.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$ROOT/scripts/launch.py"
ALL='act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,baseline_cfm,force_cfm,force_dream_cfm'
MODELS="${MODELS:-$ALL}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"
CONTAINER_NAME="${CONTAINER_NAME:-imitation_training_eval_all_models}"
[[ -f "$LAUNCHER" ]] || { echo "Missing launcher: $LAUNCHER" >&2; exit 2; }
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_PARALLEL must be a positive integer' >&2; exit 2; }
[[ "$KEEP_CONTAINER" =~ ^[01]$ ]] || { echo 'KEEP_CONTAINER must be 0 or 1' >&2; exit 2; }
# Shared GPU with multiple large vision policies is not OOM safe.
if (( MAX_PARALLEL != 1 )); then
  echo 'Refusing MAX_PARALLEL > 1: run one GPU evaluation at a time to reduce OOM risk.' >&2
  exit 2
fi
IFS=',' read -r -a requested <<< "$MODELS"
((${#requested[@]} > 0)) || { echo 'No models selected' >&2; exit 2; }
declare -A seen=()
for model in "${requested[@]}"; do
  case "$model" in
    act|force_act|force_dream_act|diffusion|force_diffusion|force_dream_diffusion|baseline_cfm|force_cfm|force_dream_cfm|force_dream_diffusion_wrench) ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
  esac
  [[ ! -v seen[$model] ]] || { echo "Duplicate model: $model" >&2; exit 2; }
  seen[$model]=1
done
run_name="evaluation_$(date +%Y%m%d_%H%M%S)_$$"
# Match the physical outputs mount used by scripts/launch.py.
OUTPUTS_HOST="${OUTPUTS_HOST:-/mnt/toshiba/yuki/imitation_ws/outputs}"
[[ -d "$OUTPUTS_HOST" ]] || { echo "Output mount missing: $OUTPUTS_HOST" >&2; exit 2; }
log_dir="$OUTPUTS_HOST/evaluation_logs/$run_name"
mkdir -p "$log_dir"
# Executable is in the workspace bind mount, never the outputs bind mount.
inner_dir="$ROOT/scripts/.evaluation_launchers"
mkdir -p "$inner_dir"
inner="$inner_dir/${run_name}.sh"
cat > "$inner" <<'INNER'
#!/usr/bin/env bash
set -Eeuo pipefail
LOG_DIR="$1"; MODELS="$2"
mkdir -p "$LOG_DIR"
summary="$LOG_DIR/summary.tsv"
printf 'model\tstatus\tduration_sec\tlog\n' > "$summary"
IFS=',' read -r -a models <<< "$MODELS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
command_for() {
  case "$1" in
    act) CMD=(bash /workspace/scripts/run_act_safe.sh /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml) ;;
    force_act) CMD=(touch_runner evaluate --config /workspace/src/touch_pkg/config/evaluate_force_act.yaml --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml) ;;
    force_dream_act) CMD=(touch_runner dream-evaluate --config /workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml) ;;
    diffusion) CMD=(diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml) ;;
    force_diffusion) CMD=(diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml) ;;
    force_dream_diffusion) CMD=(diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml) ;;
    force_dream_diffusion_wrench) CMD=(diffusion_runner wrench-evaluate --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml) ;;
    baseline_cfm) CMD=(flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml) ;;
    force_cfm) CMD=(flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force.yaml) ;;
    force_dream_cfm) CMD=(flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml) ;;
    *) return 2 ;;
  esac
}
for model in "${models[@]}"; do
  command_for "$model"
  command -v "${CMD[0]}" >/dev/null || { echo "Missing executable: ${CMD[0]}" >&2; exit 2; }
  for ((i=0; i<${#CMD[@]}; i++)); do
    if [[ "${CMD[i]}" == --config || "${CMD[i]}" == --dataset-config || "${CMD[i]}" == --step7-config ]]; then
      i=$((i+1))
      [[ -f "${CMD[i]:-}" ]] || { echo "Missing config for $model: ${CMD[i]:-}" >&2; exit 2; }
    fi
  done
  if [[ "$model" == act && ! -f /workspace/scripts/run_act_safe.sh ]]; then
    echo 'Missing /workspace/scripts/run_act_safe.sh' >&2; exit 2
  fi
done
child=''
cleanup() {
  trap - INT TERM
  if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
failures=0
for model in "${models[@]}"; do
  command_for "$model"
  log="$LOG_DIR/$model.log"
  start=$(date +%s)
  printf 'START %s %s\n' "$model" "$(date -Is)" > "$log"
  printf 'Command:' >> "$log"; printf ' %q' "${CMD[@]}" >> "$log"; printf '\n' >> "$log"
  printf 'Running %s -> %s\n' "$model" "$log"
  rc=0
  "${CMD[@]}" >> "$log" 2>&1 & child=$!
  wait "$child" || rc=$?
  child=''
  end=$(date +%s)
  printf 'END %s rc=%s\n' "$model" "$rc" >> "$log"
  if ((rc==0)); then status=PASS; else status="FAIL($rc)"; failures=$((failures+1)); fi
  printf '%s\t%s\t%s\t%s\n' "$model" "$status" "$((end-start))" "$log" >> "$summary"
  printf '%s: %s\n' "$model" "$status"
done
cat "$summary"
((failures==0))
INNER
chmod +x "$inner"
printf 'Logs: %s\nModels: %s\nGPU parallel workers: 1\n' "$log_dir" "$MODELS"
args=(training --name "$CONTAINER_NAME" --replace)
if [[ "$KEEP_CONTAINER" == 1 ]]; then args+=(--keep); fi
cd "$ROOT"
rc=0
python3 "$LAUNCHER" "${args[@]}" -- bash "/workspace/scripts/.evaluation_launchers/${run_name}.sh" "/workspace/outputs/evaluation_logs/$run_name" "$MODELS" || rc=$?
printf '\nSummary: %s\n' "$log_dir/summary.tsv"
if [[ -f "$log_dir/summary.tsv" ]]; then cat "$log_dir/summary.tsv"; fi
exit "$rc"
