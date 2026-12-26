#!/usr/bin/env bash
set -Eeuo pipefail
# Host launcher: run selected evaluations concurrently in one training container.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$ROOT/scripts/launch.py"
ALL='act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,baseline_cfm,force_cfm,force_dream_cfm'
MODELS="${MODELS:-$ALL}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"
CONTAINER_NAME="${CONTAINER_NAME:-imitation_training_eval_all_models}"
[[ -f "$LAUNCHER" ]] || { echo "Missing launcher: $LAUNCHER" >&2; exit 2; }
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_PARALLEL must be positive integer' >&2; exit 2; }
[[ "$KEEP_CONTAINER" == 0 || "$KEEP_CONTAINER" == 1 ]] || { echo 'KEEP_CONTAINER must be 0 or 1' >&2; exit 2; }
# Avoid arbitrary model strings and ensure exact names, no duplicates.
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
log_dir="$ROOT/outputs/evaluation_logs/$run_name"
mkdir -p "$log_dir"
inner="$log_dir/run_inside_container.sh"
cat > "$inner" <<'INNER'
#!/usr/bin/env bash
set -Eeuo pipefail
LOG_DIR="$1"; MODELS="$2"; MAX_PARALLEL="$3"
mkdir -p "$LOG_DIR"
summary="$LOG_DIR/summary.tsv"
printf 'model\tstatus\tduration_sec\tlog\n' > "$summary"
IFS=',' read -r -a models <<< "$MODELS"
declare -A pids=()

command_for() {
  local model="$1"
  case "$model" in
    act) CMD=(act_runner evaluate --config /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml) ;;
    force_act) CMD=(touch_runner evaluate --config /workspace/src/touch_pkg/config/evaluate_force_act.yaml --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml) ;;
    force_dream_act) CMD=(touch_runner dream-evaluate --config /workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml) ;;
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
# Validate every selected command and config before launching any work.
for model in "${models[@]}"; do
  command_for "$model"
  command -v "${CMD[0]}" >/dev/null || { echo "Missing executable ${CMD[0]}" >&2; exit 2; }
  for ((i=0; i<${#CMD[@]}; i++)); do
    if [[ "${CMD[$i]}" == --config || "${CMD[$i]}" == --dataset-config || "${CMD[$i]}" == --step7-config ]]; then
      ((i+=1)); [[ -f "${CMD[$i]}" ]] || { echo "Missing config ${CMD[$i]}" >&2; exit 2; }
    fi
  done
done

run_one() {
  local model="$1" start end rc=0
  command_for "$model"
  start=$(date +%s)
  printf 'START %s %s\n' "$model" "$(date -Is)" > "$LOG_DIR/$model.log"
  printf 'Command:' >> "$LOG_DIR/$model.log"
  printf ' %q' "${CMD[@]}" >> "$LOG_DIR/$model.log"
  printf '\n' >> "$LOG_DIR/$model.log"
  "${CMD[@]}" >> "$LOG_DIR/$model.log" 2>&1 || rc=$?
  end=$(date +%s)
  printf 'END %s rc=%s\n' "$model" "$rc" >> "$LOG_DIR/$model.log"
  printf '%s\t%s\t%s\t%s\n' "$model" "$([[ $rc == 0 ]] && echo PASS || echo "FAIL($rc)")" "$((end-start))" "$LOG_DIR/$model.log" > "$LOG_DIR/$model.result"
  return "$rc"
}

cleanup() {
  trap - INT TERM
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

# Spawn at most MAX_PARALLEL jobs. Each model writes its own log and result.
active=0
for model in "${models[@]}"; do
  while ((active >= MAX_PARALLEL)); do
    # Reap oldest submitted job; all others keep running concurrently.
    oldest="${models[0]}"
    for candidate in "${models[@]}"; do
      if [[ -v pids[$candidate] ]]; then oldest="$candidate"; break; fi
    done
    wait "${pids[$oldest]}" || true
    unset 'pids[$oldest]'
    ((active-=1))
  done
  printf 'Launching %-30s log=%s\n' "$model" "$LOG_DIR/$model.log"
  run_one "$model" &
  pids[$model]=$!
  ((active+=1))
done
for model in "${models[@]}"; do
  if [[ -v pids[$model] ]]; then wait "${pids[$model]}" || true; fi
done
failures=0
for model in "${models[@]}"; do
  if [[ -f "$LOG_DIR/$model.result" ]]; then
    cat "$LOG_DIR/$model.result" >> "$summary"
    if ! grep -q $'\tPASS\t' "$LOG_DIR/$model.result"; then ((failures+=1)); fi
  else
    printf '%s\tFAIL(no_result)\t0\t%s\n' "$model" "$LOG_DIR/$model.log" >> "$summary"
    ((failures+=1))
  fi
done
cat "$summary"
((failures == 0))
INNER
chmod +x "$inner"
printf 'Logs: %s\nModels: %s\nParallel workers: %s\n' "$log_dir" "$MODELS" "$MAX_PARALLEL"
args=(training --name "$CONTAINER_NAME" --replace)
[[ "$KEEP_CONTAINER" == 1 ]] && args+=(--keep)
cd "$ROOT"
set +e
python3 "$LAUNCHER" "${args[@]}" -- bash "/workspace/outputs/evaluation_logs/$run_name/run_inside_container.sh" "/workspace/outputs/evaluation_logs/$run_name" "$MODELS" "$MAX_PARALLEL"
rc=$?
set -e
printf '\nSummary: %s\n' "$log_dir/summary.tsv"
[[ -f "$log_dir/summary.tsv" ]] && cat "$log_dir/summary.tsv"
exit "$rc"
