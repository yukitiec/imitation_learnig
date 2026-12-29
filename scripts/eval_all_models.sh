#!/usr/bin/env bash
set -Eeuo pipefail

# ==============================================================================
# Host launcher for memory-safe, sequential offline policy evaluations.
#
# Supported model keys (comma-separated via MODELS):
#   act                          Baseline ACT (via scripts/run_act_safe.sh)
#   force_act                    Force-conditioned ACT
#   force_dream_act              Force-dreaming ACT (inference_chunked wrench)
#   diffusion                    Baseline Diffusion Policy
#   force_diffusion              Force-conditioned Diffusion Policy
#   force_dream_diffusion        Force-dreaming Diffusion Policy
#   force_dream_diffusion_wrench Force-dreaming Diffusion wrench-only eval
#   baseline_cfm                 Baseline Conditional Flow Matching (CFM)
#   force_cfm                    Force-conditioned CFM
#   force_dream_cfm              Force-dreaming CFM
#
# Environment overrides:
#   MODELS                Comma-separated list of models (default: all 9 main models)
#   NUM_THREADS           CPU/BLAS/OpenMP/PyTorch thread cap per run (default: 2)
#   MALLOC_ARENA_MAX      glibc malloc arena cap to prevent RSS OOM (default: 2)
#   PYTORCH_CUDA_ALLOC_CONF CUDA allocator tuning (default: expandable_segments:True)
#   WRENCH_MODE           Wrench mode for force_dream_act (default: inference_chunked)
#   MAX_PARALLEL          Must remain 1 to prevent shared-GPU OOM (default: 1)
#   KEEP_CONTAINER        0 = remove container on exit, 1 = keep (default: 0)
#   CONTAINER_NAME        Docker container name (default: imitation_training_eval_all_models)
#   OUTPUTS_HOST          Host outputs mount path (default: /mnt/toshiba/yuki/imitation_ws/outputs)
# ==============================================================================

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$ROOT/scripts/launch.py"

ALL_MODELS='act,force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,baseline_cfm,force_cfm,force_dream_cfm'
MODELS="${MODELS:-$ALL_MODELS}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
NUM_THREADS="${NUM_THREADS:-2}"
MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
WRENCH_MODE="${WRENCH_MODE:-inference_chunked}"
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"
CONTAINER_NAME="${CONTAINER_NAME:-imitation_training_eval_all_models}"
OUTPUTS_HOST="${OUTPUTS_HOST:-/mnt/toshiba/yuki/imitation_ws/outputs}"

# ------------------------------------------------------------------------------
# 1. Host-side argument and environment validation
# ------------------------------------------------------------------------------
[[ -f "$LAUNCHER" ]] || { echo "Missing launcher: $LAUNCHER" >&2; exit 2; }
[[ -d "$OUTPUTS_HOST" ]] || { echo "Output mount missing: $OUTPUTS_HOST" >&2; exit 2; }
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_PARALLEL must be a positive integer" >&2; exit 2; }
[[ "$NUM_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_THREADS must be a positive integer" >&2; exit 2; }
[[ "$MALLOC_ARENA_MAX" =~ ^[1-9][0-9]*$ ]] || { echo "MALLOC_ARENA_MAX must be a positive integer" >&2; exit 2; }
[[ "$KEEP_CONTAINER" =~ ^[01]$ ]] || { echo "KEEP_CONTAINER must be 0 or 1" >&2; exit 2; }

# Running multiple vision-conditioned policies concurrently on one GPU causes OOM.
if (( MAX_PARALLEL != 1 )); then
  echo "Refusing MAX_PARALLEL=$MAX_PARALLEL: run one GPU evaluation at a time (MAX_PARALLEL=1) to prevent OOM." >&2
  exit 2
fi

IFS=',' read -r -a raw_requested <<< "$MODELS"
requested=()
declare -A seen=()

for item in "${raw_requested[@]}"; do
  # Trim accidental whitespace around commas.
  model="${item//[[:space:]]/}"
  [[ -n "$model" ]] || { echo "Empty model entry in MODELS='$MODELS'" >&2; exit 2; }
  case "$model" in
    act|force_act|force_dream_act|diffusion|force_diffusion|force_dream_diffusion|force_dream_diffusion_wrench|baseline_cfm|force_cfm|force_dream_cfm) ;;
    *) echo "Unknown model: '$model'" >&2; exit 2 ;;
  esac
  if [[ -n "${seen[$model]+x}" ]]; then
    echo "Duplicate model in MODELS: '$model'" >&2
    exit 2
  fi
  seen["$model"]=1
  requested+=("$model")
done

(( ${#requested[@]} > 0 )) || { echo "No models selected" >&2; exit 2; }
NORMALIZED_MODELS="$(IFS=','; echo "${requested[*]}")"

# ------------------------------------------------------------------------------
# 2. Prepare log directory and container runner script
# ------------------------------------------------------------------------------
run_name="evaluation_$(date +%Y%m%d_%H%M%S)_$$"
log_dir="$OUTPUTS_HOST/evaluation_logs/$run_name"
mkdir -p "$log_dir"

# Place the executable script under the workspace bind mount (not the outputs mount,
# which may be mounted noexec), and archive a copy inside the log directory.
inner_dir="$ROOT/scripts/.evaluation_launchers"
mkdir -p "$inner_dir"
inner="$inner_dir/${run_name}.sh"

cleanup_host() {
  rm -f "$inner"
}
trap cleanup_host EXIT

cat > "$inner" <<'INNER'
#!/usr/bin/env bash
set -Eeuo pipefail

LOG_DIR="$1"
MODELS_CSV="$2"
NUM_THREADS="$3"
MALLOC_ARENA_MAX_VAL="$4"
CUDA_ALLOC_CONF_VAL="$5"
WRENCH_MODE_VAL="$6"

cd /workspace
mkdir -p "$LOG_DIR"

summary="$LOG_DIR/summary.tsv"
printf 'model\tstatus\tduration_sec\tlog\n' > "$summary"

# Restrict OpenMP, BLAS, PyTorch, OpenCV, and glibc memory arenas to prevent
# CPU thread contention and host/GPU OOM errors during LeRobot video decoding.
export OMP_NUM_THREADS="$NUM_THREADS"
export MKL_NUM_THREADS="$NUM_THREADS"
export OPENBLAS_NUM_THREADS="$NUM_THREADS"
export NUMEXPR_NUM_THREADS="$NUM_THREADS"
export VECLIB_MAXIMUM_THREADS="$NUM_THREADS"
export TORCH_NUM_THREADS="$NUM_THREADS"
export OPENCV_NUM_THREADS="$NUM_THREADS"
export TOKENIZERS_PARALLELISM=false
export MALLOC_ARENA_MAX="$MALLOC_ARENA_MAX_VAL"
export PYTORCH_CUDA_ALLOC_CONF="$CUDA_ALLOC_CONF_VAL"

IFS=',' read -r -a models <<< "$MODELS_CSV"

# Populate global arrays:
#   CMD            Command and arguments to execute for the model.
#   REQUIRED_FILES Config/script paths checked during pre-flight validation.
command_for() {
  REQUIRED_FILES=()
  case "$1" in
    act)
      CMD=(
        bash /workspace/scripts/run_act_safe.sh
        /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml
      )
      REQUIRED_FILES=(
        /workspace/scripts/run_act_safe.sh
        /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml
      )
      ;;
    force_act)
      CMD=(
        touch_runner evaluate
        --config /workspace/src/touch_pkg/config/evaluate_force_act.yaml
        --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml
        --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/touch_pkg/config/evaluate_force_act.yaml
        /workspace/src/touch_pkg/config/dataset_force_act.yaml
        /workspace/src/touch_pkg/config/step7_force_act.yaml
      )
      ;;
    force_dream_act)
      CMD=(
        touch_runner dream-evaluate
        --config /workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml
        --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml
        --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml
        --wrench-mode "$WRENCH_MODE_VAL"
      )
      REQUIRED_FILES=(
        /workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml
        /workspace/src/touch_pkg/config/dataset_force_act.yaml
        /workspace/src/touch_pkg/config/step7_force_act.yaml
      )
      ;;
    diffusion)
      CMD=(
        diffusion_runner evaluate
        --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml
      )
      ;;
    force_diffusion)
      CMD=(
        diffusion_runner evaluate
        --config /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml
      )
      ;;
    force_dream_diffusion)
      CMD=(
        diffusion_runner evaluate
        --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
      )
      ;;
    force_dream_diffusion_wrench)
      CMD=(
        diffusion_runner wrench-evaluate
        --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
      )
      ;;
    baseline_cfm)
      CMD=(
        flow_runner evaluate
        --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/flow_pkg/config/evaluate_baseline.yaml
      )
      ;;
    force_cfm)
      CMD=(
        flow_runner evaluate
        --config /workspace/src/flow_pkg/config/evaluate_force.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/flow_pkg/config/evaluate_force.yaml
      )
      ;;
    force_dream_cfm)
      CMD=(
        flow_runner evaluate
        --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml
      )
      REQUIRED_FILES=(
        /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml
      )
      ;;
    *)
      echo "Unknown model inside container: '$1'" >&2
      return 2
      ;;
  esac
}

# Pre-flight validation: verify all executables and config files exist before starting.
for model in "${models[@]}"; do
  command_for "$model"
  command -v "${CMD[0]}" >/dev/null || {
    echo "Missing executable for $model: ${CMD[0]}" >&2
    exit 2
  }
  for req_file in "${REQUIRED_FILES[@]}"; do
    [[ -f "$req_file" ]] || {
      echo "Missing required file for $model: $req_file" >&2
      exit 2
    }
  done
done

# Forward termination signals cleanly to the active child evaluation process.
child=''
cleanup() {
  trap - INT TERM
  if [[ -n "$child" ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

failures=0
for model in "${models[@]}"; do
  command_for "$model"
  log="$LOG_DIR/${model}.log"
  start_ts=$(date +%s)

  {
    printf 'START %s %s\n' "$model" "$(date -Is)"
    printf 'Env: OMP_NUM_THREADS=%s MKL_NUM_THREADS=%s OPENBLAS_NUM_THREADS=%s TORCH_NUM_THREADS=%s OPENCV_NUM_THREADS=%s MALLOC_ARENA_MAX=%s PYTORCH_CUDA_ALLOC_CONF=%s\n' \
      "$OMP_NUM_THREADS" "$MKL_NUM_THREADS" "$OPENBLAS_NUM_THREADS" \
      "$TORCH_NUM_THREADS" "$OPENCV_NUM_THREADS" "$MALLOC_ARENA_MAX" "$PYTORCH_CUDA_ALLOC_CONF"
    printf 'Command:'
    printf ' %q' "${CMD[@]}"
    printf '\n'
  } > "$log"

  printf '[eval] Running %-28s -> %s\n' "$model" "$log"

  rc=0
  "${CMD[@]}" >> "$log" 2>&1 &
  child=$!
  wait "$child" || rc=$?
  child=''

  end_ts=$(date +%s)
  duration=$((end_ts - start_ts))
  printf 'END %s rc=%s duration_sec=%s\n' "$model" "$rc" "$duration" >> "$log"

  if (( rc == 0 )); then
    status="PASS"
  else
    status="FAIL($rc)"
    failures=$((failures + 1))
  fi

  printf '%s\t%s\t%s\t%s\n' "$model" "$status" "$duration" "$log" >> "$summary"
  printf '[eval] %-28s %s (%ss)\n' "$model" "$status" "$duration"
done

printf '\n=== Container Evaluation Summary ===\n'
cat "$summary"
(( failures == 0 ))
INNER

chmod +x "$inner"
cp "$inner" "$log_dir/run_inside_container.sh"
chmod 644 "$log_dir/run_inside_container.sh"

# ------------------------------------------------------------------------------
# 3. Launch container and execute sequential evaluation queue
# ------------------------------------------------------------------------------
printf 'Logs:               %s\n' "$log_dir"
printf 'Models:             %s\n' "$NORMALIZED_MODELS"
printf 'GPU workers:        1 (sequential, OOM-safe)\n'
printf 'Thread cap:         %s (OMP/MKL/OPENBLAS/TORCH/OPENCV)\n' "$NUM_THREADS"
printf 'MALLOC_ARENA_MAX:   %s\n' "$MALLOC_ARENA_MAX"
printf 'CUDA alloc conf:    %s\n' "$PYTORCH_CUDA_ALLOC_CONF"

launcher_args=(training --name "$CONTAINER_NAME" --replace)
if [[ "$KEEP_CONTAINER" == "1" ]]; then
  launcher_args+=(--keep)
fi

cd "$ROOT"
rc=0
python3 "$LAUNCHER" "${launcher_args[@]}" -- \
  bash "/workspace/scripts/.evaluation_launchers/${run_name}.sh" \
  "/workspace/outputs/evaluation_logs/$run_name" \
  "$NORMALIZED_MODELS" \
  "$NUM_THREADS" \
  "$MALLOC_ARENA_MAX" \
  "$PYTORCH_CUDA_ALLOC_CONF" \
  "$WRENCH_MODE" || rc=$?

printf '\nSummary: %s\n' "$log_dir/summary.tsv"
if [[ -f "$log_dir/summary.tsv" ]]; then
  cat "$log_dir/summary.tsv"
fi
exit "$rc"