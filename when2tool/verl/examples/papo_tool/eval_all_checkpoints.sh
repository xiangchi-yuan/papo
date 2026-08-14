#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." >/dev/null 2>&1 && pwd)

CKPT_ROOT=${CKPT_ROOT:-"$REPO_ROOT/checkpoints/papo-when2tool"}
PYTHON_BIN=${PYTHON_BIN:-python}
REQUIRED_GPUS=${REQUIRED_GPUS:-${N_GPUS_PER_NODE:-8}}
KEEP_EVAL_FILES=${KEEP_EVAL_FILES:-0}
export RAY_TMPDIR=${RAY_TMPDIR:-"/tmp/verl-eval-ray-${USER:-user}-$$"}

usage() {
    cat <<'EOF'
Usage:
  examples/papo_tool/eval_all_checkpoints.sh [global_step_dir ...]

Environment:
  CKPT_ROOT      Root to discover checkpoints from.
  OUTPUT_ROOT    Directory for temporary validation dumps.
  PYTHON_BIN     Python executable to use.
  KEEP_EVAL_FILES  1 to keep validation dumps; default removes them on exit.
  RAY_TMPDIR     Ray temporary directory; default is an eval-specific /tmp path.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

cd "$REPO_ROOT"
if [[ -z "${OUTPUT_ROOT:-}" ]]; then
    OUTPUT_ROOT=$(mktemp -d /tmp/when2tool_ckpt_eval.XXXXXX)
    if [[ "$KEEP_EVAL_FILES" != "1" ]]; then
        trap 'rm -rf "$OUTPUT_ROOT"' EXIT
    fi
fi
mkdir -p "$OUTPUT_ROOT"

if command -v nvidia-smi >/dev/null 2>&1; then
    visible_gpus=$(nvidia-smi -L 2>/dev/null | wc -l)
else
    visible_gpus=0
fi
if [[ "$visible_gpus" -lt "$REQUIRED_GPUS" ]]; then
    echo "Need $REQUIRED_GPUS visible GPU(s) to evaluate FSDP/vLLM checkpoints, but found $visible_gpus." >&2
    echo "Run this script on the GPU worker, or lower N_GPUS_PER_NODE/REQUIRED_GPUS only for a compatible checkpoint." >&2
    exit 1
fi

if [[ $# -gt 0 ]]; then
    mapfile -t CHECKPOINTS < <(printf '%s\n' "$@")
else
    mapfile -t CHECKPOINTS < <(find "$CKPT_ROOT" -type d -name 'global_step_*' | sort)
fi

if [[ ${#CHECKPOINTS[@]} -eq 0 ]]; then
    echo "No checkpoints found under $CKPT_ROOT" >&2
    exit 1
fi

script_for_checkpoint() {
    local ckpt=$1
    case "$ckpt" in
        *papo-grpo*) echo "$SCRIPT_DIR/run_papo_grpo_tool.sh" ;;
        *gdpo*) echo "$SCRIPT_DIR/run_gdpo_tool.sh" ;;
        *grpo*) echo "$SCRIPT_DIR/run_grpo_tool.sh" ;;
        *)
            echo "Cannot infer method from checkpoint path: $ckpt" >&2
            return 1
            ;;
    esac
}

for ckpt in "${CHECKPOINTS[@]}"; do
    ckpt_abs=$(realpath "$ckpt")
    run_name=$(basename "$(dirname "$ckpt_abs")")
    step_name=$(basename "$ckpt_abs")
    eval_name="${run_name}_${step_name}"
    dump_dir="$OUTPUT_ROOT/$eval_name"
    metrics_json="$dump_dir/metrics.json"
    run_script=$(script_for_checkpoint "$ckpt_abs")

    echo "==> Evaluating $ckpt_abs"
    mkdir -p "$dump_dir"

    "$run_script" \
        trainer.resume_mode=resume_path \
        trainer.resume_from_path="$ckpt_abs" \
        trainer.val_only=True \
        trainer.validation_data_dir="$dump_dir" \
        actor_rollout_ref.actor.checkpoint.load_contents=[model] \
        trainer.logger='["console"]'

    "$PYTHON_BIN" "$SCRIPT_DIR/eval_when2tool_metrics.py" --input "$dump_dir" --json > "$metrics_json"
    "$PYTHON_BIN" - "$eval_name" "$metrics_json" <<'PY'
import json
import sys

name, metrics_path = sys.argv[1:3]
with open(metrics_path, "r", encoding="utf-8") as f:
    row = json.load(f)
print(
    f"{name}: "
    f"Accuracy={row['accuracy']:.6f}, "
    f"Avg Tool Calls={row['avg_tool_calls']:.6f}, "
    f"Calls / Budget={row['calls_per_budget']:.6f}"
)
PY
done

if [[ "$KEEP_EVAL_FILES" == "1" ]]; then
    echo "Kept validation dumps under $OUTPUT_ROOT"
fi
