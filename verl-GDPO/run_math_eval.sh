#!/usr/bin/env bash
set -euo pipefail

# One-command mixed math eval (AIME24/AIME25/AMC/Olympiad/Minerva/MATH500) using verl generation.
#
# Required:
#   MODEL_PATH=/path/to/hf_or_modelscope_model bash run_mix_eval.sh
#
# Common optional envs:
#   DATA_PATH=dataset/math_eval_mix/eval.parquet
#   N_GPUS=8                       # aligned with train_gdpo_math.sh
#   ROLLOUT_TP_SIZE=1              # aligned with train_gdpo_math.sh
#   VAL_BATCH_SIZE=0               # 0 means full val set in one batch, matching ray_trainer._validate()
#   RESPONSE_LENGTH=4096           # aligned with data.max_response_length
#   LENGTH_LIMIT=2048              # report percent of responses longer than this token length
#   VERL_LOAD_FORMAT=dummy_dtensor # aligned with FSDP+vLLM training rollout init
#   DO_SAMPLE=false                # aligned with ray_trainer._validate()

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

MODEL_PATH="${MODEL_PATH:-${BASE_MODEL:-./results/gdpo_math_7b/actor/global_step_207}}"
if [[ -z "${MODEL_PATH}" ]]; then
  echo "ERROR: please set MODEL_PATH=/path/to/model before running this script" >&2
  exit 1
fi

DATA_PATH="${DATA_PATH:-${ROOT_DIR}/dataset/math_eval_mix/eval.parquet}"
GEN_OUTPUT="${GEN_OUTPUT:-${ROOT_DIR}/results/math_eval_mix/generated.parquet}"
PRED_OUTPUT="${PRED_OUTPUT:-${ROOT_DIR}/results/math_eval_mix/predictions.parquet}"
SUMMARY_OUTPUT="${SUMMARY_OUTPUT:-${ROOT_DIR}/results/math_eval_mix/summary.json}"

NNODES="${NNODES:-1}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-${N_GPUS:-8}}"
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-${ROLLOUT_TP_SIZE:-1}}"
BATCH_SIZE="${BATCH_SIZE:-${VAL_BATCH_SIZE:-0}}"
N_SAMPLES="${N_SAMPLES:-1}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_P="${TOP_P:-1}"
TOP_K="${TOP_K:--1}"
PROMPT_LENGTH="${PROMPT_LENGTH:-2048}"
RESPONSE_LENGTH="${RESPONSE_LENGTH:-4096}"
LENGTH_LIMIT="${LENGTH_LIMIT:-2048}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
ROLLOUT_DTYPE="${ROLLOUT_DTYPE:-bfloat16}"
VERL_LOAD_FORMAT="${VERL_LOAD_FORMAT:-dummy_dtensor}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1024}"
DO_SAMPLE="${DO_SAMPLE:-false}"
EVAL_IMPL="${EVAL_IMPL:-validate_like}"

mkdir -p "$(dirname "${DATA_PATH}")" "$(dirname "${GEN_OUTPUT}")" "$(dirname "${PRED_OUTPUT}")" "$(dirname "${SUMMARY_OUTPUT}")"

if [[ ! -f "${DATA_PATH}" ]]; then
  echo "[1/3] ${DATA_PATH} not found; building mixed eval parquet..."
  # DATA_BUILD_EXTRA_ARGS can be used for local sources, e.g.:
  #   DATA_BUILD_EXTRA_ARGS="--sources-json /path/to/sources.json"
  python dataset/math_eval_mix/process.py \
    --format parquet \
    --output "${DATA_PATH}" \
    ${DATA_BUILD_EXTRA_ARGS:-}
else
  echo "[1/3] Found mixed eval parquet: ${DATA_PATH}"
fi

if [[ "${EVAL_IMPL}" == "main_generation" ]]; then
  echo "[2/3] Running verl.trainer.main_generation..."
  python -m verl.trainer.main_generation \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
    data.path="${DATA_PATH}" \
    data.prompt_key=prompt \
    data.n_samples="${N_SAMPLES}" \
    data.output_path="${GEN_OUTPUT}" \
    data.batch_size="${BATCH_SIZE}" \
    model.path="${MODEL_PATH}" \
    rollout.name=vllm \
    rollout.temperature="${TEMPERATURE}" \
    rollout.top_k="${TOP_K}" \
    rollout.top_p="${TOP_P}" \
    rollout.prompt_length="${PROMPT_LENGTH}" \
    rollout.response_length="${RESPONSE_LENGTH}" \
    rollout.dtype="${ROLLOUT_DTYPE}" \
    rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
    rollout.load_format="${VERL_LOAD_FORMAT}" \
    rollout.tensor_model_parallel_size="${TENSOR_MODEL_PARALLEL_SIZE}" \
    rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}" \
    rollout.max_num_seqs="${MAX_NUM_SEQS}"

  echo "[3/3] Scoring generated responses..."
  python eval_math_model.py \
    --data "${DATA_PATH}" \
    --responses-parquet "${GEN_OUTPUT}" \
    --output "${PRED_OUTPUT}" \
    --summary-output "${SUMMARY_OUTPUT}" \
    --length-limit "${LENGTH_LIMIT}" \
    --length-tokenizer "${MODEL_PATH}"
else
  echo "[2/3] Running validate-like verl generation + scoring..."
  SAMPLE_FLAG="--no-do-sample"
  if [[ "${DO_SAMPLE}" == "true" ]]; then
    SAMPLE_FLAG="--do-sample"
  fi
  python eval_math_model.py \
    --backend verl \
    --data "${DATA_PATH}" \
    --model "${MODEL_PATH}" \
    --output "${PRED_OUTPUT}" \
    --summary-output "${SUMMARY_OUTPUT}" \
    --nnodes "${NNODES}" \
    --n-gpus-per-node "${N_GPUS_PER_NODE}" \
    --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}" \
    --batch-size "${BATCH_SIZE}" \
    --n-samples "${N_SAMPLES}" \
    --temperature "${TEMPERATURE}" \
    --top-k "${TOP_K}" \
    --top-p "${TOP_P}" \
    --prompt-length "${PROMPT_LENGTH}" \
    --max-new-tokens "${RESPONSE_LENGTH}" \
    --length-limit "${LENGTH_LIMIT}" \
    --length-tokenizer "${MODEL_PATH}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --verl-dtype "${ROLLOUT_DTYPE}" \
    --verl-load-format "${VERL_LOAD_FORMAT}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    ${SAMPLE_FLAG}
fi

echo "Done."
echo "Predictions: ${PRED_OUTPUT}"
echo "Summary: ${SUMMARY_OUTPUT}"
if [[ "${EVAL_IMPL}" == "main_generation" ]]; then
  echo "Generated responses: ${GEN_OUTPUT}"
fi
