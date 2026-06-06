#!/bin/bash
# === HELMET 128k evaluation for entropylong ckpt-477 (DP=8 client) ===
# Pure base completion mode (no chat template / no thinking / no YaRN).
# Prereq: start 8 vLLM replicas via start_vllm_ckpt477_dp8.sh first
#         (ports 10011..10018, one Qwen2.5-3B replica per GPU).
#
# Workload sharding: each of the 8 datasets in eval_set_qwen3b_base_128k.json
# is dispatched to its own replica. HELMET evaluation logic is untouched —
# we only fan out the dataset list across endpoints.
set -e

source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

HELMET_ROOT=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET
# NOTE: ckpt-477 lives outside this project (entropylong). Move/symlink the
# checkpoint into paper_packing_helmet/checkpoints/ if you want this script
# to run standalone after packaging.
MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/entropylong/checkpoints/lcft_Qwen2.5-3B_entropylong_128k_EntropyLong128K_bsz64_steps477_lr8e-6_warmup0.1/checkpoint-477
SERVED_NAME=qwen3b_lcft_ckpt477
EVAL_SPLIT_DIR=$HELMET_ROOT/eval_sets_split_ckpt477
OUTPUT_DIR=$HELMET_ROOT/output/qwen3b_lcft_ckpt477_dp8
BASE_PORT=18011  # must match start_vllm_ckpt477_dp8.sh
NUM_WORKERS=${NUM_WORKERS:-16}

mkdir -p "$OUTPUT_DIR"
cd "$HELMET_ROOT"

# Order MUST match the slugs produced by the split step in
# eval_sets_split_ckpt477/, which in turn matches the dataset order in
# eval_set_qwen3b_base_128k.json.
DATASETS=(alce_asqa alce_qampari json_kv kilt_popqa msmarco_rerank ruler_mk2 ruler_mk3 ruler_mv)

PIDS=()
for i in "${!DATASETS[@]}"; do
    SLUG=${DATASETS[$i]}
    PORT=$((BASE_PORT + i))
    EVAL_SET="$EVAL_SPLIT_DIR/${SLUG}.json"
    LOG="$OUTPUT_DIR/log_eval_${SLUG}.txt"
    echo "[run_eval] dataset=$SLUG -> port=$PORT log=$LOG"
    python eval.py \
        --model_name_or_path "$SERVED_NAME" \
        --eval_set_path "$EVAL_SET" \
        --tokenizer_local_path "$MODEL_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --tag "qwen3b_lcft_ckpt477_${SLUG}" \
        --api_base_url "http://127.0.0.1:${PORT}/v1" \
        --num_workers "$NUM_WORKERS" \
        > "$LOG" 2>&1 &
    PIDS+=($!)
done

echo "[run_eval] launched ${#PIDS[@]} clients, PIDs: ${PIDS[@]}"
echo "[run_eval] waiting for all clients to finish..."

FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        echo "[run_eval] client PID $pid FAILED"
        FAIL=1
    fi
done

if [ $FAIL -ne 0 ]; then
    echo "[run_eval] one or more clients failed; check $OUTPUT_DIR/log_eval_*.txt"
    exit 1
fi

echo "[run_eval] all 8 dataset evaluations completed; outputs under $OUTPUT_DIR"
