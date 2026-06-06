#!/bin/bash
# === HELMET 128k evaluation for paper_packing ckpt-592 (DP=8 client) ===
# Pure base completion mode (no chat template / no thinking / no YaRN).
# Prereq: start 8 vLLM replicas via start_vllm_ckpt592_dp8.sh first
#         (ports 18021..18028, one Qwen2.5-3B replica per GPU).
#
# Reuses eval_sets_split_ckpt477/ — the per-dataset split JSONs are
# checkpoint-agnostic; only the served model name and endpoints change.
set -e

source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

HELMET_ROOT=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET
# NOTE: ckpt-592 currently lives at zhangsuyu/paper_packing/checkpoints/.
# Move/symlink into paper_packing_helmet/checkpoints/ to make this script
# standalone after packaging.
MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing/checkpoints/lcft_Qwen2.5-3B_PaperMDS_PaperPacked128K_bsz64_steps592_lr8e-6_warmup0.1/checkpoint-592
SERVED_NAME=qwen3b_lcft_ckpt592
EVAL_SPLIT_DIR=$HELMET_ROOT/eval_sets_split_ckpt477
OUTPUT_DIR=$HELMET_ROOT/output/qwen3b_lcft_ckpt592_dp8
NUM_WORKERS=${NUM_WORKERS:-16}

mkdir -p "$OUTPUT_DIR"
cd "$HELMET_ROOT"

# Order MUST match the slugs/files in eval_sets_split_ckpt477/, which in
# turn matches the dataset order in eval_set_qwen3b_base_128k.json.
DATASETS=(alce_asqa alce_qampari json_kv kilt_popqa msmarco_rerank ruler_mk2 ruler_mk3 ruler_mv)
# Per-replica HTTP ports. Normally 18021..18028, but replica 7 was bumped
# to 18030 because 18028 was held as an ephemeral source port by an
# unrelated process (afs_mount) during the original launch.
PORTS=(18021 18022 18023 18024 18025 18026 18027 18030)

PIDS=()
for i in "${!DATASETS[@]}"; do
    SLUG=${DATASETS[$i]}
    PORT=${PORTS[$i]}
    EVAL_SET="$EVAL_SPLIT_DIR/${SLUG}.json"
    LOG="$OUTPUT_DIR/log_eval_${SLUG}.txt"
    echo "[run_eval] dataset=$SLUG -> port=$PORT log=$LOG"
    python eval.py \
        --model_name_or_path "$SERVED_NAME" \
        --eval_set_path "$EVAL_SET" \
        --tokenizer_local_path "$MODEL_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --tag "qwen3b_lcft_ckpt592_${SLUG}" \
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
