#!/bin/bash
# === Smoke evaluation for LCFT checkpoint-450 (5 samples per dataset) ===
set -e

source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

HELMET_ROOT=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET
# NOTE: checkpoint-450 not present in this project; replace with a checkpoint
# under paper_packing_helmet/checkpoints/ before reuse.
MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/checkpoints/lcft_Qwen2.5-3B_PaperMDS_PaperPacked128K_bsz64_steps592_lr8e-6_warmup0.1/checkpoint-450
EVAL_SET=$HELMET_ROOT/eval_set_ckpt450_smoke.json
OUTPUT_DIR=$HELMET_ROOT/output/qwen3b_lcft_ckpt450_smoke

mkdir -p "$OUTPUT_DIR"
cd "$HELMET_ROOT"

python eval.py \
    --model_name_or_path qwen3b_lcft_ckpt450 \
    --eval_set_path "$EVAL_SET" \
    --tokenizer_local_path "$MODEL_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --tag qwen3b_lcft_ckpt450_smoke \
    --api_base_url http://127.0.0.1:10011/v1 \
    --num_workers 8 \
    --max_test_samples 5 \
    > "$OUTPUT_DIR/log_eval.txt" 2>&1
