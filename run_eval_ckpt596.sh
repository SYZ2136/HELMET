#!/bin/bash
# === HELMET 128k evaluation for checkpoint-596 ===
# Prereq: start vLLM server first via:
#     bash /root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/start_vllm_ckpt596.sh
# Server expected at http://127.0.0.1:10011/v1 with served name "ckpt596".
set -e

HELMET_ROOT=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET
CKPT=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/checkpoints/lcft_Qwen2.5-3B_PaperMDS_PaperPacked128K_bsz64_steps596_lr8e-6_warmup0.1/checkpoint-596
EVAL_SET=$HELMET_ROOT/eval_set_ckpt596_128k.json
OUTPUT_DIR=$HELMET_ROOT/output/ckpt596_128k

mkdir -p "$OUTPUT_DIR"

# eval_set.json references data/... and prompts/... with relative paths,
# resolved from this project's HELMET dir.
cd "$HELMET_ROOT"

python eval.py \
    --model_name_or_path ckpt596 \
    --eval_set_path "$EVAL_SET" \
    --tokenizer_local_path "$CKPT" \
    --output_dir "$OUTPUT_DIR" \
    --tag ckpt596_128k \
    --api_base_url http://127.0.0.1:10011/v1 \
    --num_workers 8 \
    --disable_truncation \
    > "$OUTPUT_DIR/log_eval.txt" 2>&1
