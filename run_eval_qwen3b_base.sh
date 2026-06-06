#!/bin/bash
# === HELMET 128k evaluation for Qwen2.5-3B base (YaRN extrapolation) ===
# Pure base completion mode: no chat template, no thinking, model continues from prompt.
# Prereq: start vLLM via start_vllm_qwen3b_base.sh first.
set -e

HELMET_ROOT=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET
# NOTE: Qwen2.5-3B base weights expected at paper_packing_helmet/Qwen2.5-3B —
# place them there (or symlink) before running.
MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/Qwen2.5-3B
EVAL_SET=$HELMET_ROOT/eval_set_qwen3b_base_128k.json
OUTPUT_DIR=$HELMET_ROOT/output/qwen3b_base_128k_full

mkdir -p "$OUTPUT_DIR"
cd "$HELMET_ROOT"

python eval.py \
    --model_name_or_path qwen3b_base \
    --eval_set_path "$EVAL_SET" \
    --tokenizer_local_path "$MODEL_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --tag qwen3b_base_128k_full \
    --api_base_url http://127.0.0.1:10011/v1 \
    --num_workers 32 \
    > "$OUTPUT_DIR/log_eval.txt" 2>&1
