#!/bin/bash
# Start vLLM serving Qwen2.5-3B base, with YaRN extended to ~147k context.
# YaRN config baked into the model's config.json (factor=4.5, original=32768).
set -e

MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/Qwen2.5-3B
SERVED_NAME=qwen3b_base
PORT=10011
LOG_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/output/qwen3b_base_128k_full
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm_${SERVED_NAME}.log"

# Activate prolong conda env (where vllm.entrypoints.openai.api_server lives).
source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NCCL_IB_HCA=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# kill any prior listener on the same port
fuser -k ${PORT}/tcp 2>/dev/null || true
sleep 1

# Qwen2.5-3B base: bf16 weights, 8-way TP, max_model_len matches YaRN target.
exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size 8 \
    --max-model-len 147456 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --swap-space 16 \
    --port "$PORT" \
    --host 0.0.0.0 \
    --disable-log-requests \
    >> "$LOG" 2>&1
