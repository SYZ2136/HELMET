#!/bin/bash
# Start a vLLM OpenAI-compatible server for checkpoint-596 (TP=8).
# Usage: bash start_vllm_ckpt596.sh
set -e

MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/checkpoints/lcft_Qwen2.5-3B_PaperMDS_PaperPacked128K_bsz64_steps596_lr8e-6_warmup0.1/checkpoint-596
PORT=${PORT:-10011}
SERVED_NAME=${SERVED_NAME:-ckpt596}
LOG_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/output/ckpt596_128k
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm_$(hostname).log"

# Activate prolong conda env (ships full vllm with vllm.entrypoints).
source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NCCL_IB_HCA=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# checkpoint config.json has max_position_embeddings=32768 but rope_theta=16M was
# trained for 128k native context — allow vLLM to use --max-model-len > 32768.
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# kill any prior instance on the same port
fuser -k ${PORT}/tcp 2>/dev/null || true
sleep 1

# Checkpoint trained at 128k with rope_theta=16M; no YaRN scaling needed.
# Buffer to 147456 to cover 131072 input + generation tokens.
exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size 8 \
    --max-model-len 147456 \
    --gpu-memory-utilization 0.9 \
    --port "$PORT" \
    --host 0.0.0.0 \
    --disable-log-requests \
    >> "$LOG" 2>&1
