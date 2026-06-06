#!/bin/bash
# Start vLLM serving the LCFT checkpoint-450 (native 131k context, no YaRN).
set -e

MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/checkpoints/lcft_Qwen2.5-3B_PaperMDS_PaperPacked128K_bsz64_steps592_lr8e-6_warmup0.1/checkpoint-450
SERVED_NAME=qwen3b_lcft_ckpt450
PORT=10011
LOG_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/output/qwen3b_lcft_ckpt450_smoke
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm_${SERVED_NAME}.log"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NCCL_IB_HCA=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export VLLM_WORKER_MULTIPROC_METHOD=spawn

pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 2

exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size 8 \
    --max-model-len 131072 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --swap-space 16 \
    --port "$PORT" \
    --host 0.0.0.0 \
    --disable-log-requests \
    >> "$LOG" 2>&1
