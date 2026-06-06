#!/bin/bash
# Start 8 independent vLLM replicas (DP=8, TP=1) serving the paper_packing
# checkpoint-592 — one replica per GPU, one HTTP port each.
#
# Identical logic to start_vllm_ckpt477_dp8.sh; only the checkpoint path,
# served name, log dir, port range, and prometheus dirs differ. ckpt-592
# also carries native 128K config (rope_theta=16e6, rope_scaling=null) — do
# NOT override rope_scaling here.
set -e

MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing/checkpoints/lcft_Qwen2.5-3B_PaperMDS_PaperPacked128K_bsz64_steps592_lr8e-6_warmup0.1/checkpoint-592
SERVED_NAME=qwen3b_lcft_ckpt592
# Distinct port range from ckpt-477 (18011..18018) so both can coexist if
# desired. 18021..18028 is still well clear of vLLM's internal ZMQ range
# and below the kernel's ephemeral range.
BASE_PORT=18021
NUM_REPLICAS=8

LOG_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/output/qwen3b_lcft_ckpt592_dp8
mkdir -p "$LOG_DIR"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

export NCCL_IB_HCA=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Kill any prior vLLM listeners on these ports before relaunching.
pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
pkill -9 -f "from multiprocessing.spawn import spawn_main" 2>/dev/null || true
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    fuser -k -9 ${PORT}/tcp 2>/dev/null || true
done
sleep 8

# Wipe stale prometheus multiproc dirs from previous runs.
rm -rf /tmp/vllm_prom_ckpt592_gpu* 2>/dev/null || true

PIDS=()
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    LOG="$LOG_DIR/vllm_gpu${i}.log"
    PROM_DIR=/tmp/vllm_prom_ckpt592_gpu${i}
    mkdir -p "$PROM_DIR"
    echo "[start_vllm] launching replica $i on GPU $i, port $PORT, log $LOG"
    # VLLM_PORT pins vLLM's internal ZMQ/IPC port range away from our HTTP
    # ports — pick a different offset from ckpt-477's 30000+ to avoid clash
    # if both checkpoints are served simultaneously.
    CUDA_VISIBLE_DEVICES=$i \
    PROMETHEUS_MULTIPROC_DIR="$PROM_DIR" \
    prometheus_multiproc_dir="$PROM_DIR" \
    VLLM_PORT=$((31000 + i * 10)) \
    nohup python -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_DIR" \
        --served-model-name "$SERVED_NAME" \
        --tensor-parallel-size 1 \
        --max-model-len 131072 \
        --dtype bfloat16 \
        --gpu-memory-utilization 0.9 \
        --enable-prefix-caching \
        --swap-space 16 \
        --port "$PORT" \
        --host 0.0.0.0 \
        --disable-log-requests \
        --disable-frontend-multiprocessing \
        > "$LOG" 2>&1 &
    PID=$!
    PIDS+=($PID)
    # Serialize startup: wait for THIS replica to come up before launching
    # the next one (avoids vLLM's internal port picker grabbing our HTTP
    # ports).
    DEADLINE=$(( $(date +%s) + 600 ))
    while true; do
        if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
            echo "[start_vllm] replica $i (port $PORT) READY"
            break
        fi
        if ! kill -0 $PID 2>/dev/null; then
            echo "[start_vllm] replica $i (port $PORT) DIED — see $LOG"
            exit 1
        fi
        if [ $(date +%s) -gt $DEADLINE ]; then
            echo "[start_vllm] TIMEOUT waiting for replica $i on port $PORT — see $LOG"
            exit 1
        fi
        sleep 5
    done
done

echo "[start_vllm] all $NUM_REPLICAS replicas ready on ports $BASE_PORT..$((BASE_PORT + NUM_REPLICAS - 1))"
