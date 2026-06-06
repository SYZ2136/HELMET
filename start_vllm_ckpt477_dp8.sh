#!/bin/bash
# Start 8 independent vLLM replicas (DP=8, TP=1) serving the entropylong
# checkpoint-477 — one replica per GPU, one HTTP port each.
#
# Rationale: Qwen2.5-3B is small enough that a single TP=8 replica wastes
# compute (per-rank attention dwarfed by all-reduce) and KV cache budget
# (only one global cache pool). Replicating the model 8x and sharding the
# eval workload by dataset removes the cross-rank communication entirely
# and gives each dataset its own dedicated 80GB KV cache.
#
# ckpt-477 already carries native 128K config (rope_theta=16e6,
# max_position_embeddings=131072, rope_scaling=null) — DO NOT override
# rope_scaling here; we want the post-training behavior, not YaRN.
set -e

MODEL_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/entropylong/checkpoints/lcft_Qwen2.5-3B_entropylong_128k_EntropyLong128K_bsz64_steps477_lr8e-6_warmup0.1/checkpoint-477
SERVED_NAME=qwen3b_lcft_ckpt477
# HTTP API ports for the 8 replicas. We deliberately pick 18011..18018
# (NOT 10011..10018): vLLM's internal ZMQ/IPC components pick random ports
# in the ~10000-12000 range, which collided with our API ports and caused
# EADDRINUSE on later replicas. 18000+ is well clear of that range while
# still below the kernel's ephemeral range (default 32768-60999).
BASE_PORT=18011
NUM_REPLICAS=8

LOG_DIR=/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/output/qwen3b_lcft_ckpt477_dp8
mkdir -p "$LOG_DIR"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate prolong

export NCCL_IB_HCA=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Kill any prior vLLM listeners — be aggressive, then wait long enough for
# the kernel to release ports out of TIME_WAIT.
pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
pkill -9 -f "from multiprocessing.spawn import spawn_main" 2>/dev/null || true
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    fuser -k -9 ${PORT}/tcp 2>/dev/null || true
done
sleep 8

# Wipe stale prometheus multiproc dirs from previous runs (the bare /tmp/tmpXXX
# dirs vLLM leaves behind cause cross-process FileNotFoundError races when
# multiple engines start simultaneously).
rm -rf /tmp/vllm_prom_ckpt477_gpu* 2>/dev/null || true

PIDS=()
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    LOG="$LOG_DIR/vllm_gpu${i}.log"
    PROM_DIR=/tmp/vllm_prom_ckpt477_gpu${i}
    mkdir -p "$PROM_DIR"
    echo "[start_vllm] launching replica $i on GPU $i, port $PORT, log $LOG"
    # Per-replica PROMETHEUS_MULTIPROC_DIR isolates the multiproc gauge files
    # so the 8 engines do not race on a shared /tmp/tmpXXX directory.
    # VLLM_PORT pins vLLM's internal ZMQ/IPC port range away from our HTTP
    # ports (10011..10018) — without this, the engine's auto-picked internal
    # ports occasionally collide with the next replica's listening port and
    # that replica fails with EADDRINUSE.
    CUDA_VISIBLE_DEVICES=$i \
    PROMETHEUS_MULTIPROC_DIR="$PROM_DIR" \
    prometheus_multiproc_dir="$PROM_DIR" \
    VLLM_PORT=$((30000 + i * 10)) \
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
    # Wait for THIS replica to come up before launching the next one. This
    # serialization is critical: parallel launches let vLLM's internal port
    # picker (torch.distributed / ZMQ) randomly grab a port in our HTTP range
    # before the next replica binds it, causing EADDRINUSE on odd replicas.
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
