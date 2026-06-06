#!/bin/bash
# === 全量32k/64k/128k评估脚本 ===
# 运行 eval_set.json 中定义的所有评估任务
export https_proxy=http://agent.baidu.com:8891 && export http_proxy=http://agent.baidu.com:8891 && export no_proxy=10.52.95.205,localhost,127.0.0.1
python eval.py \
    --model_name_or_path longdoc-A3B-0401-v1p1 \
    --eval_set_path /root/paddlejob/workspace/env_run/backup_longdoc_eval_20260413/HELMET-test-msmarco-32k-no-trunc/eval_set.json \
    --tokenizer_local_path /root/paddlejob/workspace/env_run/backup_longdoc_eval_20260413/HELMET-test/tokenizers/eb45 \
    --output_dir ./output/msmarco_32k_no_truncate_no_thinking \
    --tag msmarco_32k_no_trunc_no_think \
    --api_base_url http://10.52.95.205:10011/v1 \
    --num_workers 10 \
    --disable_truncation \
    > log_eval_set.txt 2>&1
