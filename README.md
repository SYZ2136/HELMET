# HELMET 长文本评测脚本

基于 [HELMET](https://github.com/princeton-nlp/HELMET) 的自包含评测工具集，用于通过本地 vLLM (OpenAI 兼容接口) 对长文本 LLM 进行 128K 上下文长度的基准测试。

仓库**仅包含代码、配置和评测集定义**，不含数据集、模型权重和运行产物 —— 这些通过 `.gitignore` 排除，使用时按需提供。

本项目中的逻辑是评测 Qwen2.5-3b base 的 CPT 后的 ckpt

---

## 目录结构

```
HELMET/
├── eval.py                     # 评测入口
├── arguments.py / data.py / model_utils.py / utils.py
├── configs/                    # YAML 配置（旧版可选）
├── prompts/                    # ALCE in-context demo
├── data/                       # 空目录，按下文结构放置数据集
├── eval_set_*.json             # 评测集定义（任务 + 上下文长度组合）
├── start_vllm_*.sh             # vLLM 服务端启动脚本
├── run_eval_*.sh               # 评测客户端脚本
└── scripts/                    # 后处理工具
```

---

## 评测任务

参考评测集 `eval_set_ckpt596_128k.json`，覆盖 HELMET 论文中的 8 个 128K 任务：

| 类别 | 任务                       | 指标       |
|------|----------------------------|------------|
| CITE | alce_asqa                  | F1         |
| CITE | alce_qampari               | F1         |
| NIAH | json_kv                    | Substring  |
| RAG  | kilt_popqa                 | Substring  |
| RANK | msmarco_rerank_psg         | NDCG@10    |
| NIAH | ruler_niah_mk_2            | Recall     |
| NIAH | ruler_niah_mk_3            | Recall     |
| NIAH | ruler_niah_mv              | Recall     |

所有任务 `input_max_length = 131072`。每个任务的 `generation_max_length` 与 `eval_size` 见 JSON 文件。

---

## 数据集放置

`.gitignore` 保留了 `data/` 目录但忽略其内容。使用前按以下结构填入 HELMET 官方数据：

```
data/
├── alce/
├── json_kv/
├── kilt/
├── msmarco/
└── ruler/
```

如调整文件名或目录，请同步修改对应 `eval_set_*.json` 中的 `test_files` / `demo_files`。

---

## 环境

- Python 3.10+
- `pip install -r requirements.txt`
- vLLM (实测 v0.6.x)；服务端与客户端的 `transformers` 版本要与 checkpoint 兼容

---

## vLLM 并行策略

提供两种服务模式，按模型规模二选一。

### TP=8 单副本（`start_vllm_ckpt596.sh`）

单机 8 卡张量并行，单个 vLLM 实例。**模型大、单卡装不下时**用此模式。

核心参数：
```
--tensor-parallel-size 8
--max-model-len 147456            # 131072 上下文 + 16k 生成 buffer
--gpu-memory-utilization 0.9
--port 10011
```

辅助：
- `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 允许 `max-model-len` 超过 checkpoint 中 `max_position_embeddings` 的声明（适用于训练时已用大 `rope_theta` 实现原生长上下文，但 config 未同步更新的情况）。

### DP=8 多副本（`start_vllm_ckpt477_dp8.sh` / `start_vllm_ckpt592_dp8.sh`）

8 张卡每卡一个独立 vLLM 实例（TP=1，data-parallel），监听 `BASE_PORT..BASE_PORT+7`。**模型小、单卡能装下时**用此模式，配合 `run_eval_*_dp8.sh` 把 8 个数据集分发到 8 个副本，相比 TP=8 大致 8× 加速。

注意点：
- 每个副本独立的 `PROMETHEUS_MULTIPROC_DIR` 和独立的 `VLLM_PORT`（ZMQ 内部端口），避免相互冲突
- 副本逐个启动并探活，前一个 ready 后再起下一个，避免 vLLM 内部端口选择器抢占 HTTP 端口

---

## 客户端核心参数

以 `run_eval_ckpt596.sh` 为例：

```bash
python eval.py \
    --model_name_or_path ckpt596             # 与 vLLM --served-model-name 一致
    --eval_set_path eval_set_ckpt596_128k.json
    --tokenizer_local_path <checkpoint 本地路径>
    --output_dir output/<tag>
    --tag <tag>
    --api_base_url http://127.0.0.1:10011/v1 # vLLM OpenAI 兼容端点
    --num_workers 8                          # 并发请求数
    --disable_truncation                     # 超长输入直接报错而非截断
```

要点：
- `--disable_truncation`：长上下文评测必须保留，防止静默截断造成指标失真
- `--tokenizer_local_path` 指向**本地权重目录**（用于客户端预算 token），与 `--model_name_or_path`（vLLM 暴露名）解耦
- DP 模式下提高 `--num_workers`（16~32）以充分利用多副本

