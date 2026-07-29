# CCIR LRAT Retriever — M10 Reproduction

本仓库默认复现 M10：在组委会允许的 `Qwen3-Embedding-0.6B` 和 LRAT 官方数据上进行 query-disjoint 数据隔离，并以学习率 `2e-6` 完整训练一轮。

M10 的正式 A 榜结果：

| Total | Recall | Success | Avg Steps | Agent |
|---:|---:|---:|---:|---|
| **40.6** | **46.3** | **21.1** | 16.0 | Qwen3.5-4B |

M01 对照结果为 `40.1 / 44.8 / 21.0 / 15.4`。M10 的优势主要来自 Recall `+1.5`，Success `+0.1`；代价是 Avg Steps 增加 `0.6`。仓库因此将 M10 设为 B 榜默认模型，M01 仅保留为可审计的回退 profile。

公开 M10 checkpoint：

```text
Hugging Face: Seraphic663/lrat-qwen3-0.6b-lr2e6-full-20260729
HF commit: 9cdfdba51359ec65069a748cf8c00c55477016bb
model.safetensors SHA-256:
cea87cca521abd46c3e45ae53cd3b8f65b8216348c373fcc9698d69f133a9984
```

## B榜提交对应关系

本仓库与 B榜提交中的两个外部字段一一对应：

```json
{"date":"2026-07-30","hf_repo_id":"Seraphic663/lrat-qwen3-0.6b-lr2e6-full-20260729","github_repo_url":"https://github.com/seraphic663/ccir-lrat-retriever"}
```

| B榜要求 | 本提交 |
|---|---|
| 全量 checkpoint | HF 仓库根目录中的 M10，全量 `model.safetensors`，不是 LoRA/adapter |
| 训练代码 | 本 GitHub 仓库 `code/` |
| 数据预处理 | `code/build_provenance.py`、`code/preprocess.py`、`code/prepare_split.py` |
| 训练入口 | `code/train.py` |
| 推理入口 | `code/inference.py` |
| 配置 | `code/config.yaml` |
| 依赖 | `requirements.txt` |
| 运行说明 | 本 README |
| 数据来源声明 | `DATA_SOURCES.json`、`COMPLIANCE.md` |

公开 GitHub 仓库不重复存放 2.38GB checkpoint，也不存放比赛数据。提交给主办方的最终复现压缩包按以下结构生成：

```text
submission_B_m10_final_20260730.zip
└── submission_B_m10_final_20260730/
    ├── code/
    │   ├── build_provenance.py  # 原 trajectory 追溯
    │   ├── preprocess.py        # 官方 pairs/corpus 强校验
    │   ├── prepare_split.py     # query-disjoint 数据切分
    │   ├── train.py             # M10 训练主脚本
    │   ├── inference.py         # 推理脚本
    │   ├── config.yaml          # M10 固定训练配置
    │   └── vendor/              # 最小训练运行时及许可证
    ├── checkpoint/              # 与 HF M10 相同的全量推理权重
    ├── evidence/                # 来源追溯与 split manifest
    ├── requirements.txt         # Python 依赖
    ├── README.md                # 环境、训练、推理说明
    ├── DATA_SOURCES.json        # 官方输入身份
    ├── COMPLIANCE.md            # 数据合规边界
    ├── MODEL_IDENTITY.json      # HF/GitHub/checkpoint 不可变身份
    ├── BUILD_MANIFEST.json      # 包内逐文件 SHA-256
    └── validate_submission.py   # 离线验收入口
```

主办方示例中的四个核心文件 `preprocess.py / train.py / inference.py / config.yaml` 均位于 `code/`；本提交额外保留 provenance、split、manifest 和 validator，是为了让所有训练数据可追溯并降低独立复现歧义。

## 一句话流程

```text
官方 pairs + 原 trajectory + 离线 corpus
  → 全量来源追溯
  → normalized-query 整组隔离
  → 94,113 条官方训练行
  → Qwen3-Embedding-0.6B / LR 2e-6 / 1 epoch
  → M10
```

M10 不生成新 trajectory，不调用外部 API，不增加外部语料，也不使用教师模型、其他 retriever 权重或外部模型推理结果。

## M10 到底做了什么

### 1. 验证官方输入

训练监督只来自组委会发布的 `LRAT-training-pairs.jsonl`：

```text
rows:   96,504
bytes:  3,883,089,616
SHA-256:
dd75a3f1970438f0905a3e3e93e3d98dc1122cdb0e054ba87159a9368afbe1b9
```

`code/build_provenance.py` 将每条 pair 对应回原始 trajectory；`code/preprocess.py` 同时核验全部负例 ID、官方权重推导和离线 corpus 文档文本。两道检查均通过后，状态才会成为 `full_raw_traceability_verified`。

原 trajectory 和 corpus 仅用于验证来源，不会生成或扩写训练样本。

### 2. 按 query 整组隔离

`code/prepare_split.py` 对 query 执行：

```text
strip → 合并连续空白 → Unicode casefold
```

归一化后相同的 query 必须整体进入同一个集合。所有非空 query 组按以下键确定性排序：

```text
SHA-256("ccir-early-stop-v1" + NUL + normalized_query)
```

然后分配：

| 集合 | 数量 |
|---|---:|
| dev | 前 1,500 个 query 组 |
| locked test | 接下来 500 个 query 组 |
| train | 剩余 query 组 |

最终训练集：

```text
rows:   94,113
bytes:  3,784,989,300
SHA-256:
158eb3843e8e022b5b0d7e64446ddf0782e2ad1aaa830f9f5aa3fb3b06c835c9
train/dev/test normalized-query overlap: 0
```

这一步只选择官方 pair 行，不编辑 pair 内容、不创造新监督。原文件唯一一条空 query 保留在 train。

### 3. 完整训练一轮

M10 从原始 M00 权重独立训练，不从 M01、M07、M12 或其他参赛模型继续训练。

| 参数 | 值 |
|---|---|
| Base model | Qwen3-Embedding-0.6B |
| GPU | 2 |
| Train rows | 94,113 |
| Epoch | 1 |
| Optimizer steps | 11,764 |
| Per-device batch | 1 |
| Gradient accumulation | 4 |
| Effective query batch | 8 |
| Group size | 6（1 positive + 5 negatives） |
| Learning rate | `2e-6` |
| Warmup ratio | 0.1 |
| Temperature | 0.02 |
| Query / passage length | 128 / 512 |
| Cross-device negatives | enabled |
| Pooling | last token |
| Embedding normalization | L2 |
| Precision | bf16 |
| Seed / data seed | 20260716 |
| Official `reweight_rate` | retained |

M01 使用 `1e-6`；M10 的主要实验变量是把学习率提高到 `2e-6`。在相同 query-disjoint 数据上的 M07（`1e-6`）A榜为 39.5，而 M10 为 40.6，因此现有证据支持更充分的一轮更新是主要提升来源。

正式 M10 训练曾因服务器重启在 7,385 step 后中断，随后从完整 `checkpoint-6000` 恢复模型、optimizer、scheduler 和 RNG 状态，并 clean 完成 11,764/11,764。复现时可直接不间断训练；`--resume-from-checkpoint` 仅用于同样的故障恢复。

### 4. 只用 dev 诊断

训练完成后在 query-disjoint dev1500 上独立加载评测：

| R@1 | R@5 | R@10 | MRR |
|---:|---:|---:|---:|
| 0.630000 | 0.905333 | 0.974667 | 0.752016 |

locked test 没有用于模型、checkpoint 或超参数选择。最终结论来自正式 A 榜，而不是把本地 dev 当成独立比赛成绩。

## 为什么默认选择 M10 面向 B 榜

A榜 Agent 是 Qwen3.5-4B；B榜将使用多个、规模最高约 300B 的 Agent。不同 Agent 会产生更丰富的 query 表达和检索行为，因此不能保证 A榜排序原样迁移。

选择 M10 的依据是：

- query-disjoint 隔离减少对重复 query 的依赖；
- 正式 A榜 Recall 比 M01 高 1.5，Success 没有下降；
- 更强 Agent 通常更有能力利用召回到的额外证据；
- M10 没有绑定某个 Agent 的生成结果或外部蒸馏信号；
- 流程仍然简单、确定、可追溯。

风险也明确：M10 的 Avg Steps 比 M01 多 0.6，且更高学习率可能更贴近当前 LRAT 分布。因此“对多 Agent 泛化更好”是当前最合理选择，不是已被 B榜证明的事实。`profiles/m01/` 保留完整回退入口。

## 环境

参考环境：

```text
Python 3.10.16
PyTorch 2.7.0 + CUDA 12.6
Transformers 4.53.2
2 × NVIDIA A40
```

安装：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

准备以下允许输入，实际文件身份必须与 `DATA_SOURCES.json` 一致：

```text
/data/LRAT-training-pairs.jsonl
/data/LRAT-trajectories.tar.gz
/data/offline_corpus.jsonl
/models/Qwen3-Embedding-0.6B/
```

代码不会自动下载、替换或混入其他来源。

## 从官方数据复现 M10

### 第一步：构建 trajectory provenance

```bash
python code/build_provenance.py \
  --trajectory-archive /data/LRAT-trajectories.tar.gz \
  --pairs /data/LRAT-training-pairs.jsonl \
  --tokenizer /models/Qwen3-Embedding-0.6B \
  --output-root work/provenance \
  --expected-rows 96504 \
  --expected-pairs-sha256 dd75a3f1970438f0905a3e3e93e3d98dc1122cdb0e054ba87159a9368afbe1b9
```

### 第二步：关闭完整来源追溯门槛

```bash
python code/preprocess.py \
  --input /data/LRAT-training-pairs.jsonl \
  --output work/verified/LRAT-training-pairs.jsonl \
  --manifest work/verified/preprocess_manifest.json \
  --trajectory-provenance work/provenance/provenance.jsonl \
  --corpus /data/offline_corpus.jsonl \
  --require-full-traceability
```

### 第三步：生成固定 query-disjoint split

```bash
python code/prepare_split.py \
  --source work/verified/LRAT-training-pairs.jsonl \
  --output-root work/m10/early_stop_v1 \
  --dev-queries 1500 \
  --test-queries 500 \
  --salt ccir-early-stop-v1 \
  --write-train
```

### 第四步：先 dry-run

```bash
python code/train.py \
  --base-model /models/Qwen3-Embedding-0.6B \
  --source-pairs work/verified/LRAT-training-pairs.jsonl \
  --source-manifest work/verified/preprocess_manifest.json \
  --train-data work/m10/early_stop_v1/train.jsonl \
  --split-manifest work/m10/early_stop_v1/manifest.json \
  --output-dir outputs/m10 \
  --cache-dir cache/m10 \
  --dry-run
```

dry-run 会依次验证：

1. M00 权重 SHA；
2. 官方 pairs SHA 和完整 trajectory/corpus manifest；
3. M10 train SHA；
4. split salt、dev/test 数量与零 query overlap；
5. 最终两卡训练命令。

只有看到：

```text
full_raw_traceability_and_query_disjoint_split_verified
```

才应启动训练。删除 `--dry-run` 即运行完整训练。

## 推理

默认 `competition` contract 对齐公开 A 榜 pipeline：query 使用官方检索指令前缀，query/document 最大长度为 8192/4096，last-token pooling，L2 normalization，输出 1024 维向量。

```bash
python code/inference.py \
  --checkpoint /models/m10-checkpoint \
  --input queries.jsonl \
  --output query_embeddings.jsonl \
  --mode query \
  --contract competition
```

document 模式把 `--mode query` 改为 `--mode document`。输入默认每行含 `id`、`text`；输出每行含 `id`、`embedding`。

## M01 回退

M01 的原始配置和训练入口保存在：

```text
profiles/m01/config.yaml
profiles/m01/train.py
```

它使用完整官方 96,504 pairs、学习率 `1e-6`、完整一轮训练。M01 不再是仓库默认模型，但仍可用于结果复核或 B榜回退。

## 验收

```bash
python -m unittest discover -s tests -v
python -m compileall -q code profiles tests
```

## 来源与许可

- 官方数据与代码：[Yuqi-Zhou/LRAT-Train](https://huggingface.co/datasets/Yuqi-Zhou/LRAT-Train)、[Yuqi-Zhou/LRAT](https://github.com/Yuqi-Zhou/LRAT)
- 基础模型：[Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- `code/vendor/FlagEmbedding/` 是实际训练入口使用的最小源码快照，其 MIT 许可证位于 `code/vendor/FlagEmbedding/LICENSE`。

本仓库不包含竞赛数据或模型权重；上游数据、模型和 vendored 源码分别遵循其原始许可。
