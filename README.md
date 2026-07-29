# CCIR LRAT Retriever Reproduction

本仓库用于复现“基于 Agent 交互轨迹的检索模型优化”赛题候选检索器。默认 profile 是已在 A 榜取得 `Total 40.1 / Recall 44.8 / Success 21.0 / AvgSteps 15.4` 的 M01；另提供 M10 profile，便于在其 A 榜结果发布后按同一仓库复现最终选择。

## 合规边界

- 基础权重只使用组委会允许的 `Qwen/Qwen3-Embedding-0.6B`。
- 训练监督只来自组委会发布的 `Yuqi-Zhou/LRAT-Train`。
- 不生成新 trajectory，不调用外部 API，不使用外部语料、教师模型、其他检索器权重或外部模型推理结果。
- 原始 trajectory 和组委会指定的离线 corpus 只用于追溯校验，不会被扩写、改写或用于生成新训练样本。
- 仓库不包含训练数据、trajectory、离线 corpus、模型权重、checkpoint、缓存、日志或凭据。

`DATA_SOURCES.json` 固定了官方输入、基础权重及离线 corpus 的版本、大小和 SHA-256。任何输入身份不符时，预处理和训练入口都会拒绝继续。

## 两个可复现 profile

| Profile | 数据 | 训练差异 | 权重 SHA-256 | 已知 A 榜 |
|---|---|---|---|---|
| M01（默认） | 官方 96,504 条 pairs 原样训练 | LR `1e-6`，1 epoch | `b25b3b08...e02501` | Total `40.1` |
| M10 | 从同一官方 pairs 按 normalized query 做固定 SHA-256 分组，训练 94,113 条 | LR `2e-6`，1 epoch | `cea87cca...a9984` | 2026-07-29 已提交，待评测 |

M10 的切分不是新轨迹或外部数据：它只把完整 normalized-query 组确定性分配到 train/dev/locked-test，训练行逐字节来自官方 pairs。locked test 不参与 checkpoint、超参数或方法选择。

## 环境

参考环境：Python 3.10.16、2× NVIDIA A40、CUDA 12.6。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

准备以下官方输入：

```text
/data/LRAT-training-pairs.jsonl
/data/LRAT-trajectories.tar.gz
/data/offline_corpus.jsonl
/models/Qwen3-Embedding-0.6B/
```

文件身份必须与 `DATA_SOURCES.json` 一致。训练代码不会自动下载或静默替换输入。

## M01：默认 B 榜复现流程

先从原 trajectory 构建逐行 provenance：

```bash
python code/build_provenance.py \
  --trajectory-archive /data/LRAT-trajectories.tar.gz \
  --pairs /data/LRAT-training-pairs.jsonl \
  --tokenizer /models/Qwen3-Embedding-0.6B \
  --output-root work/provenance \
  --expected-rows 96504 \
  --expected-pairs-sha256 dd75a3f1970438f0905a3e3e93e3d98dc1122cdb0e054ba87159a9368afbe1b9
```

再校验官方 pairs、trajectory provenance 与离线 corpus。通过后，输出训练文件与官方 pairs 逐字节相同：

```bash
python code/preprocess.py \
  --input /data/LRAT-training-pairs.jsonl \
  --output work/m01/train.jsonl \
  --manifest work/m01/preprocess_manifest.json \
  --trajectory-provenance work/provenance/provenance.jsonl \
  --corpus /data/offline_corpus.jsonl \
  --require-full-traceability
```

先做只读 dry-run，确认模型、数据、manifest 和最终训练命令：

```bash
python code/train.py \
  --base-model /models/Qwen3-Embedding-0.6B \
  --train-data work/m01/train.jsonl \
  --preprocess-manifest work/m01/preprocess_manifest.json \
  --output-dir outputs/m01 \
  --cache-dir cache/m01 \
  --dry-run
```

删除最后的 `--dry-run` 即启动两卡完整一轮训练。

## M10：可选 profile

M10 必须先完成上面的 M01 强校验，再从已验收的官方 pairs 生成固定 query-disjoint 切分：

```bash
python profiles/m10/prepare_split.py \
  --source work/m01/train.jsonl \
  --output-root work/m10/early_stop_v1 \
  --dev-queries 1500 \
  --test-queries 500 \
  --salt ccir-early-stop-v1 \
  --write-train
```

训练入口会再次验证源 SHA、训练 SHA、行数、切分 salt 和 train/dev/test 零 query 重叠：

```bash
python profiles/m10/train.py \
  --config profiles/m10/config.yaml \
  --base-model /models/Qwen3-Embedding-0.6B \
  --train-data work/m10/early_stop_v1/train.jsonl \
  --split-manifest work/m10/early_stop_v1/manifest.json \
  --output-dir outputs/m10 \
  --cache-dir cache/m10 \
  --dry-run
```

删除最后的 `--dry-run` 即启动训练。

## 推理

默认 `competition` contract 对齐公开 A 榜 pipeline：query 使用官方检索指令前缀，query/document 最大长度为 8192/4096，last-token pooling，L2 normalization，输出 1024 维向量。

```bash
python code/inference.py \
  --checkpoint /models/final-checkpoint \
  --input queries.jsonl \
  --output query_embeddings.jsonl \
  --mode query \
  --contract competition
```

document 模式把 `--mode query` 改为 `--mode document`。默认输入每行含 `id`、`text`，输出每行含 `id`、`embedding`。

## 验证

```bash
python -m unittest discover -s tests -v
python -m compileall -q code profiles tests
```

最终 B 榜模型仍以平台最后一次提交所对应的 checkpoint 为准。仓库中的 profile、模型 SHA 和提交结果必须保持一致。

## 来源与许可

- 官方数据与代码：[Yuqi-Zhou/LRAT-Train](https://huggingface.co/datasets/Yuqi-Zhou/LRAT-Train)、[Yuqi-Zhou/LRAT](https://github.com/Yuqi-Zhou/LRAT)
- 基础模型：[Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- `code/vendor/FlagEmbedding/` 是训练入口实际使用的最小源码快照，其 MIT 许可证保存在 `code/vendor/FlagEmbedding/LICENSE`。

本仓库中的复现代码用于本次竞赛审计与复现；上游数据、模型和 vendored 源码分别遵循其原始许可。
