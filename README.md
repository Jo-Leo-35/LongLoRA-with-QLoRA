# LongLoRA — Refactored Long-Context Fine-Tuning Framework

[![Paper](https://img.shields.io/badge/Paper-Arxiv-green)](https://arxiv.org/abs/2309.12307)
[![Huggingface Models](https://img.shields.io/badge/Models-Huggingface-blue)](https://huggingface.co/Yukang)
[![Data](https://img.shields.io/badge/Data-LongAlpaca%2012k-orange)](https://huggingface.co/datasets/Yukang/LongAlpaca-12k)
[![Code License](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

**English** | **[中文](README_zh.md)**

> Forked from [LongLoRA](https://github.com/dvlab-research/LongLoRA) (ICLR 2024 Oral) by Yukang Chen et al.
> Refactored into a modular, production-ready framework with one-click RunPod deployment, Docker support, and streamlined training pipelines.

---

## What Changed from the Original

The original LongLoRA repository is a research codebase — powerful but spread across 20+ standalone scripts with duplicated logic. This fork reorganizes everything into a clean, maintainable structure while preserving full functionality:

| Area | Original | This Fork |
|------|----------|-----------|
| **Structure** | 20+ flat scripts | Modular `src/` package (training / inference / evaluation / models / utils) |
| **SFT Scripts** | 4 near-identical variants | 1 unified `sft.py` with `--prompt_template` flag |
| **Attention Modules** | 2 separate files (training vs SFT) | 1 unified `llama_attn_replace.py` |
| **Inference** | 2 scripts (standard + QLoRA) | 1 unified `inference.py` with `--quantize_4bit` flag |
| **Deployment** | Manual setup | One-click RunPod script + Docker + Makefile |
| **Monitoring** | None | TensorBoard built-in (`--report_to tensorboard`) |
| **Security** | Hardcoded HF tokens in source | `HF_TOKEN` environment variable |
| **LoRA Saving** | Manual extraction | `SavePeftModelCallback` auto-saves adapter-only checkpoints |
| **Code Duplication** | ~70% across SFT variants | Eliminated via shared utilities |

All original files are preserved in `other/` for reference.

---

## Gemma Support & LoRA Target Layers

The original LongLoRA only supports LLaMA and GPT-NeoX architectures. This fork extends it to support **Google Gemma** (including `gemma-3-27b-it`) as the default base model for SFT and QLoRA training.

### Which layers are modified

LoRA adapters are injected into 4 attention projection layers inside each Transformer block:

| Layer | Role | Description |
|-------|------|-------------|
| `q_proj` | Query projection | Maps hidden states to query vectors |
| `k_proj` | Key projection | Maps hidden states to key vectors |
| `v_proj` | Value projection | Maps hidden states to value vectors |
| `o_proj` | Output projection | Projects concatenated attention heads back to hidden dimension |

These are the same projection layers used across LLaMA and Gemma architectures. The LoRA config uses **rank 8**, **alpha 16**, and **no dropout** — keeping the adapter lightweight (~35 MB for a 27B model) while preserving fine-tuning quality.

```
Gemma-3-27b-it Transformer Block
├── Self-Attention
│   ├── q_proj  ← LoRA (rank=8, alpha=16)
│   ├── k_proj  ← LoRA (rank=8, alpha=16)
│   ├── v_proj  ← LoRA (rank=8, alpha=16)
│   └── o_proj  ← LoRA (rank=8, alpha=16)
├── LayerNorm
├── Feed-Forward (MLP)
│   ├── gate_proj
│   ├── up_proj
│   └── down_proj
└── LayerNorm
```

For GPT-NeoX models, the targets switch to `query_key_value` and `dense` (handled automatically).

---

## Table of Contents

1. [Gemma Support & LoRA Target Layers](#gemma-support--lora-target-layers)
2. [Quick Start](#quick-start)
3. [Project Structure](#project-structure)
4. [RunPod Deployment](#runpod-deployment)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Inference & Demo](#inference--demo)
8. [Docker](#docker)
9. [Available Models](#available-models)
10. [Citation](#citation)
11. [Acknowledgement](#acknowledgement)

---

## Quick Start

```bash
# Clone
git clone https://github.com/Jo-Leo-35/LongLoRA-with-QLoRA.git && cd LongLoRA-with-QLoRA

# Install dependencies
make install
# or manually:
pip install -r requirements.txt && pip install flash-attn --no-build-isolation

# Train (LoRA SFT, 8 GPUs)
make train-sft NPROC=8 SFT_MODEL=meta-llama/Llama-2-7b-chat-hf DATA_PATH=your_data.json

# Or one-click on RunPod
bash scripts/runpod_deploy.sh
```

---

## Project Structure

```
LongLoRA/
├── src/
│   ├── training/
│   │   ├── fine_tune.py          # Context extension (full FT / LoRA)
│   │   ├── sft.py                # Unified SFT (alpaca / sqlcoder / llama2)
│   │   └── sft_qlora.py          # QLoRA SFT (4-bit quantized)
│   ├── inference/
│   │   ├── inference.py           # Batch inference (supports --quantize_4bit)
│   │   └── demo.py                # Gradio web demo
│   ├── evaluation/
│   │   ├── eval_perplexity.py     # Single-GPU perplexity
│   │   ├── eval_distributed.py    # Multi-GPU distributed perplexity
│   │   └── eval_passkey.py        # Passkey retrieval benchmark
│   ├── models/
│   │   ├── llama_attn_replace.py  # Unified S2-Attention (LLaMA)
│   │   ├── gptneox_attn_replace.py # S2-Attention (GPT-NeoX)
│   │   └── lora_utils.py          # LoRA merge / extract CLI
│   ├── streaming/                  # StreamingLLM inference
│   └── utils/
│       ├── common.py               # Tokenizer, prompts, data helpers
│       └── model_loader.py         # Model/tokenizer loading + RoPE scaling
├── configs/deepspeed/              # ZeRO-2, ZeRO-2 (LoRA), ZeRO-3
├── scripts/                        # Shell launchers (train, eval, infer, deploy)
├── docker/                         # Dockerfile, Dockerfile.dev, docker-compose.yml
├── other/                          # Archived original scripts (git-ignored)
├── Makefile                        # make train, make eval, make docker-build, ...
└── requirements.txt
```

---

## RunPod Deployment

Spin up a RunPod instance (recommended: 4x A100 or H100), clone the repo, and run one command:

```bash
bash scripts/runpod_deploy.sh
```

This script handles everything:
1. Installs all dependencies (PyTorch, DeepSpeed, flash-attn, etc.)
2. Downloads a demo dataset (Stanford Alpaca 52k) if none is provided
3. Launches TensorBoard on port 6006 for real-time monitoring
4. Starts multi-GPU LoRA training with DeepSpeed ZeRO-2

All parameters are configurable via environment variables:

```bash
NUM_GPUS=4 \
MODEL_NAME=google/gemma-3-27b-it \
DATA_PATH=/workspace/my_data.json \
PROMPT_TEMPLATE=alpaca \
MAX_SEQ_LEN=4096 \
LEARNING_RATE=2e-5 \
NUM_EPOCHS=3 \
BATCH_SIZE=1 \
GRAD_ACCUM=32 \
HF_TOKEN=hf_xxx \
bash scripts/runpod_deploy.sh
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_NAME` | `google/gemma-3-27b-it` | HuggingFace model ID |
| `NUM_GPUS` | `4` | Number of GPUs |
| `MAX_SEQ_LEN` | `4096` | Maximum sequence length |
| `BATCH_SIZE` | `1` | Per-device batch size |
| `GRAD_ACCUM` | `32` | Gradient accumulation steps |
| `LEARNING_RATE` | `2e-5` | Learning rate |
| `NUM_EPOCHS` | `3` | Training epochs |
| `PROMPT_TEMPLATE` | `alpaca` | Prompt format: `alpaca` / `sqlcoder` / `llama2` |
| `DS_CONFIG` | `configs/deepspeed/zero2_lora.json` | DeepSpeed config |
| `TEST_MODE` | `False` | Quick test with 100 samples |
| `HF_TOKEN` | *(empty)* | HuggingFace token for gated models |

Access TensorBoard via RunPod's HTTP proxy on port 6006.

---

## Training

### Context Extension (Full FT / LoRA)

Extend a model's context window (e.g. 4k to 32k+):

```bash
make train NPROC=8 MODEL=meta-llama/Llama-2-7b-hf

# Or directly:
torchrun --nproc_per_node=8 -m src.training.fine_tune \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --bf16 True \
    --output_dir ./output \
    --model_max_length 8192 \
    --use_flash_attn True \
    --low_rank_training True \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-5 \
    --deepspeed configs/deepspeed/zero2.json \
    --tf32 True \
    --max_steps 1000
```

- `--low_rank_training False` for full fine-tuning (more VRAM, slightly better quality)
- `--use_flash_attn False` if running on V100 or without flash-attn

### Supervised Fine-Tuning (SFT)

```bash
make train-sft NPROC=8 SFT_MODEL=meta-llama/Llama-2-7b-chat-hf DATA_PATH=data.json

# Or directly:
torchrun --nproc_per_node=8 -m src.training.sft \
    --model_name_or_path meta-llama/Llama-2-7b-chat-hf \
    --data_path data.json \
    --prompt_template alpaca \
    --bf16 True \
    --output_dir ./output \
    --model_max_length 16384 \
    --use_flash_attn True \
    --low_rank_training True \
    --num_train_epochs 5 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-5 \
    --deepspeed configs/deepspeed/zero2.json
```

Key flags:
- `--prompt_template alpaca|sqlcoder|llama2` — switch prompt format
- `--use_lora_trainer True` — optimizer that only updates LoRA parameters
- `--test_mode True --test_samples 100` — quick pipeline validation
- Use `src.training.sft_qlora` for 4-bit QLoRA training

### Text-to-SQL Fine-Tuning

Use `--prompt_template sqlcoder` to fine-tune for SQL generation. The template auto-injects a database schema into each prompt:

```bash
torchrun --nproc_per_node=4 -m src.training.sft \
    --model_name_or_path google/gemma-3-27b-it \
    --data_path sql_data.json \
    --prompt_template sqlcoder \
    --bf16 True \
    --output_dir ./sql_output \
    --model_max_length 4096 \
    --use_flash_attn True \
    --low_rank_training True \
    --use_lora_trainer True \
    --deepspeed configs/deepspeed/zero2_lora.json
```

Data format (JSON array):
```json
[
  {
    "Query": "How many users signed up last month?",
    "SQL": "SELECT COUNT(*) FROM users WHERE created_at >= DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month')"
  }
]
```

Provide your DDL schema via `src/data/ddl.py` (export a `DDL` string constant with your database schema).

### LoRA Weight Operations

```bash
# Extract trainable weights from checkpoint
python3 -m src.models.lora_utils extract \
    --checkpoint_path ./output \
    --trainable_params "embed,norm"

# Merge LoRA adapter into base model
make merge-weights BASE_MODEL=meta-llama/Llama-2-7b-hf PEFT_MODEL=./output SAVE_PATH=./merged

# Or directly:
python3 -m src.models.lora_utils merge \
    --base_model meta-llama/Llama-2-7b-hf \
    --peft_model ./output \
    --context_size 8192 \
    --save_path ./merged
```

---

## Evaluation

### Perplexity

```bash
# Single GPU
python3 -m src.evaluation.eval_perplexity \
    --seq_len 8192 --context_size 8192 --batch_size 1 \
    --base_model meta-llama/Llama-2-7b-hf \
    --peft_model ./output \
    --data_path pg19/test.bin

# Multi-GPU
torchrun --nproc_per_node=auto -m src.evaluation.eval_distributed \
    --seq_len 8192 --context_size 8192 --batch_size 1 \
    --base_model meta-llama/Llama-2-7b-hf \
    --peft_model ./output \
    --data_path pg19/test.bin
```

| Dataset | Split | Download |
|---------|-------|----------|
| PG19 | validation | [pg19/validation.bin](https://drive.google.com/file/d/1rbJvb0qRIf2mQoN2ON7S93TbTzMnlrN6/view?usp=share_link) |
| PG19 | test | [pg19/test.bin](https://drive.google.com/file/d/1QANDMdctpacPAYgS04adDXqByGEq-Ret/view?usp=share_link) |
| Proof-pile | test | [proof-pile/test_sampled_data.bin](https://drive.google.com/file/d/1bUI5lPDvrqzY_XXJJ2sSuvZx0Y9AZClE/view?usp=share_link) |

### Passkey Retrieval

```bash
python3 -m src.evaluation.eval_passkey \
    --context_size 32768 \
    --base_model meta-llama/Llama-2-7b-longlora-32k \
    --max_tokens 32768 \
    --interval 1000
```

---

## Inference & Demo

### Batch Inference

```bash
python3 -m src.inference.inference \
    --base_model /data/models/LongAlpaca-13B \
    --question "What are the main contributions of this work?" \
    --context_size 32768 \
    --max_gen_len 512 \
    --flash_attn True \
    --material "materials/paper1.txt"
```
- Add `--quantize_4bit` for 4-bit quantized inference
- Add `--peft_model ./lora_adapter` to load a LoRA adapter

### Gradio Web Demo

```bash
python3 -m src.inference.demo \
    --base_model /data/models/LongAlpaca-13B \
    --context_size 32768 \
    --max_gen_len 512 \
    --flash_attn True
```

### Streaming Inference (StreamingLLM)

```bash
python -m src.streaming.run_streaming \
    --enable_streaming \
    --test_filepath outputs_stream.json \
    --use_flash_attn True \
    --recent_size 32768
```

---

## Docker

```bash
make docker-build          # Production image (CUDA 12.6)
make docker-build-dev      # Dev image with extra tools
make docker-run            # Interactive shell with GPU access
make docker-compose-train  # Context extension via docker-compose
make docker-compose-sft    # SFT via docker-compose
```

---

## Available Models

### Supervised Fine-Tuning

| Model | Size | Context | Link |
|-------|------|---------|------|
| LongAlpaca-7B | 7B | 32768 | [Model](https://huggingface.co/Yukang/LongAlpaca-7B) |
| LongAlpaca-13B | 13B | 32768 | [Model](https://huggingface.co/Yukang/LongAlpaca-13B) |
| LongAlpaca-70B | 70B | 32768 | [Model](https://huggingface.co/Yukang/LongAlpaca-70B) / [LoRA](https://huggingface.co/Yukang/LongAlpaca-70B-lora) |

### Context Extension (Full FT)

| Model | Size | Context | Link |
|-------|------|---------|------|
| Llama-2-7b-longlora-8k-ft | 7B | 8192 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-8k-ft) |
| Llama-2-7b-longlora-16k-ft | 7B | 16384 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-16k-ft) |
| Llama-2-7b-longlora-32k-ft | 7B | 32768 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-32k-ft) |
| Llama-2-7b-longlora-100k-ft | 7B | 100000 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-100k-ft) |
| Llama-2-13b-longlora-8k-ft | 13B | 8192 | [Model](https://huggingface.co/Yukang/Llama-2-13b-longlora-8k-ft) |
| Llama-2-13b-longlora-16k-ft | 13B | 16384 | [Model](https://huggingface.co/Yukang/Llama-2-13b-longlora-16k-ft) |
| Llama-2-13b-longlora-32k-ft | 13B | 32768 | [Model](https://huggingface.co/Yukang/Llama-2-13b-longlora-32k-ft) |

### Context Extension (LoRA)

| Model | Size | Context | Link |
|-------|------|---------|------|
| Llama-2-7b-longlora-8k | 7B | 8192 | [LoRA](https://huggingface.co/Yukang/Llama-2-7b-longlora-8k) |
| Llama-2-7b-longlora-32k | 7B | 32768 | [LoRA](https://huggingface.co/Yukang/Llama-2-7b-longlora-32k) |
| Llama-2-13b-longlora-64k | 13B | 65536 | [LoRA](https://huggingface.co/Yukang/Llama-2-13b-longlora-64k) |
| Llama-2-70b-longlora-32k | 70B | 32768 | [LoRA](https://huggingface.co/Yukang/Llama-2-70b-longlora-32k) |

---

## Citation

```bibtex
@inproceedings{longlora,
  author    = {Yukang Chen and Shengju Qian and Haotian Tang and Xin Lai and Zhijian Liu and Song Han and Jiaya Jia},
  title     = {LongLoRA: Efficient Fine-tuning of Long-Context Large Language Models},
  booktitle = {The International Conference on Learning Representations (ICLR)},
  year      = {2024},
}
```

## Acknowledgement

- This fork is based on [LongLoRA](https://github.com/dvlab-research/LongLoRA) by [Yukang Chen](https://scholar.google.com/citations?user=6p0ygKUAAAAJ&hl=en) et al. (ICLR 2024 Oral). We thank the original authors for their excellent research and open-source contribution.
- Built upon [LLaMA2](https://ai.meta.com/llama), [DeepSpeed](https://github.com/microsoft/DeepSpeed), [PEFT](https://github.com/huggingface/peft), [Flash-Attention2](https://github.com/Dao-AILab/flash-attention), [StreamingLLM](https://github.com/mit-han-lab/streaming-llm), and [QLoRA](https://github.com/artidoro/qlora).

## License

- Code: Apache License 2.0
- Data & Weights: CC-BY-NC 4.0 (research use only, non-commercial)
