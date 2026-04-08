# LongLoRA — 重構版長上下文微調框架

[![Paper](https://img.shields.io/badge/Paper-Arxiv-green)](https://arxiv.org/abs/2309.12307)
[![Huggingface Models](https://img.shields.io/badge/Models-Huggingface-blue)](https://huggingface.co/Yukang)
[![Data](https://img.shields.io/badge/Data-LongAlpaca%2012k-orange)](https://huggingface.co/datasets/Yukang/LongAlpaca-12k)
[![Code License](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

**[English](README.md)** | **中文**

> Fork 自 [LongLoRA](https://github.com/dvlab-research/LongLoRA)（ICLR 2024 Oral，Yukang Chen 等人）。
> 重構為模組化、可部署的框架，支援 RunPod 一鍵部署、Docker 容器化與精簡的訓練管線。

---

## 與原版的差異

原版 LongLoRA 是研究導向的程式碼——功能強大但散落在 20+ 個獨立腳本中，且存在大量重複邏輯。本 Fork 在保留完整功能的前提下，重新組織為乾淨、可維護的結構：

| 項目 | 原版 | 本 Fork |
|------|------|---------|
| **結構** | 20+ 個平面腳本 | 模組化 `src/` 套件（training / inference / evaluation / models / utils） |
| **SFT 腳本** | 4 個幾乎相同的變體 | 1 個統一的 `sft.py`，透過 `--prompt_template` 切換 |
| **Attention 模組** | 2 個獨立檔案（訓練 vs SFT） | 1 個統一的 `llama_attn_replace.py` |
| **推論腳本** | 2 個腳本（標準 + QLoRA） | 1 個統一的 `inference.py`，加 `--quantize_4bit` 即可 |
| **部署** | 手動安裝 | RunPod 一鍵腳本 + Docker + Makefile |
| **監控** | 無 | 內建 TensorBoard（`--report_to tensorboard`） |
| **安全性** | HF token 寫死在原始碼 | 改用 `HF_TOKEN` 環境變數 |
| **LoRA 儲存** | 手動抽取 | `SavePeftModelCallback` 自動儲存 adapter 權重 |
| **程式碼重複** | SFT 變體間約 70% 重複 | 透過共用工具模組消除 |

所有原始檔案保留在 `other/` 目錄供參考。

---

## Gemma 支援與 LoRA 目標層

原版 LongLoRA 僅支援 LLaMA 和 GPT-NeoX 架構。本 Fork 擴展支援 **Google Gemma**（包含 `gemma-3-27b-it`），並將其設為 SFT 與 QLoRA 訓練的預設基底模型。

### 修改了哪些層

LoRA adapter 注入至每個 Transformer block 中的 4 個 attention 投影層：

| 層 | 角色 | 說明 |
|----|------|------|
| `q_proj` | Query 投影 | 將隱藏狀態映射為查詢向量 |
| `k_proj` | Key 投影 | 將隱藏狀態映射為鍵向量 |
| `v_proj` | Value 投影 | 將隱藏狀態映射為值向量 |
| `o_proj` | Output 投影 | 將拼接後的注意力頭投影回隱藏維度 |

這些投影層在 LLaMA 和 Gemma 架構中是相同的。LoRA 設定使用 **rank 8**、**alpha 16**、**無 dropout** — 讓 adapter 保持輕量（27B 模型僅約 35 MB），同時維持微調品質。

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

GPT-NeoX 模型的目標層會自動切換為 `query_key_value` 和 `dense`。

---

## 目錄

1. [Gemma 支援與 LoRA 目標層](#gemma-支援與-lora-目標層)
2. [快速開始](#快速開始)
3. [專案結構](#專案結構)
4. [RunPod 部署](#runpod-部署)
5. [訓練](#訓練)
6. [評估](#評估)
7. [推論與展示](#推論與展示)
8. [Docker](#docker)
9. [可用模型](#可用模型)
10. [引用](#引用)
11. [致謝](#致謝)

---

## 快速開始

```bash
# Clone
git clone https://github.com/Jo-Leo-35/LongLoRA-with-QLoRA.git && cd LongLoRA-with-QLoRA

# 安裝
make install
# 或手動：
pip install -r requirements.txt && pip install flash-attn --no-build-isolation

# 訓練（LoRA SFT，8 GPU）
make train-sft NPROC=8 SFT_MODEL=meta-llama/Llama-2-7b-chat-hf DATA_PATH=your_data.json

# 或在 RunPod 上一鍵執行
bash scripts/runpod_deploy.sh
```

---

## 專案結構

```
LongLoRA/
├── src/
│   ├── training/
│   │   ├── fine_tune.py          # 上下文擴展訓練（Full FT / LoRA）
│   │   ├── sft.py                # 統一 SFT（alpaca / sqlcoder / llama2）
│   │   └── sft_qlora.py          # QLoRA SFT（4-bit 量化）
│   ├── inference/
│   │   ├── inference.py           # 批次推論（支援 --quantize_4bit）
│   │   └── demo.py                # Gradio 網頁展示
│   ├── evaluation/
│   │   ├── eval_perplexity.py     # 單 GPU 困惑度評估
│   │   ├── eval_distributed.py    # 多 GPU 分散式評估
│   │   └── eval_passkey.py        # Passkey 檢索基準測試
│   ├── models/
│   │   ├── llama_attn_replace.py  # 統一 S2-Attention（LLaMA）
│   │   ├── gptneox_attn_replace.py # S2-Attention（GPT-NeoX）
│   │   └── lora_utils.py          # LoRA 合併 / 抽取 CLI
│   ├── streaming/                  # StreamingLLM 串流推論
│   └── utils/
│       ├── common.py               # 分詞器、Prompt、資料處理
│       └── model_loader.py         # 模型/分詞器載入 + RoPE 縮放
├── configs/deepspeed/              # ZeRO-2、ZeRO-2（LoRA）、ZeRO-3
├── scripts/                        # Shell 啟動腳本（train、eval、infer、deploy）
├── docker/                         # Dockerfile、Dockerfile.dev、docker-compose.yml
├── other/                          # 歸檔的原始腳本（已 git-ignore）
├── Makefile                        # make train、make eval、make docker-build ...
└── requirements.txt
```

---

## RunPod 部署

開一台 RunPod 實例（建議 4x A100 或 H100），clone repo，一行指令搞定：

```bash
bash scripts/runpod_deploy.sh
```

自動執行：
1. 安裝所有相依套件（PyTorch、DeepSpeed、flash-attn 等）
2. 若未提供資料集，自動下載 Stanford Alpaca 52k
3. 在 port 6006 啟動 TensorBoard 即時監控
4. 啟動多 GPU LoRA 訓練（DeepSpeed ZeRO-2）

所有參數皆可透過環境變數設定：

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

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `MODEL_NAME` | `google/gemma-3-27b-it` | HuggingFace 模型 ID |
| `NUM_GPUS` | `4` | GPU 數量 |
| `MAX_SEQ_LEN` | `4096` | 最大序列長度 |
| `BATCH_SIZE` | `1` | 每 GPU batch size |
| `GRAD_ACCUM` | `32` | 梯度累積步數 |
| `LEARNING_RATE` | `2e-5` | 學習率 |
| `NUM_EPOCHS` | `3` | 訓練輪數 |
| `PROMPT_TEMPLATE` | `alpaca` | Prompt 格式：`alpaca` / `sqlcoder` / `llama2` |
| `DS_CONFIG` | `configs/deepspeed/zero2_lora.json` | DeepSpeed 設定檔 |
| `TEST_MODE` | `False` | 快速測試模式（僅 100 筆資料） |
| `HF_TOKEN` | *（空）* | HuggingFace token（gated model 用） |

透過 RunPod 的 HTTP proxy 存取 port 6006 即可開啟 TensorBoard。

---

## 訓練

### 上下文擴展（Full FT / LoRA）

將模型的上下文窗口從 4k 延伸到 32k+：

```bash
make train NPROC=8 MODEL=meta-llama/Llama-2-7b-hf

# 或直接：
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

- `--low_rank_training False` 改為 full fine-tuning（需更多 VRAM，品質略佳）
- `--use_flash_attn False` 用於 V100 或未安裝 flash-attn 的環境

### 監督微調（SFT）

```bash
make train-sft NPROC=8 SFT_MODEL=meta-llama/Llama-2-7b-chat-hf DATA_PATH=data.json

# 或直接：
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

重要參數：
- `--prompt_template alpaca|sqlcoder|llama2` — 切換 Prompt 格式
- `--use_lora_trainer True` — 僅更新 LoRA 參數的優化器
- `--test_mode True --test_samples 100` — 快速驗證流程
- 改用 `src.training.sft_qlora` 進行 4-bit QLoRA 微調

### Text-to-SQL 微調

使用 `--prompt_template sqlcoder` 微調模型生成 SQL。模板會自動將資料庫 schema 注入每個 Prompt：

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

資料格式（JSON 陣列）：
```json
[
  {
    "Query": "上個月有多少使用者註冊？",
    "SQL": "SELECT COUNT(*) FROM users WHERE created_at >= DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month')"
  }
]
```

在 `src/data/ddl.py` 中提供你的 DDL schema（匯出一個 `DDL` 字串常數）。

### LoRA 權重操作

```bash
# 從 checkpoint 抽取可訓練權重
python3 -m src.models.lora_utils extract \
    --checkpoint_path ./output \
    --trainable_params "embed,norm"

# 合併 LoRA adapter 到基底模型
make merge-weights BASE_MODEL=meta-llama/Llama-2-7b-hf PEFT_MODEL=./output SAVE_PATH=./merged

# 或直接：
python3 -m src.models.lora_utils merge \
    --base_model meta-llama/Llama-2-7b-hf \
    --peft_model ./output \
    --context_size 8192 \
    --save_path ./merged
```

---

## 評估

### 困惑度

```bash
# 單 GPU
python3 -m src.evaluation.eval_perplexity \
    --seq_len 8192 --context_size 8192 --batch_size 1 \
    --base_model meta-llama/Llama-2-7b-hf \
    --peft_model ./output \
    --data_path pg19/test.bin

# 多 GPU
torchrun --nproc_per_node=auto -m src.evaluation.eval_distributed \
    --seq_len 8192 --context_size 8192 --batch_size 1 \
    --base_model meta-llama/Llama-2-7b-hf \
    --peft_model ./output \
    --data_path pg19/test.bin
```

| 資料集 | 分割 | 下載 |
|--------|------|------|
| PG19 | validation | [pg19/validation.bin](https://drive.google.com/file/d/1rbJvb0qRIf2mQoN2ON7S93TbTzMnlrN6/view?usp=share_link) |
| PG19 | test | [pg19/test.bin](https://drive.google.com/file/d/1QANDMdctpacPAYgS04adDXqByGEq-Ret/view?usp=share_link) |
| Proof-pile | test | [proof-pile/test_sampled_data.bin](https://drive.google.com/file/d/1bUI5lPDvrqzY_XXJJ2sSuvZx0Y9AZClE/view?usp=share_link) |

### Passkey 檢索

```bash
python3 -m src.evaluation.eval_passkey \
    --context_size 32768 \
    --base_model meta-llama/Llama-2-7b-longlora-32k \
    --max_tokens 32768 \
    --interval 1000
```

---

## 推論與展示

### 批次推論

```bash
python3 -m src.inference.inference \
    --base_model /data/models/LongAlpaca-13B \
    --question "這篇論文的主要貢獻是什麼？" \
    --context_size 32768 \
    --max_gen_len 512 \
    --flash_attn True \
    --material "materials/paper1.txt"
```
- 加上 `--quantize_4bit` 使用 4-bit 量化推論
- 加上 `--peft_model ./lora_adapter` 載入 LoRA adapter

### Gradio 網頁展示

```bash
python3 -m src.inference.demo \
    --base_model /data/models/LongAlpaca-13B \
    --context_size 32768 \
    --max_gen_len 512 \
    --flash_attn True
```

### 串流推論（StreamingLLM）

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
make docker-build          # 建置生產映像（CUDA 12.6）
make docker-build-dev      # 建置開發映像
make docker-run            # 啟動容器（含 GPU）
make docker-compose-train  # 透過 docker-compose 進行上下文擴展訓練
make docker-compose-sft    # 透過 docker-compose 進行 SFT
```

---

## 可用模型

### 監督微調模型

| 模型 | 大小 | 上下文 | 連結 |
|------|------|--------|------|
| LongAlpaca-7B | 7B | 32768 | [Model](https://huggingface.co/Yukang/LongAlpaca-7B) |
| LongAlpaca-13B | 13B | 32768 | [Model](https://huggingface.co/Yukang/LongAlpaca-13B) |
| LongAlpaca-70B | 70B | 32768 | [Model](https://huggingface.co/Yukang/LongAlpaca-70B) / [LoRA](https://huggingface.co/Yukang/LongAlpaca-70B-lora) |

### 上下文擴展模型（Full FT）

| 模型 | 大小 | 上下文 | 連結 |
|------|------|--------|------|
| Llama-2-7b-longlora-8k-ft | 7B | 8192 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-8k-ft) |
| Llama-2-7b-longlora-16k-ft | 7B | 16384 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-16k-ft) |
| Llama-2-7b-longlora-32k-ft | 7B | 32768 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-32k-ft) |
| Llama-2-7b-longlora-100k-ft | 7B | 100000 | [Model](https://huggingface.co/Yukang/Llama-2-7b-longlora-100k-ft) |
| Llama-2-13b-longlora-8k-ft | 13B | 8192 | [Model](https://huggingface.co/Yukang/Llama-2-13b-longlora-8k-ft) |
| Llama-2-13b-longlora-16k-ft | 13B | 16384 | [Model](https://huggingface.co/Yukang/Llama-2-13b-longlora-16k-ft) |
| Llama-2-13b-longlora-32k-ft | 13B | 32768 | [Model](https://huggingface.co/Yukang/Llama-2-13b-longlora-32k-ft) |

### 上下文擴展模型（LoRA）

| 模型 | 大小 | 上下文 | 連結 |
|------|------|--------|------|
| Llama-2-7b-longlora-8k | 7B | 8192 | [LoRA](https://huggingface.co/Yukang/Llama-2-7b-longlora-8k) |
| Llama-2-7b-longlora-32k | 7B | 32768 | [LoRA](https://huggingface.co/Yukang/Llama-2-7b-longlora-32k) |
| Llama-2-13b-longlora-64k | 13B | 65536 | [LoRA](https://huggingface.co/Yukang/Llama-2-13b-longlora-64k) |
| Llama-2-70b-longlora-32k | 70B | 32768 | [LoRA](https://huggingface.co/Yukang/Llama-2-70b-longlora-32k) |

---

## 引用

```bibtex
@inproceedings{longlora,
  author    = {Yukang Chen and Shengju Qian and Haotian Tang and Xin Lai and Zhijian Liu and Song Han and Jiaya Jia},
  title     = {LongLoRA: Efficient Fine-tuning of Long-Context Large Language Models},
  booktitle = {The International Conference on Learning Representations (ICLR)},
  year      = {2024},
}
```

## 致謝

- 本 Fork 基於 [LongLoRA](https://github.com/dvlab-research/LongLoRA)（[Yukang Chen](https://scholar.google.com/citations?user=6p0ygKUAAAAJ&hl=en) 等人，ICLR 2024 Oral）。感謝原作者的出色研究與開源貢獻。
- 建構於 [LLaMA2](https://ai.meta.com/llama)、[DeepSpeed](https://github.com/microsoft/DeepSpeed)、[PEFT](https://github.com/huggingface/peft)、[Flash-Attention2](https://github.com/Dao-AILab/flash-attention)、[StreamingLLM](https://github.com/mit-han-lab/streaming-llm)、[QLoRA](https://github.com/artidoro/qlora)。

## 授權條款

- 程式碼：Apache License 2.0
- 資料與權重：CC-BY-NC 4.0（僅限研究用途，不可商用）
