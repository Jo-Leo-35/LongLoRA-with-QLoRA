#!/bin/bash
###############################################################################
#  LongLoRA — RunPod 一鍵部署 + 訓練 + TensorBoard 腳本
#
#  用法:
#    1. 開一台 RunPod (建議 4×A100/H100)
#    2. git clone 你的 repo 到 /workspace/LongLoRA
#    3. 編輯下方 ========== 使用者參數 ========== 區塊
#    4. bash scripts/runpod_deploy.sh
#
#  功能:
#    - 自動安裝所有依賴 (PyTorch, DeepSpeed, flash-attn …)
#    - 下載公開示範資料集 (Alpaca 格式)
#    - 啟動 TensorBoard (port 6006)
#    - 啟動 4-GPU LoRA 訓練
#
#  TensorBoard: 在 RunPod 上開放 port 6006，或使用 RunPod 的 HTTP proxy
###############################################################################
set -euo pipefail

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                       使用者參數 — 請自行修改                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

# --- 模型 ---
MODEL_NAME="${MODEL_NAME:-google/gemma-3-27b-it}"   # HuggingFace 模型 ID
HF_TOKEN="${HF_TOKEN:-}"                             # HuggingFace token (若需要 gated model)

# --- 資料 ---
# 預設會自動下載 Alpaca 52k 作為示範資料集
# 你可以改成自己的 JSON 路徑 (Alpaca 格式: instruction/input/output)
DATA_PATH="${DATA_PATH:-}"                           # 留空 = 自動下載 Alpaca
PROMPT_TEMPLATE="${PROMPT_TEMPLATE:-alpaca}"          # alpaca / sqlcoder / llama2

# --- 訓練超參數 ---
NUM_GPUS="${NUM_GPUS:-4}"                            # GPU 數量
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"                   # 最大序列長度
BATCH_SIZE="${BATCH_SIZE:-1}"                         # per-device batch size
GRAD_ACCUM="${GRAD_ACCUM:-32}"                        # gradient accumulation steps
LEARNING_RATE="${LEARNING_RATE:-2e-5}"               # 學習率
NUM_EPOCHS="${NUM_EPOCHS:-3}"                         # 訓練輪數
WARMUP_STEPS="${WARMUP_STEPS:-20}"                   # warmup steps
SAVE_STEPS="${SAVE_STEPS:-50}"                       # 每 N steps 存一次 checkpoint
LOGGING_STEPS="${LOGGING_STEPS:-1}"                  # 每 N steps 記錄一次 log

# --- LoRA 設定 (在 sft.py 內已有預設, 這裡控制 on/off) ---
USE_LORA="${USE_LORA:-True}"                         # True = LoRA, False = Full FT
USE_LORA_TRAINER="${USE_LORA_TRAINER:-True}"          # True = 自訂 LoRA optimizer
USE_FLASH_ATTN="${USE_FLASH_ATTN:-True}"             # 使用 Flash Attention

# --- DeepSpeed ---
DS_CONFIG="${DS_CONFIG:-configs/deepspeed/zero2_lora.json}"

# --- 輸出 ---
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/output}"
CACHE_DIR="${CACHE_DIR:-/workspace/cache}"
TB_LOG_DIR="${OUTPUT_DIR}/tb_logs"                    # TensorBoard 日誌目錄
TB_PORT="${TB_PORT:-6006}"

# --- 測試模式 (快速驗證流程是否通) ---
TEST_MODE="${TEST_MODE:-False}"                       # True = 只跑 100 筆
TEST_SAMPLES="${TEST_SAMPLES:-100}"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                      以下是自動執行區域 — 不需修改                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "============================================================"
echo "  LongLoRA RunPod Deploy"
echo "============================================================"
echo "  Project dir : $PROJECT_DIR"
echo "  Model       : $MODEL_NAME"
echo "  GPUs        : $NUM_GPUS"
echo "  Seq length  : $MAX_SEQ_LEN"
echo "  Batch       : ${BATCH_SIZE} x ${GRAD_ACCUM} (effective: $((BATCH_SIZE * GRAD_ACCUM * NUM_GPUS)))"
echo "  LR          : $LEARNING_RATE"
echo "  Epochs      : $NUM_EPOCHS"
echo "  Output      : $OUTPUT_DIR"
echo "  TensorBoard : port $TB_PORT"
echo "============================================================"

# ------------------------------------------------------------------
# Step 1: 安裝依賴
# ------------------------------------------------------------------
echo ""
echo "[1/5] Installing dependencies..."

pip install -U pip -q

# PyTorch (若已有就跳過)
python3 -c "import torch; print(f'PyTorch {torch.__version__} already installed, CUDA={torch.cuda.is_available()}')" 2>/dev/null || {
    echo "  Installing PyTorch..."
    pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126 -q
}

# Core packages
pip install -U -q \
    transformers \
    datasets \
    accelerate \
    sentencepiece \
    peft \
    bitsandbytes \
    rouge_score \
    tensorboardX \
    tensorboard \
    einops \
    ninja \
    protobuf \
    scipy \
    torchmetrics \
    huggingface_hub

# DeepSpeed
pip install -U deepspeed -q 2>/dev/null || echo "  DeepSpeed install warning (may already exist)"

# Flash Attention
python3 -c "import flash_attn" 2>/dev/null || {
    echo "  Installing flash-attn (this takes a few minutes)..."
    pip install flash-attn==2.5.6 --no-build-isolation -q
}

echo "  Dependencies installed."

# ------------------------------------------------------------------
# Step 2: HuggingFace 登入 (若有 token)
# ------------------------------------------------------------------
echo ""
echo "[2/5] HuggingFace login..."

if [ -n "$HF_TOKEN" ]; then
    python3 -c "from huggingface_hub import login; login(token='${HF_TOKEN}')"
    echo "  Logged in."
else
    echo "  No HF_TOKEN set. Skipping. (Set HF_TOKEN env if you need gated models)"
fi

# ------------------------------------------------------------------
# Step 3: 下載資料集
# ------------------------------------------------------------------
echo ""
echo "[3/5] Preparing dataset..."

mkdir -p "$CACHE_DIR"

if [ -z "$DATA_PATH" ] || [ ! -f "$DATA_PATH" ]; then
    DEMO_DATA="$CACHE_DIR/alpaca_data.json"
    if [ -f "$DEMO_DATA" ]; then
        echo "  Using existing dataset: $DEMO_DATA"
    else
        echo "  Downloading Stanford Alpaca 52k dataset..."
        python3 -c "
from datasets import load_dataset
import json

ds = load_dataset('tatsu-lab/alpaca', split='train')
data = [{'instruction': ex['instruction'], 'input': ex['input'], 'output': ex['output']} for ex in ds]
with open('${DEMO_DATA}', 'w') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print(f'  Downloaded {len(data)} examples to ${DEMO_DATA}')
"
    fi
    DATA_PATH="$DEMO_DATA"
fi

echo "  Dataset: $DATA_PATH"
python3 -c "import json; data=json.load(open('${DATA_PATH}')); print(f'  Samples: {len(data)}, Keys: {list(data[0].keys())}')"

# ------------------------------------------------------------------
# Step 4: 啟動 TensorBoard (背景執行)
# ------------------------------------------------------------------
echo ""
echo "[4/5] Starting TensorBoard on port ${TB_PORT}..."

mkdir -p "$TB_LOG_DIR"

# Kill existing TensorBoard
pkill -f "tensorboard.*${TB_PORT}" 2>/dev/null || true
sleep 1

nohup tensorboard \
    --logdir="$TB_LOG_DIR" \
    --port="$TB_PORT" \
    --bind_all \
    > /tmp/tensorboard.log 2>&1 &

TB_PID=$!
echo "  TensorBoard PID: $TB_PID"
echo "  Access: http://<your-runpod-ip>:${TB_PORT}"
echo "  (RunPod proxy: check your pod's HTTP Service on port ${TB_PORT})"

# ------------------------------------------------------------------
# Step 5: 開始訓練
# ------------------------------------------------------------------
echo ""
echo "[5/5] Starting training..."
echo "============================================================"
echo "  torchrun --nproc_per_node=${NUM_GPUS}"
echo "  Model : $MODEL_NAME"
echo "  Data  : $DATA_PATH"
echo "  DeepSpeed: $DS_CONFIG"
echo "============================================================"
echo ""

# 設定 NCCL 環境
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 建立輸出目錄
mkdir -p "$OUTPUT_DIR"

torchrun --nproc_per_node=${NUM_GPUS} -m src.training.sft \
    --model_name_or_path "$MODEL_NAME" \
    --data_path "$DATA_PATH" \
    --prompt_template "$PROMPT_TEMPLATE" \
    --bf16 True \
    --output_dir "$OUTPUT_DIR" \
    --cache_dir "$CACHE_DIR" \
    --model_max_length "$MAX_SEQ_LEN" \
    --use_flash_attn "$USE_FLASH_ATTN" \
    --use_full_attn False \
    --low_rank_training "$USE_LORA" \
    --use_lora_trainer "$USE_LORA_TRAINER" \
    --num_train_epochs "$NUM_EPOCHS" \
    --per_device_train_batch_size "$BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --save_strategy "steps" \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 3 \
    --learning_rate "$LEARNING_RATE" \
    --weight_decay 0.0 \
    --warmup_steps "$WARMUP_STEPS" \
    --lr_scheduler_type "constant_with_warmup" \
    --logging_dir "$TB_LOG_DIR" \
    --logging_steps "$LOGGING_STEPS" \
    --logging_strategy "steps" \
    --report_to "tensorboard" \
    --deepspeed "$DS_CONFIG" \
    --save_safetensors True \
    --save_on_each_node False \
    --test_mode "$TEST_MODE" \
    --test_samples "$TEST_SAMPLES" \
    --tf32 True \
    --trainable_params ""

TRAIN_EXIT=$?

echo ""
echo "============================================================"
if [ $TRAIN_EXIT -eq 0 ]; then
    echo "  Training complete!"
    echo "  Checkpoints : $OUTPUT_DIR"
    echo "  LoRA adapter: $OUTPUT_DIR/lora_adapter"
    echo "  TensorBoard : http://<your-runpod-ip>:${TB_PORT}"
else
    echo "  Training failed with exit code $TRAIN_EXIT"
    echo "  Check logs above for details."
fi
echo "============================================================"
