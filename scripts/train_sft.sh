#!/bin/bash
# Supervised fine-tuning with LongLoRA (unified SFT script).
# Usage: bash scripts/train_sft.sh [NPROC] [MODEL] [DATA_PATH]

set -e

NPROC=${1:-8}
MODEL=${2:-"google/gemma-3-27b-it"}
DATA_PATH=${3:-"./data/train.json"}
OUTPUT_DIR=${OUTPUT_DIR:-"./output/sft"}
CACHE_DIR=${CACHE_DIR:-"./cache"}
PROMPT_TEMPLATE=${PROMPT_TEMPLATE:-"sqlcoder"}
DS_CONFIG=${DS_CONFIG:-"configs/deepspeed/zero2_lora.json"}

# Login to HuggingFace if token is provided
if [ -n "${HF_TOKEN}" ]; then
    python -c "from huggingface_hub import login; login(token='${HF_TOKEN}')"
fi

torchrun --nproc_per_node=${NPROC} -m src.training.sft \
    --model_name_or_path ${MODEL} \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --model_max_length 4096 \
    --use_flash_attn True \
    --use_full_attn False \
    --data_path ${DATA_PATH} \
    --prompt_template ${PROMPT_TEMPLATE} \
    --low_rank_training True \
    --num_train_epochs 5 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 128 \
    --save_strategy "steps" \
    --save_steps 64 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.0 \
    --warmup_steps 20 \
    --lr_scheduler_type "constant_with_warmup" \
    --logging_steps 1 \
    --deepspeed ${DS_CONFIG} \
    --save_safetensors True \
    --save_on_each_node False \
    --tf32 True
