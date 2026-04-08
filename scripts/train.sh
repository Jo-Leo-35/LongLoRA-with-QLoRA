#!/bin/bash
# Context extension training with LongLoRA (RedPajama dataset).
# Usage: bash scripts/train.sh [NPROC] [MODEL] [MAX_LEN]

set -e

NPROC=${1:-8}
MODEL=${2:-"meta-llama/Llama-2-7b-hf"}
MAX_LEN=${3:-32768}
OUTPUT_DIR=${OUTPUT_DIR:-"./output/context_extend"}
CACHE_DIR=${CACHE_DIR:-"./cache"}

torchrun --nproc_per_node=${NPROC} -m src.training.fine_tune \
    --model_name_or_path ${MODEL} \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --model_max_length ${MAX_LEN} \
    --use_flash_attn True \
    --low_rank_training True \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --save_strategy "steps" \
    --save_steps 98 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.0 \
    --warmup_steps 20 \
    --lr_scheduler_type "constant_with_warmup" \
    --logging_steps 1 \
    --deepspeed configs/deepspeed/zero2.json \
    --tf32 True
