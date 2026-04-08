#!/bin/bash
# Merge LoRA weights into base model.
# Usage: bash scripts/merge_weights.sh [BASE_MODEL] [PEFT_MODEL] [SAVE_PATH]

set -e

BASE_MODEL=${1:?"Usage: merge_weights.sh BASE_MODEL PEFT_MODEL SAVE_PATH"}
PEFT_MODEL=${2:?"Usage: merge_weights.sh BASE_MODEL PEFT_MODEL SAVE_PATH"}
SAVE_PATH=${3:?"Usage: merge_weights.sh BASE_MODEL PEFT_MODEL SAVE_PATH"}
CONTEXT_SIZE=${CONTEXT_SIZE:-8192}

python -m src.models.lora_utils merge \
    --base_model ${BASE_MODEL} \
    --peft_model ${PEFT_MODEL} \
    --save_path ${SAVE_PATH} \
    --context_size ${CONTEXT_SIZE}
