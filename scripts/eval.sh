#!/bin/bash
# Evaluation script.
# Usage: bash scripts/eval.sh [MODEL] [DATA_PATH] [SEQ_LEN]

set -e

MODEL=${1:-"meta-llama/Llama-2-7b-hf"}
DATA_PATH=${2:-"./test.bin"}
SEQ_LEN=${3:-8192}
PEFT_MODEL=${PEFT_MODEL:-""}
CONTEXT_SIZE=${CONTEXT_SIZE:-"-1"}
BATCH_SIZE=${BATCH_SIZE:-32}

PEFT_ARG=""
if [ -n "${PEFT_MODEL}" ]; then
    PEFT_ARG="--peft_model ${PEFT_MODEL}"
fi

python -m src.evaluation.eval_perplexity \
    --base_model ${MODEL} \
    --data_path ${DATA_PATH} \
    --seq_len ${SEQ_LEN} \
    --context_size ${CONTEXT_SIZE} \
    --batch_size ${BATCH_SIZE} \
    --flash_attn True \
    ${PEFT_ARG}
