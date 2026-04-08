#!/bin/bash
# Inference script.
# Usage: bash scripts/infer.sh [MODEL] [MATERIAL] [QUESTION]

set -e

MODEL=${1:-"meta-llama/Llama-2-7b-hf"}
MATERIAL=${2:-""}
QUESTION=${3:-"Please summarize this document."}
CONTEXT_SIZE=${CONTEXT_SIZE:-32768}

EXTRA_ARGS=""
if [ "${QUANTIZE_4BIT}" = "true" ]; then
    EXTRA_ARGS="--quantize_4bit"
fi

python -m src.inference.inference \
    --base_model ${MODEL} \
    --material "${MATERIAL}" \
    --question "${QUESTION}" \
    --context_size ${CONTEXT_SIZE} \
    --flash_attn True \
    ${EXTRA_ARGS}
