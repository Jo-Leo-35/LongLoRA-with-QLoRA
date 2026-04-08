.PHONY: train train-sft eval infer merge-weights demo docker-build docker-run install help

# Default settings
NPROC ?= 8
MODEL ?= meta-llama/Llama-2-7b-hf
SFT_MODEL ?= google/gemma-3-27b-it

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install all dependencies
	pip install -U pip
	pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
	pip install -r requirements.txt
	pip install -U deepspeed
	pip install flash-attn==2.5.6 --no-build-isolation

train:  ## Run context extension training
	bash scripts/train.sh $(NPROC) $(MODEL)

train-sft:  ## Run supervised fine-tuning
	bash scripts/train_sft.sh $(NPROC) $(SFT_MODEL) $(DATA_PATH)

eval:  ## Run perplexity evaluation
	bash scripts/eval.sh $(MODEL) $(DATA_PATH) $(SEQ_LEN)

infer:  ## Run inference
	bash scripts/infer.sh $(MODEL) $(MATERIAL) "$(QUESTION)"

merge-weights:  ## Merge LoRA weights into base model
	bash scripts/merge_weights.sh $(BASE_MODEL) $(PEFT_MODEL) $(SAVE_PATH)

demo:  ## Launch Gradio demo
	python -m src.inference.demo --base_model $(MODEL)

docker-build:  ## Build production Docker image
	docker build -t longlora -f docker/Dockerfile .

docker-build-dev:  ## Build development Docker image
	docker build -t longlora-dev -f docker/Dockerfile.dev .

docker-run:  ## Run production Docker container
	docker run --gpus all -it -v $(PWD):/workspace/LongLoRA longlora bash

docker-run-dev:  ## Run development Docker container
	docker run --gpus all -it -v $(PWD):/workspace/LongLoRA longlora-dev

docker-compose-train:  ## Run training via docker-compose
	docker-compose -f docker/docker-compose.yml up train

docker-compose-sft:  ## Run SFT via docker-compose
	docker-compose -f docker/docker-compose.yml up train-sft
