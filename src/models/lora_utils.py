# LoRA weight utilities.
# Merged from merge_lora_weights_and_save_hf_model.py and get_trainable_weights.py.
# Original code by Yukang Chen, licensed under Apache 2.0.

import os
import torch
import argparse
import transformers
from peft import PeftModel
from typing import Dict

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.utils.common import (
    IGNORE_INDEX, DEFAULT_PAD_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_UNK_TOKEN,
    smart_tokenizer_and_embedding_resize,
)


def merge_lora_and_save(base_model, peft_model, save_path, context_size=-1, cache_dir=None):
    """Merge LoRA adapter weights into the base model and save as a full HF model."""
    device = "cuda:0"
    torch.cuda.set_device(device)

    print("base model", base_model)
    print("peft model", peft_model)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        base_model,
        cache_dir=cache_dir,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model,
        cache_dir=cache_dir,
        model_max_length=context_size if context_size > 0 else 4096,
        padding_side="right",
        use_fast=False,
    )
    special_tokens_dict = dict()
    if tokenizer.pad_token is None:
        special_tokens_dict["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None:
        special_tokens_dict["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None:
        special_tokens_dict["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None:
        special_tokens_dict["unk_token"] = DEFAULT_UNK_TOKEN

    smart_tokenizer_and_embedding_resize(
        special_tokens_dict=special_tokens_dict,
        tokenizer=tokenizer,
        model=model,
    )

    trainable_params = os.path.join(peft_model, "trainable_params.bin")
    if os.path.isfile(trainable_params):
        model.load_state_dict(torch.load(trainable_params, map_location=model.device), strict=False)
    model = PeftModel.from_pretrained(
        model,
        peft_model,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = model.merge_and_unload()
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"Merged model saved to {save_path}")


def extract_trainable_weights(checkpoint_path, trainable_params_list="embed,norm"):
    """Extract LoRA and trainable weights from a DeepSpeed/HF checkpoint."""
    trainable_param_names = trainable_params_list.split(",")

    weights_all = torch.load(os.path.join(checkpoint_path, "pytorch_model.bin"))

    weights_trainable = {}
    weights_lora = {}
    for k in weights_all:
        if "lora" in k:
            k_new = k.replace("default.", "") if "default." in k else k
            weights_lora[k_new] = weights_all[k]
        else:
            if any([n in k for n in trainable_param_names]):
                weights_trainable[k[17:]] = weights_all[k]

    adapter_model = os.path.join(checkpoint_path, "adapter_model.bin")
    trainable_params_path = os.path.join(checkpoint_path, "trainable_params.bin")
    if not os.path.isfile(adapter_model):
        torch.save(weights_lora, adapter_model)
        print(f"Saved adapter weights to {adapter_model}")
    torch.save(weights_trainable, trainable_params_path)
    print(f"Saved trainable params to {trainable_params_path}")


def main():
    parser = argparse.ArgumentParser(description='LoRA weight utilities')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # merge subcommand
    merge_parser = subparsers.add_parser('merge', help='Merge LoRA weights and save HF model')
    merge_parser.add_argument('--base_model', type=str, required=True)
    merge_parser.add_argument('--peft_model', type=str, required=True)
    merge_parser.add_argument('--save_path', type=str, required=True)
    merge_parser.add_argument('--context_size', type=int, default=-1)
    merge_parser.add_argument('--cache_dir', type=str, default=None)

    # extract subcommand
    extract_parser = subparsers.add_parser('extract', help='Extract trainable weights from checkpoint')
    extract_parser.add_argument('--checkpoint_path', type=str, required=True)
    extract_parser.add_argument('--trainable_params', type=str, default="embed,norm")

    args = parser.parse_args()

    if args.command == 'merge':
        merge_lora_and_save(args.base_model, args.peft_model, args.save_path,
                           args.context_size, args.cache_dir)
    elif args.command == 'extract':
        extract_trainable_weights(args.checkpoint_path, args.trainable_params)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
