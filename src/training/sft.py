# Unified Supervised Fine-Tuning script for LongLoRA.
# Consolidated from supervised-fine-tune.py, supervised-fine-tune_op_better.py,
# supervised-fine-tune_op_better_2.py, and supervised-fine-tune_t2s.py.
#
# Original code by Yukang Chen, licensed under Apache 2.0.

import os
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import torch
import transformers
from torch.utils.data import Dataset
from transformers import Trainer
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.models.llama_attn_replace import replace_llama_attn
from src.models.gptneox_attn_replace import replace_gpt_neox_attn
from src.utils.common import (
    IGNORE_INDEX, DEFAULT_PAD_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_UNK_TOKEN,
    jload, preprocess, _tokenize_fn,
)


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="google/gemma-3-27b-it")
    model_type: Optional[str] = field(default="llama")


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    prompt_template: str = field(
        default="sqlcoder",
        metadata={"help": "Prompt template to use: 'sqlcoder', 'alpaca', 'llama2'"},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=8192,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    use_flash_attn: bool = field(
        default=True,
        metadata={"help": "Whether use flash attention for training."},
    )
    use_full_attn: bool = field(
        default=False,
        metadata={"help": "Whether to use plain, full-attention for training."},
    )
    low_rank_training: bool = field(
        default=True,
        metadata={"help": "Whether use low rank adaptation for training."},
    )
    trainable_params: str = field(
        default="",
        metadata={"help": "Additional trainable parameters except LoRA weights, if low rank training."},
    )
    use_lora_trainer: bool = field(
        default=False,
        metadata={"help": "Whether to use LoRATrainer (custom optimizer for LoRA-only params)."},
    )
    resume_from: Optional[str] = field(
        default=None,
        metadata={"help": "Path to checkpoint to resume training from."},
    )
    test_mode: bool = field(
        default=False,
        metadata={"help": "If True, truncate dataset for quick testing."},
    )
    test_samples: int = field(
        default=100,
        metadata={"help": "Number of samples to use in test mode."},
    )
    save_safetensors: bool = field(
        default=True,
        metadata={"help": "Avoid .bin output, use safetensors for multi-threaded saving."},
    )
    save_on_each_node: bool = field(
        default=False,
        metadata={"help": "Only allow rank 0 to save model."},
    )
    sft_group_size: int = field(
        default=0,
        metadata={"help": "If > 0, use SFT-style group size in attention (for llama_attn_replace_sft mode)."},
    )


def _build_prompt_fn(template_name, ddl_string=None):
    """Return (format_source_fn, target_key) for the given template."""
    if template_name == "sqlcoder":
        if ddl_string is None:
            try:
                from src.data.ddl import DDL
                ddl_string = DDL
            except ImportError:
                raise ValueError("sqlcoder template requires DDL. Provide --ddl_path or ensure src/data/ddl.py exists.")

        prompt = (
            "### Task\n"
            "Generate a SQL query to answer [QUESTION]{Query}[/QUESTION]\n"
            "### Instructions\n"
            "- If you cannot answer the question with the available database schema, return 'I do not know'\n"
            "### Database Schema\n"
            "The query will run on a database with the following schema:\n"
            f"{ddl_string}\n"
            "### Answer\n"
            "Given the database schema, here is the SQL query that answers "
            "[QUESTION]{Query}[/QUESTION]\n"
            "[SQL]"
        )

        def format_source(example):
            return prompt.format_map(example)

        return format_source, "SQL"

    elif template_name == "alpaca":
        from src.utils.common import PROMPT_DICT
        prompt_input = PROMPT_DICT["prompt_input_llama2"]
        prompt_no_input = PROMPT_DICT["prompt_llama2"]

        def format_source(example):
            if example.get("input", "") != "":
                return prompt_input.format_map(example)
            return prompt_no_input.format_map(example)

        return format_source, "output"

    elif template_name == "llama2":
        from src.utils.common import PROMPT_DICT
        prompt_template = PROMPT_DICT["prompt_llama2"]

        def format_source(example):
            return prompt_template.format_map(example)

        return format_source, "output"

    else:
        raise ValueError(f"Unknown prompt template: {template_name}")


class SupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str, tokenizer: transformers.PreTrainedTokenizer,
                 prompt_template: str = "sqlcoder", test_mode: bool = False, test_samples: int = 100):
        super().__init__()
        logging.warning("Loading data...")
        list_data_dict = jload(data_path)
        for example in list_data_dict:
            print(example.keys())
            break

        logging.warning("Formatting inputs...")
        if test_mode:
            list_data_dict = list_data_dict[:test_samples]

        format_source, target_key = _build_prompt_fn(prompt_template)
        sources = [format_source(example) for example in list_data_dict]
        targets = [f"{example[target_key]}{tokenizer.eos_token}" for example in list_data_dict]

        logging.warning("Tokenizing inputs... This may take some time...")
        data_dict = preprocess(sources, targets, tokenizer)
        self.input_ids = data_dict["input_ids"]
        self.labels = data_dict["labels"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )


def make_supervised_data_module(tokenizer, data_args, training_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = SupervisedDataset(
        tokenizer=tokenizer,
        data_path=data_args.data_path,
        prompt_template=data_args.prompt_template,
        test_mode=training_args.test_mode,
        test_samples=training_args.test_samples,
    )
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)


class SavePeftModelCallback(TrainerCallback):
    """Save only LoRA adapter weights at each checkpoint and at training end."""

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
        lora_dir = os.path.join(ckpt_dir, "adapter_model")
        os.makedirs(lora_dir, exist_ok=True)
        lora_sd = get_peft_model_state_dict(kwargs["model"])
        kwargs["model"].save_pretrained(lora_dir, state_dict=lora_sd, safe_serialization=True)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        final_dir = os.path.join(args.output_dir, "final_adapter")
        os.makedirs(final_dir, exist_ok=True)
        lora_sd = get_peft_model_state_dict(kwargs["model"])
        kwargs["model"].save_pretrained(final_dir, state_dict=lora_sd, safe_serialization=True)


class LoRATrainer(Trainer):
    """Custom Trainer that creates optimizer only for LoRA (requires_grad) params."""

    def create_optimizer_and_scheduler(self, num_training_steps):
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.args.learning_rate,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
            weight_decay=self.args.weight_decay,
        )
        scheduler = self.create_scheduler(num_training_steps, optimizer)
        return optimizer, scheduler


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Replace attention if needed
    if model_args.model_type == "gpt-neox":
        replace_gpt_neox_attn(training_args.use_flash_attn, training_args.use_full_attn)
    else:
        replace_llama_attn(
            training_args.use_flash_attn,
            training_args.use_full_attn,
            sft_group_size=training_args.sft_group_size if training_args.sft_group_size > 0 else 0,
        )

    # Load config
    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
    )

    # Load model and tokenizer
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch.bfloat16,
    )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
    )

    # Setup special tokens
    special_tokens_dict = dict()
    if tokenizer.pad_token is None:
        special_tokens_dict["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None:
        special_tokens_dict["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None:
        special_tokens_dict["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None:
        special_tokens_dict["unk_token"] = DEFAULT_UNK_TOKEN

    # Prepare data
    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args, training_args=training_args)

    # LoRA setup
    if training_args.low_rank_training:
        if model_args.model_type == "gpt-neox":
            targets = ["query_key_value", "dense"]
        else:
            targets = ["q_proj", "k_proj", "v_proj", "o_proj"]

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=targets,
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

        # Freeze all, then enable only LoRA params
        for n, p in model.named_parameters():
            p.requires_grad = False
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad = True

        # Enable additional trainable params if specified
        if training_args.trainable_params:
            for n, p in model.named_parameters():
                if any(k in n for k in training_args.trainable_params.split(",")):
                    p.requires_grad_(True)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {trainable:,} | Total params: {total:,} "
              f"({100 * trainable / total:.3f}% LoRA)")

    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    # Choose trainer
    TrainerClass = LoRATrainer if training_args.use_lora_trainer else Trainer

    trainer = TrainerClass(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        callbacks=[SavePeftModelCallback],
        **data_module,
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from)
    trainer.model.save_pretrained(os.path.join(training_args.output_dir, "lora_adapter"))


if __name__ == "__main__":
    train()
