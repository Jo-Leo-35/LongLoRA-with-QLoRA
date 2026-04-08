# Shared model/tokenizer loading utilities.
# Extracted from multiple scripts in the LongLoRA project.

import math
import torch
import transformers

from src.utils.common import setup_special_tokens, smart_tokenizer_and_embedding_resize


def setup_rope_scaling(config, model_max_length):
    """Configure RoPE scaling if model_max_length exceeds the original context length."""
    orig_rope_scaling = getattr(config, "rope_scaling", None)
    if orig_rope_scaling is None:
        orig_rope_scaling = {"factor": 1}

    orig_rope_scaling_factor = orig_rope_scaling.get("factor", 1)
    orig_ctx_len = getattr(config, "max_position_embeddings", None)
    if orig_ctx_len:
        orig_ctx_len *= orig_rope_scaling_factor
        if model_max_length > orig_ctx_len:
            scaling_factor = float(math.ceil(model_max_length / orig_ctx_len))
            config.rope_scaling = {"type": "linear", "factor": scaling_factor}
    return config


def load_model_and_tokenizer(
    model_name_or_path,
    model_max_length=None,
    cache_dir=None,
    torch_dtype=torch.bfloat16,
    device_map=None,
    quantization_config=None,
    resize_token_embeddings=None,
    apply_rope_scaling=False,
):
    """Unified model and tokenizer loader.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        model_max_length: Maximum sequence length for tokenizer.
        cache_dir: Cache directory for downloaded models.
        torch_dtype: Model dtype (default bfloat16).
        device_map: Device map (e.g. "auto").
        quantization_config: BitsAndBytesConfig for quantization.
        resize_token_embeddings: If set, resize embeddings to this size.
        apply_rope_scaling: Whether to apply RoPE scaling based on model_max_length.
    """
    config = transformers.AutoConfig.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
    )

    if apply_rope_scaling and model_max_length:
        config = setup_rope_scaling(config, model_max_length)

    model_kwargs = dict(
        config=config,
        cache_dir=cache_dir,
        torch_dtype=torch_dtype,
    )
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        **model_kwargs,
    )

    if resize_token_embeddings is not None:
        model.resize_token_embeddings(resize_token_embeddings)

    tokenizer_kwargs = dict(
        cache_dir=cache_dir,
        padding_side="right",
        use_fast=True,
    )
    if model_max_length is not None:
        tokenizer_kwargs["model_max_length"] = model_max_length

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name_or_path,
        **tokenizer_kwargs,
    )

    return model, tokenizer, config
