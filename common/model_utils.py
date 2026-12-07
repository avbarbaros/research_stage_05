"""Model loading, adapter merging, and generation utilities.

Handles Qwen2.5-VL-7B-Instruct with PEFT LoRA adapters.
Extracted from Stage 4 patterns.
"""

from __future__ import annotations

import logging
import gc
from pathlib import Path
from typing import Any

import torch

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model class resolution (transformers renamed the class between releases)
# ---------------------------------------------------------------------------

def _resolve_model_class():
    """Return the correct Qwen2.5-VL model class for the installed transformers."""
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
        return Qwen2_5_VLForConditionalGeneration
    except ImportError:
        from transformers import Qwen2VLForConditionalGeneration
        return Qwen2VLForConditionalGeneration


def _resolve_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


# ---------------------------------------------------------------------------
# Load model + optional adapter
# ---------------------------------------------------------------------------

def load_model(
    base_model: str,
    adapter_path: str | None = None,
    dtype: str = "bfloat16",
    max_pixels: int = 1_003_520,
    attn_implementation: str = "sdpa",
    device_map: str = "auto",
) -> tuple[Any, Any]:
    """Load Qwen2.5-VL with an optional LoRA adapter.

    Returns (model, processor).
    """
    from transformers import AutoProcessor

    ModelClass = _resolve_model_class()
    td = _resolve_dtype(dtype)

    log.info("Loading base model %s (dtype=%s, device_map=%s)", base_model, dtype, device_map)
    model = ModelClass.from_pretrained(
        base_model,
        torch_dtype=td,
        attn_implementation=attn_implementation,
        device_map=device_map,
    )

    if adapter_path is not None:
        from peft import PeftModel
        log.info("Loading adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        log.info("Adapter merged and unloaded")

    model.eval()

    processor = AutoProcessor.from_pretrained(
        base_model,
        max_pixels=max_pixels,
    )

    return model, processor


# ---------------------------------------------------------------------------
# Merge adapter and save as a standalone HF checkpoint
# ---------------------------------------------------------------------------

def merge_and_save(
    base_model: str,
    adapter_path: str,
    output_path: str,
    dtype: str = "bfloat16",
    max_pixels: int = 1_003_520,
    attn_implementation: str = "sdpa",
) -> Path:
    """Merge a LoRA adapter into the base model and save a full checkpoint.

    Loads on CPU to avoid doubling GPU memory. The resulting directory
    is a standard HF checkpoint that VLMEvalKit can load directly.

    Returns the output path.
    """
    from transformers import AutoProcessor
    from peft import PeftModel

    out = Path(output_path)
    if out.exists() and (out / "config.json").exists():
        log.info("Merged model already exists at %s — skipping", out)
        return out

    ModelClass = _resolve_model_class()
    td = _resolve_dtype(dtype)

    log.info("Loading base model on CPU for merge: %s", base_model)
    model = ModelClass.from_pretrained(
        base_model,
        torch_dtype=td,
        attn_implementation=attn_implementation,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    log.info("Loading adapter: %s", adapter_path)
    model = PeftModel.from_pretrained(model, adapter_path, device_map="cpu")

    log.info("Merging adapter weights …")
    model = model.merge_and_unload()

    out.mkdir(parents=True, exist_ok=True)
    log.info("Saving merged model to %s", out)
    model.save_pretrained(out, safe_serialization=True)

    # Save processor alongside model
    processor = AutoProcessor.from_pretrained(base_model, max_pixels=max_pixels)
    processor.save_pretrained(out)

    # Free memory
    del model
    gc.collect()

    log.info("Merge complete: %s", out)
    return out


# ---------------------------------------------------------------------------
# Single-item generation (for E5.2–E5.5 custom inference)
# ---------------------------------------------------------------------------

def generate_response(
    model,
    processor,
    messages: list[dict],
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    do_sample: bool = False,
) -> str:
    """Generate a single response from chat-formatted messages.

    Parameters
    ----------
    messages : list[dict]
        OpenAI-style chat messages, e.g.:
        [{"role": "user", "content": [{"type": "image", "image": <PIL>}, {"type": "text", "text": "..."}]}]
    """
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Collect images from messages
    from qwen_vl_utils import process_vision_info
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs or None,
        videos=video_inputs or None,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            do_sample=do_sample,
        )

    # Trim prompt tokens
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()
