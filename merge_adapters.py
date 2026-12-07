#!/usr/bin/env python3
"""Merge LoRA adapters into the base Qwen2.5-VL model.

Run this once before E5.1 to produce standalone HF checkpoints
that VLMEvalKit can load directly.

Usage:
    python merge_adapters.py --config config.yaml
    python merge_adapters.py --config config.yaml --adapter sft_baseline
    python merge_adapters.py --config config.yaml --adapter sft_baseline rl_grpo
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("merge_adapters")


def main(argv: list[str] | None = None) -> None:
    from common.config import load_config, get

    def extra_args(parser):
        parser.add_argument(
            "--adapter",
            nargs="*",
            default=None,
            help="Adapter keys to merge (default: all defined in config)",
        )
        parser.add_argument(
            "--verify",
            action="store_true",
            help="Run a smoke test after each merge",
        )

    cfg, args = load_config(argv, extra_args_fn=extra_args)

    base_model = get(cfg, "model.base")
    dtype = get(cfg, "model.dtype", "bfloat16")
    max_pixels = get(cfg, "model.max_pixels", 1_003_520)
    attn = get(cfg, "model.attn_implementation", "sdpa")
    adapters = get(cfg, "adapters", {})
    merged_paths = get(cfg, "merged_models", {})

    # Determine which adapters to merge
    keys = args.adapter if args.adapter else list(adapters.keys())
    if not keys:
        log.error("No adapters defined in config")
        sys.exit(1)

    from common.model_utils import merge_and_save

    for key in keys:
        if key not in adapters:
            log.error("Unknown adapter key: %s (available: %s)", key, list(adapters.keys()))
            sys.exit(1)

        adapter_path = adapters[key]["path"]
        output_path = merged_paths.get(key, f"outputs/merged_models/{key}")

        log.info("=" * 60)
        log.info("Merging adapter: %s (%s)", key, adapters[key].get("name", ""))
        log.info("  adapter_path: %s", adapter_path)
        log.info("  output_path:  %s", output_path)
        log.info("=" * 60)

        if not Path(adapter_path).exists():
            log.error("Adapter path does not exist: %s", adapter_path)
            log.error("Make sure Google Drive is mounted or the path is correct.")
            sys.exit(1)

        out = merge_and_save(
            base_model=base_model,
            adapter_path=adapter_path,
            output_path=output_path,
            dtype=dtype,
            max_pixels=max_pixels,
            attn_implementation=attn,
        )

        if args.verify:
            _smoke_test(out, dtype, max_pixels, attn)

    log.info("All merges complete.")


def _smoke_test(model_path: Path, dtype: str, max_pixels: int, attn: str) -> None:
    """Quick sanity check: load the merged model and generate one token."""
    import torch
    from common.model_utils import _resolve_model_class, _resolve_dtype
    from transformers import AutoProcessor

    log.info("Smoke test: loading merged model from %s …", model_path)
    ModelClass = _resolve_model_class()
    model = ModelClass.from_pretrained(
        str(model_path),
        torch_dtype=_resolve_dtype(dtype),
        attn_implementation=attn,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(str(model_path), max_pixels=max_pixels)

    messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)

    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=5)

    response = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    log.info("Smoke test response: %r", response.strip())

    del model
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info("Smoke test passed.")


if __name__ == "__main__":
    main()
