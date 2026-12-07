#!/usr/bin/env python3
"""E5.3 — Oracle perception.

Replace each image with a detailed text description, then re-run the
same questions in text-only mode. The accuracy gap between image-mode
and oracle-text-mode quantifies the perception bottleneck.

Usage:
    # Full pipeline (caption + eval)
    python E5_3_oracle_perception.py --config config.yaml --model rl_grpo

    # Caption only (saves time if you want to inspect captions first)
    python E5_3_oracle_perception.py --config config.yaml --phase caption

    # Eval only (requires captions already generated)
    python E5_3_oracle_perception.py --config config.yaml --model rl_grpo --phase eval
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("E5.3")


def main(argv: list[str] | None = None) -> None:
    from common.config import load_config, get

    def extra_args(parser):
        parser.add_argument("--model", default="rl_grpo")
        parser.add_argument("--phase", choices=["caption", "eval", "both"], default="both")
        parser.add_argument("--benchmarks", nargs="*", default=None)
        parser.add_argument("--max-items", type=int, default=None)

    cfg, args = load_config(argv, extra_args_fn=extra_args)

    output_dir = Path(get(cfg, "output_dir", "outputs")) / "e5_3"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_key = args.model
    benchmarks = args.benchmarks or get(cfg, "e5_3.benchmarks", ["MathVista", "MMMU"])

    from common.dataset_loaders import load_benchmark, LOADERS

    for benchmark in benchmarks:
        if benchmark not in LOADERS:
            log.warning("No loader for %s — skipping", benchmark)
            continue

        log.info("=" * 60)
        log.info("Oracle perception: %s", benchmark)
        log.info("=" * 60)

        items_raw = load_benchmark(benchmark, max_items=args.max_items)
        items = [
            {
                "id": item.id,
                "question": item.question,
                "image": item.image,
                "answer": item.answer,
                "question_type": item.metadata.get("question_type", "multiple_choice"),
                "category": item.metadata.get("category", ""),
            }
            for item in items_raw
        ]

        # --- Phase 1: Caption generation ---
        captions_path = output_dir / f"{benchmark}_captions.jsonl"

        if args.phase in ("caption", "both"):
            _run_captioning(cfg, items, captions_path, get(cfg, "e5_3.max_caption_tokens", 512))

        # Load captions
        if captions_path.exists():
            caption_map = {}
            with open(captions_path) as f:
                for line in f:
                    r = json.loads(line)
                    caption_map[r["id"]] = r["caption"]
            for item in items:
                item["caption"] = caption_map.get(str(item["id"]), "[No caption]")
            log.info("Loaded %d captions", len(caption_map))
        else:
            log.warning("No captions found at %s — run with --phase caption first", captions_path)
            if args.phase == "eval":
                continue

        # --- Phase 2: Oracle evaluation ---
        if args.phase in ("eval", "both"):
            _run_oracle_eval(cfg, model_key, benchmark, items, output_dir)

    # --- Summary ---
    _print_summary(output_dir, model_key, benchmarks)

    log.info("E5.3 complete. Results in %s", output_dir)


def _run_captioning(cfg: dict, items: list[dict], captions_path: Path, max_tokens: int) -> None:
    """Generate captions using the base model (no adapter — unbiased)."""
    from common.config import get
    from common.model_utils import load_model, generate_response
    from common.caption_oracle import generate_captions

    log.info("Loading base model for captioning (no adapter)")
    model, processor = load_model(
        base_model=get(cfg, "model.base"),
        adapter_path=None,
        dtype=get(cfg, "model.dtype", "bfloat16"),
        max_pixels=get(cfg, "model.max_pixels", 1_003_520),
        attn_implementation=get(cfg, "model.attn_implementation", "sdpa"),
    )

    def gen_fn(m, p, messages, max_new_tokens=512):
        return generate_response(m, p, messages, max_new_tokens=max_new_tokens)

    generate_captions(
        model=model,
        processor=processor,
        items=items,
        output_path=captions_path,
        generate_fn=gen_fn,
        max_caption_tokens=max_tokens,
    )

    del model, processor
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_oracle_eval(
    cfg: dict, model_key: str, benchmark: str, items: list[dict], output_dir: Path,
) -> None:
    """Evaluate with oracle captions replacing images."""
    from common.config import get
    from common.model_utils import load_model
    from common.batched_generate import batched_generate, oracle_message_fn, default_message_fn
    from common.scoring_logic import compute_accuracy
    from common.analysis import save_results

    adapter_path = get(cfg, f"adapters.{model_key}.path")
    model, processor = load_model(
        base_model=get(cfg, "model.base"),
        adapter_path=adapter_path,
        dtype=get(cfg, "model.dtype", "bfloat16"),
        max_pixels=get(cfg, "model.max_pixels", 1_003_520),
        attn_implementation=get(cfg, "model.attn_implementation", "sdpa"),
    )

    # Run oracle (text-only with caption)
    oracle_path = output_dir / f"{model_key}_{benchmark}_oracle.jsonl"
    oracle_preds = batched_generate(
        model=model, processor=processor, items=items,
        output_path=oracle_path, message_fn=oracle_message_fn,
        max_new_tokens=get(cfg, "generation.max_new_tokens", 2048),
    )
    oracle_scores = compute_accuracy(oracle_preds)

    # Run with real image for comparison (if not already done in E5.1)
    image_path = output_dir / f"{model_key}_{benchmark}_image.jsonl"
    image_preds = batched_generate(
        model=model, processor=processor, items=items,
        output_path=image_path, message_fn=default_message_fn,
        max_new_tokens=get(cfg, "generation.max_new_tokens", 2048),
    )
    image_scores = compute_accuracy(image_preds)

    result = {
        "benchmark": benchmark,
        "model": model_key,
        "image_accuracy": image_scores["accuracy"],
        "oracle_accuracy": oracle_scores["accuracy"],
        "perception_gap": round(oracle_scores["accuracy"] - image_scores["accuracy"], 2),
        "image_detail": image_scores,
        "oracle_detail": oracle_scores,
    }

    save_results(result, output_dir / f"{model_key}_{benchmark}_oracle_results.json")

    log.info("  Image accuracy:  %.1f%%", image_scores["accuracy"])
    log.info("  Oracle accuracy: %.1f%%", oracle_scores["accuracy"])
    log.info("  Perception gap:  %.1f pp", result["perception_gap"])

    del model, processor
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _print_summary(output_dir: Path, model_key: str, benchmarks: list[str]) -> None:
    """Print summary table."""
    print("\n" + "=" * 60)
    print("E5.3 — Oracle Perception Summary")
    print("=" * 60)
    print(f"{'Benchmark':<20} {'Image':>10} {'Oracle':>10} {'Gap':>10}")
    print("-" * 55)

    for benchmark in benchmarks:
        result_path = output_dir / f"{model_key}_{benchmark}_oracle_results.json"
        if result_path.exists():
            with open(result_path) as f:
                r = json.load(f)
            print(f"{benchmark:<20} {r['image_accuracy']:>9.1f}% {r['oracle_accuracy']:>9.1f}% {r['perception_gap']:>+9.1f}")
        else:
            print(f"{benchmark:<20} {'—':>10} {'—':>10} {'—':>10}")


if __name__ == "__main__":
    main()
