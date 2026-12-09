#!/usr/bin/env python3
"""E5.4 — Shortcut audit.

Drop the image entirely and evaluate text-only. Measures the fraction of
benchmark items that are answerable without visual information.

MathVerse is not audited here: its shortcut check runs through lmms-eval as the
E5.1 benchmark MathVerse_NoImage (Vision Dominant with the image withheld), so the
with/without-image comparison uses the same prompt, decoding and scorer. See
docs/e5_1_evaluation_protocol.md, Section 6.6.

Usage:
    python E5_4_shortcut_audit.py --config config.yaml --model rl_grpo
    python E5_4_shortcut_audit.py --config config.yaml --model sft_baseline --benchmarks MMMU MathVista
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
log = logging.getLogger("E5.4")


def main(argv: list[str] | None = None) -> None:
    from common.config import load_config, get

    def extra_args(parser):
        parser.add_argument("--model", default="rl_grpo",
                            help="Model key to evaluate")
        parser.add_argument("--benchmarks", nargs="*", default=None,
                            help="Benchmarks to audit (default: from config)")
        parser.add_argument("--max-items", type=int, default=None,
                            help="Limit items per benchmark (for quick testing)")

    cfg, args = load_config(argv, extra_args_fn=extra_args)

    output_dir = Path(get(cfg, "output_dir", "outputs")) / "e5_4"
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = args.benchmarks or get(cfg, "e5_4.benchmarks", ["MMMU", "MathVista", "BLINK"])
    model_key = args.model

    # Load model
    from common.model_utils import load_model

    adapter_path = get(cfg, f"adapters.{model_key}.path")
    model, processor = load_model(
        base_model=get(cfg, "model.base"),
        adapter_path=adapter_path,
        dtype=get(cfg, "model.dtype", "bfloat16"),
        max_pixels=get(cfg, "model.max_pixels", 1_003_520),
        attn_implementation=get(cfg, "model.attn_implementation", "sdpa"),
    )

    from common.dataset_loaders import load_benchmark, LOADERS
    from common.batched_generate import batched_generate, text_only_message_fn
    from common.scoring_logic import compute_accuracy
    from common.analysis import save_results

    all_results = {}

    for benchmark in benchmarks:
        if benchmark not in LOADERS:
            log.warning("No custom loader for %s — skipping", benchmark)
            continue

        log.info("=" * 60)
        log.info("Shortcut audit: %s (text-only, no image)", benchmark)
        log.info("=" * 60)

        items_raw = load_benchmark(benchmark, max_items=args.max_items)
        items = [
            {
                "id": item.id,
                "question": item.question,
                "image": item.image,  # kept in dict but ignored by text_only_message_fn
                "answer": item.answer,
                "question_type": item.metadata.get("question_type", "multiple_choice"),
                "category": item.metadata.get("category", ""),
            }
            for item in items_raw
        ]

        results_path = output_dir / f"{model_key}_{benchmark}_text_only.jsonl"
        predictions = batched_generate(
            model=model,
            processor=processor,
            items=items,
            output_path=results_path,
            message_fn=text_only_message_fn,
            max_new_tokens=get(cfg, "generation.max_new_tokens", 2048),
            temperature=get(cfg, "generation.temperature", 0.0),
            do_sample=get(cfg, "generation.do_sample", False),
        )

        scores = compute_accuracy(predictions)
        all_results[benchmark] = {
            "text_only_accuracy": scores["accuracy"],
            "correct": scores["correct"],
            "total": scores["total"],
            "ci_lower": scores["ci_lower"],
            "ci_upper": scores["ci_upper"],
            "per_category": scores.get("per_category", {}),
        }

        log.info("  Text-only accuracy: %.1f%% (%d/%d)",
                 scores["accuracy"], scores["correct"], scores["total"])

    # --- Compare with E5.1 multimodal results if available ---
    e5_1_path = Path(get(cfg, "output_dir", "outputs")) / "e5_1" / "results.json"
    if e5_1_path.exists():
        from common.analysis import load_results
        e5_1_results = load_results(e5_1_path)
        model_e5_1 = e5_1_results.get(model_key, {})

        log.info("\n" + "=" * 60)
        log.info("Shortcut audit comparison (text-only vs multimodal)")
        log.info("=" * 60)
        print(f"\n{'Benchmark':<20} {'Multimodal':>12} {'Text-only':>12} {'Shortcut %':>12}")
        print("-" * 60)

        for benchmark in benchmarks:
            mm_score = model_e5_1.get(benchmark, {}).get("Overall", None)
            to_score = all_results.get(benchmark, {}).get("text_only_accuracy", None)
            if mm_score is not None and to_score is not None:
                shortcut_rate = to_score  # text-only accuracy = shortcut rate
                print(f"{benchmark:<20} {mm_score:>11.1f}% {to_score:>11.1f}% {shortcut_rate:>11.1f}%")
                all_results[benchmark]["multimodal_accuracy"] = mm_score
                all_results[benchmark]["shortcut_rate"] = shortcut_rate
            elif to_score is not None:
                print(f"{benchmark:<20} {'N/A':>12} {to_score:>11.1f}% {'N/A':>12}")
    else:
        log.info("No E5.1 results found at %s — run E5.1 first for comparison", e5_1_path)

    save_results(all_results, output_dir / "results.json")
    log.info("E5.4 complete. Results in %s", output_dir)


if __name__ == "__main__":
    main()
