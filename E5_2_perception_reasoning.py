#!/usr/bin/env python3
"""E5.2 — Perception vs reasoning error decomposition.

For 300+ failed items on MathVista/MMMU, classify each failure as:
  - PERCEPTION: model misread the image
  - REASONING: correct perception, wrong logic
  - AMBIGUOUS: cannot clearly separate

Uses VLM-as-judge with a structured prompt.

Usage:
    python E5_2_perception_reasoning.py --config config.yaml --model rl_grpo
    python E5_2_perception_reasoning.py --config config.yaml --model rl_grpo --sample-size 100
    python E5_2_perception_reasoning.py --config config.yaml --from-predictions outputs/e5_1/rl_grpo_MathVista_predictions.jsonl
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("E5.2")


def main(argv: list[str] | None = None) -> None:
    from common.config import load_config, get

    def extra_args(parser):
        parser.add_argument("--model", default="rl_grpo")
        parser.add_argument("--sample-size", type=int, default=None,
                            help="Override config sample size")
        parser.add_argument("--benchmarks", nargs="*", default=None)
        parser.add_argument("--from-predictions", nargs="*", default=None,
                            help="Load failed items from existing prediction JSONL files")
        parser.add_argument("--max-items", type=int, default=None,
                            help="Limit items per benchmark for initial inference")

    cfg, args = load_config(argv, extra_args_fn=extra_args)

    output_dir = Path(get(cfg, "output_dir", "outputs")) / "e5_2"
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_size = args.sample_size or get(cfg, "e5_2.sample_size", 300)
    model_key = args.model
    benchmarks = args.benchmarks or get(cfg, "e5_2.source_benchmarks", ["MathVista", "MMMU"])

    # --- Step 1: Collect failed items ---
    failed_items = _collect_failures(cfg, args, model_key, benchmarks, output_dir)
    log.info("Total failed items: %d", len(failed_items))

    if not failed_items:
        log.error("No failed items found — nothing to classify")
        sys.exit(1)

    # --- Step 2: Load judge model ---
    from common.model_utils import load_model, generate_response

    adapter_path = get(cfg, f"adapters.{model_key}.path")
    model, processor = load_model(
        base_model=get(cfg, "model.base"),
        adapter_path=adapter_path,
        dtype=get(cfg, "model.dtype", "bfloat16"),
        max_pixels=get(cfg, "model.max_pixels", 1_003_520),
        attn_implementation=get(cfg, "model.attn_implementation", "sdpa"),
    )

    def gen_fn(m, p, messages, **kwargs):
        return generate_response(m, p, messages, **kwargs)

    # --- Step 3: Classify errors ---
    from common.error_classifier import classify_batch, compute_distribution

    classifications = classify_batch(
        model=model,
        processor=processor,
        failed_items=failed_items,
        generate_fn=gen_fn,
        sample_size=sample_size,
        seed=get(cfg, "seed", 42),
    )

    # --- Step 4: Compute and save results ---
    distribution = compute_distribution(classifications)

    # Save classifications
    cls_data = [asdict(c) for c in classifications]
    with open(output_dir / "classifications.jsonl", "w") as f:
        for c in cls_data:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Save distribution
    from common.analysis import save_results, plot_error_distribution
    save_results(distribution, output_dir / "distribution.json")

    # Print summary
    print("\n" + "=" * 60)
    print("E5.2 — Perception vs Reasoning Error Distribution")
    print("=" * 60)
    for cat, pct in distribution["percentages"].items():
        count = distribution["counts"][cat]
        print(f"  {cat:<15} {count:>4} ({pct:.1f}%)")
    print(f"  {'TOTAL':<15} {distribution['total']:>4}")

    # Per-benchmark breakdown
    per_bench = {}
    for c in classifications:
        bench = next(
            (fi.get("benchmark", "") for fi in failed_items if fi.get("id") == c.item_id),
            "unknown",
        )
        per_bench.setdefault(bench, []).append(c.category)

    if len(per_bench) > 1:
        print(f"\nPer-benchmark breakdown:")
        for bench, cats in per_bench.items():
            n = len(cats)
            perc = {c: round(cats.count(c) / n * 100, 1) for c in ["PERCEPTION", "REASONING", "AMBIGUOUS"]}
            print(f"  {bench}: P={perc['PERCEPTION']}% R={perc['REASONING']}% A={perc['AMBIGUOUS']}% (n={n})")

    # Plot
    plot_error_distribution(distribution["counts"], output_dir / "error_distribution.png")

    log.info("E5.2 complete. Results in %s", output_dir)


def _collect_failures(
    cfg: dict, args, model_key: str, benchmarks: list[str], output_dir: Path,
) -> list[dict]:
    """Collect failed items — either from existing predictions or by running inference."""
    from common.config import get

    failed_items = []

    # Option 1: Load from existing prediction files
    if args.from_predictions:
        for path in args.from_predictions:
            path = Path(path)
            if not path.exists():
                log.warning("Prediction file not found: %s", path)
                continue
            with open(path) as f:
                for line in f:
                    item = json.loads(line)
                    if not item.get("is_correct", True):
                        # Determine benchmark from filename
                        benchmark = "unknown"
                        for b in ["MathVista", "MMMU", "BLINK", "MMVP"]:
                            if b in path.stem:
                                benchmark = b
                                break
                        item["benchmark"] = benchmark
                        failed_items.append(item)
            log.info("Loaded %d failures from %s", len([i for i in failed_items if i.get("benchmark") != "unknown"]), path)
        return failed_items

    # Option 2: Run inference and collect failures
    from common.model_utils import load_model
    from common.dataset_loaders import load_benchmark, LOADERS
    from common.batched_generate import batched_generate, default_message_fn
    from common.scoring_logic import compute_accuracy

    adapter_path = get(cfg, f"adapters.{model_key}.path")
    model, processor = load_model(
        base_model=get(cfg, "model.base"),
        adapter_path=adapter_path,
        dtype=get(cfg, "model.dtype", "bfloat16"),
        max_pixels=get(cfg, "model.max_pixels", 1_003_520),
        attn_implementation=get(cfg, "model.attn_implementation", "sdpa"),
    )

    for benchmark in benchmarks:
        if benchmark not in LOADERS:
            log.warning("No loader for %s — skipping", benchmark)
            continue

        log.info("Running inference on %s to collect failures", benchmark)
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

        predictions_path = output_dir / f"{model_key}_{benchmark}_predictions.jsonl"
        predictions = batched_generate(
            model=model,
            processor=processor,
            items=items,
            output_path=predictions_path,
            message_fn=default_message_fn,
            max_new_tokens=get(cfg, "generation.max_new_tokens", 2048),
        )

        # Score and collect failures
        compute_accuracy(predictions)  # sets is_correct on each item
        for pred in predictions:
            if not pred.get("is_correct", True):
                # Re-attach image for the judge
                orig = next((it for it in items_raw if str(it.id) == str(pred["id"])), None)
                if orig:
                    pred["image"] = orig.image
                pred["benchmark"] = benchmark
                failed_items.append(pred)

        log.info("  %s: %d failures collected", benchmark, sum(1 for p in predictions if not p.get("is_correct", True)))

    # Free model memory (will reload for judging)
    del model, processor
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return failed_items


if __name__ == "__main__":
    main()
