#!/usr/bin/env python3
"""E5.1 — Diagnostic sweep.

Evaluate the Stage 4 RL model and its SFT baseline on perception and
reasoning benchmarks (BLINK, MMVP, optionally MathVerse and EMMA).

Two evaluation paths:
  Path A — lmms-eval harness in isolated venv (requires merged models)
  Path B — Custom inference + scoring (fallback)

Usage:
    # Default: BLINK + MMVP via lmms-eval
    python E5_1_diagnostic_sweep.py --config config.yaml

    # Include secondary benchmarks (MathVerse, EMMA)
    python E5_1_diagnostic_sweep.py --config config.yaml --include-secondary

    # Force custom inference (skip lmms-eval)
    python E5_1_diagnostic_sweep.py --config config.yaml --custom-only

    # Single model only
    python E5_1_diagnostic_sweep.py --config config.yaml --models rl_grpo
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
log = logging.getLogger("E5.1")


def main(argv: list[str] | None = None) -> None:
    from common.config import load_config, get

    def extra_args(parser):
        parser.add_argument("--include-secondary", action="store_true",
                            help="Include MathVerse and EMMA benchmarks")
        parser.add_argument("--custom-only", action="store_true",
                            help="Force custom inference path (skip lmms-eval)")
        parser.add_argument("--models", nargs="*", default=None,
                            help="Model keys to evaluate (default: all in config)")

    cfg, args = load_config(argv, extra_args_fn=extra_args)

    output_dir = Path(get(cfg, "output_dir", "outputs")) / "e5_1"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Determine benchmarks ---
    benchmarks = list(get(cfg, "e5_1.benchmarks.primary", ["BLINK", "MMVP"]))
    if args.include_secondary:
        benchmarks += get(cfg, "e5_1.benchmarks.secondary", [])
    log.info("Benchmarks: %s", benchmarks)

    # --- Determine models ---
    model_keys = args.models or get(cfg, "e5_1.models", ["sft_baseline", "rl_grpo"])
    log.info("Models: %s", model_keys)

    # --- Choose evaluation path ---
    all_results: dict[str, dict[str, dict]] = {}

    if not args.custom_only:
        all_results = _run_harness_path(cfg, model_keys, benchmarks, output_dir)

    # Fallback: if no model produced any benchmark scores, use custom inference
    has_scores = any(
        bool(scores) for scores in all_results.values()
    ) if all_results else False

    if not has_scores:
        if all_results:
            log.warning("lmms-eval produced no scores — falling back to custom inference")
        else:
            log.info("Falling back to custom inference path")
        all_results = _run_custom_path(cfg, model_keys, benchmarks, output_dir)

    # --- Capability profile ---
    from common.analysis import (
        build_capability_profile,
        print_capability_table,
        plot_capability_comparison,
        save_results,
    )

    save_results(all_results, output_dir / "results.json")

    rows = build_capability_profile(all_results)
    table = print_capability_table(rows)

    # Save table as CSV
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        df.to_csv(output_dir / "capability_profile.csv", index=False)
        log.info("Capability profile saved to %s", output_dir / "capability_profile.csv")

    # Plot
    plot_capability_comparison(rows, output_dir / "capability_comparison.png")

    log.info("E5.1 complete. Results in %s", output_dir)


# ---------------------------------------------------------------------------
# Path A — lmms-eval
# ---------------------------------------------------------------------------

def _run_harness_path(
    cfg: dict, model_keys: list[str], benchmarks: list[str], output_dir: Path,
) -> dict[str, dict[str, dict]]:
    """Run evaluation via lmms-eval subprocess."""
    from common.config import get
    from common.lmms_eval_runner import LmmsEvalRunner

    runner = LmmsEvalRunner(
        venv=get(cfg, "lmms_eval.venv", ""),
        work_dir=get(cfg, "lmms_eval.work_dir", "outputs/lmms_eval"),
        model_type=get(cfg, "lmms_eval.model_type", "qwen2_5_vl"),
        timeout=get(cfg, "lmms_eval.timeout_s", None),
    )

    if not runner.available:
        log.warning("lmms-eval not available — will fall back to custom path")
        return {}

    all_results = {}
    merged_paths = get(cfg, "merged_models", {})

    for model_key in model_keys:
        model_path = merged_paths.get(model_key)
        if not model_path or not Path(model_path).exists():
            log.error("Merged model not found for %s at %s. Run merge_adapters.py first.",
                      model_key, model_path)
            continue

        log.info("=" * 60)
        log.info("Evaluating %s via lmms-eval", model_key)
        log.info("=" * 60)

        try:
            results = runner.run(
                model_path=model_path,
                benchmarks=benchmarks,
                model_label=model_key,
            )
            all_results[model_key] = results
        except Exception as e:
            log.error("lmms-eval failed for %s: %s", model_key, e)
            continue

    return all_results


# ---------------------------------------------------------------------------
# Path B — Custom inference
# ---------------------------------------------------------------------------

def _run_custom_path(
    cfg: dict, model_keys: list[str], benchmarks: list[str], output_dir: Path,
) -> dict[str, dict[str, dict]]:
    """Run evaluation via custom inference + scoring."""
    from common.config import get
    from common.model_utils import load_model
    from common.dataset_loaders import load_benchmark, LOADERS
    from common.batched_generate import batched_generate, default_message_fn
    from common.scoring_logic import compute_accuracy

    all_results = {}

    for model_key in model_keys:
        log.info("=" * 60)
        log.info("Evaluating %s via custom inference", model_key)
        log.info("=" * 60)

        # Load model
        adapter_path = get(cfg, f"adapters.{model_key}.path")
        model, processor = load_model(
            base_model=get(cfg, "model.base"),
            adapter_path=adapter_path,
            dtype=get(cfg, "model.dtype", "bfloat16"),
            max_pixels=get(cfg, "model.max_pixels", 1_003_520),
            attn_implementation=get(cfg, "model.attn_implementation", "sdpa"),
        )

        model_results = {}

        for benchmark in benchmarks:
            if benchmark not in LOADERS:
                log.warning("No custom loader for %s — skipping (use VLMEvalKit)", benchmark)
                continue

            log.info("Running %s on %s", model_key, benchmark)
            items_raw = load_benchmark(benchmark)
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

            results_path = output_dir / f"{model_key}_{benchmark}_predictions.jsonl"
            predictions = batched_generate(
                model=model,
                processor=processor,
                items=items,
                output_path=results_path,
                message_fn=default_message_fn,
                max_new_tokens=get(cfg, "generation.max_new_tokens", 2048),
                temperature=get(cfg, "generation.temperature", 0.0),
                do_sample=get(cfg, "generation.do_sample", False),
            )

            scores = compute_accuracy(predictions)
            model_results[benchmark] = {"Overall": scores["accuracy"], **scores}
            log.info("  %s accuracy: %.1f%% (%d/%d)",
                     benchmark, scores["accuracy"], scores["correct"], scores["total"])

            if benchmark == "MMVP":
                pair_acc = _mmvp_pair_accuracy(predictions)
                model_results[benchmark]["pair_accuracy"] = pair_acc
                log.info("  MMVP pair accuracy: %.1f%%", pair_acc)

        all_results[model_key] = model_results

        # Free GPU memory before loading next model
        del model, processor
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_results


def _mmvp_pair_accuracy(predictions: list[dict]) -> float:
    """MMVP's official metric: a pair (questions 1&2, 3&4, ...) counts only if both are correct."""
    pairs: dict[int, list[bool]] = {}
    for p in predictions:
        pairs.setdefault((int(p["id"]) - 1) // 2, []).append(bool(p.get("is_correct")))
    complete = [v for v in pairs.values() if len(v) == 2]
    if not complete:
        return 0.0
    return round(100 * sum(all(v) for v in complete) / len(complete), 2)


if __name__ == "__main__":
    main()
