#!/usr/bin/env python3
"""E5.5 — CoT quality assessment.

Apply the MME-CoT-inspired protocol: score reasoning chains for quality,
robustness, and efficiency rather than only final accuracy.

Key metrics:
  - No-op reflection rate (reflection steps that change nothing)
  - Chain length vs accuracy correlation
  - Chain efficiency (productive / total steps)
  - SFT vs RL chain quality comparison

Usage:
    python E5_5_cot_quality.py --config config.yaml --model rl_grpo sft_baseline
    python E5_5_cot_quality.py --config config.yaml --model rl_grpo --benchmarks MathVista
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("E5.5")


def main(argv: list[str] | None = None) -> None:
    from common.config import load_config, get
    from functools import partial

    def extra_args(parser):
        parser.add_argument("--model", nargs="+", default=["rl_grpo", "sft_baseline"])
        parser.add_argument("--benchmarks", nargs="*", default=None)
        parser.add_argument("--max-items", type=int, default=None)

    cfg, args = load_config(argv, extra_args_fn=extra_args)

    output_dir = Path(get(cfg, "output_dir", "outputs")) / "e5_5"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_keys = args.model
    benchmarks = args.benchmarks or get(cfg, "e5_5.benchmarks", ["MathVista", "MMMU"])
    cot_suffix = get(cfg, "e5_5.cot_prompt_suffix", "Let's think step by step.")

    from common.dataset_loaders import load_benchmark, LOADERS
    from common.batched_generate import batched_generate, cot_message_fn
    from common.scoring_logic import compute_accuracy
    from common.cot_scorer import analyze_chain, compute_chain_metrics
    from common.model_utils import load_model
    from common.analysis import save_results

    all_metrics: dict[str, dict[str, dict]] = {}

    for model_key in model_keys:
        log.info("=" * 60)
        log.info("CoT quality assessment: %s", model_key)
        log.info("=" * 60)

        adapter_path = get(cfg, f"adapters.{model_key}.path")
        model, processor = load_model(
            base_model=get(cfg, "model.base"),
            adapter_path=adapter_path,
            dtype=get(cfg, "model.dtype", "bfloat16"),
            max_pixels=get(cfg, "model.max_pixels", 1_003_520),
            attn_implementation=get(cfg, "model.attn_implementation", "sdpa"),
        )

        model_metrics = {}

        for benchmark in benchmarks:
            if benchmark not in LOADERS:
                log.warning("No loader for %s — skipping", benchmark)
                continue

            log.info("Running CoT evaluation on %s", benchmark)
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

            # Generate with CoT prompt
            msg_fn = partial(cot_message_fn, suffix=cot_suffix)
            cot_path = output_dir / f"{model_key}_{benchmark}_cot.jsonl"
            predictions = batched_generate(
                model=model, processor=processor, items=items,
                output_path=cot_path, message_fn=msg_fn,
                max_new_tokens=get(cfg, "generation.max_new_tokens", 2048),
            )

            # Score accuracy
            scores = compute_accuracy(predictions)

            # Analyze chains
            analyses = []
            for pred in predictions:
                analysis = analyze_chain(
                    item_id=pred["id"],
                    response=pred.get("response", ""),
                    is_correct=pred.get("is_correct", False),
                    final_answer=pred.get("response", ""),
                )
                analyses.append(analysis)

            chain_metrics = compute_chain_metrics(analyses)
            chain_metrics["accuracy"] = scores["accuracy"]

            model_metrics[benchmark] = chain_metrics
            _log_metrics(benchmark, chain_metrics)

        all_metrics[model_key] = model_metrics

        del model, processor
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Save and compare ---
    save_results(all_metrics, output_dir / "results.json")

    # Comparison table
    _print_comparison(all_metrics, model_keys, benchmarks)

    # Length-accuracy plot
    _plot_length_accuracy(all_metrics, output_dir)

    log.info("E5.5 complete. Results in %s", output_dir)


def _log_metrics(benchmark: str, m: dict) -> None:
    """Log key metrics for one benchmark."""
    log.info("  %s results:", benchmark)
    log.info("    Accuracy:              %.1f%%", m.get("accuracy", 0))
    log.info("    No-op reflection rate: %.1f%%", m.get("noop_reflection_rate", 0))
    log.info("    Chain efficiency:      %.1f%%", m.get("chain_efficiency", 0))
    log.info("    Mean chain length:     %.0f tokens", m.get("mean_chain_length_tokens", 0))
    log.info("    Length-acc correlation: %.3f (p=%.4f)",
             m.get("length_accuracy_correlation", 0), m.get("length_accuracy_p_value", 1))


def _print_comparison(
    all_metrics: dict, model_keys: list[str], benchmarks: list[str],
) -> None:
    """Print comparison table across models."""
    print("\n" + "=" * 80)
    print("E5.5 — CoT Quality Comparison")
    print("=" * 80)

    headers = ["Metric"] + model_keys
    print(f"\n{'':20s}", end="")
    for mk in model_keys:
        print(f"{mk:>20s}", end="")
    print()
    print("-" * (20 + 20 * len(model_keys)))

    for benchmark in benchmarks:
        print(f"\n  [{benchmark}]")
        metrics_to_show = [
            ("Accuracy (%)", "accuracy"),
            ("No-op refl. (%)", "noop_reflection_rate"),
            ("Efficiency (%)", "chain_efficiency"),
            ("Mean length (tok)", "mean_chain_length_tokens"),
            ("Length-acc corr.", "length_accuracy_correlation"),
        ]

        for label, key in metrics_to_show:
            print(f"  {label:20s}", end="")
            for mk in model_keys:
                val = all_metrics.get(mk, {}).get(benchmark, {}).get(key, None)
                if val is not None:
                    print(f"{val:>20.1f}" if isinstance(val, float) else f"{val:>20}", end="")
                else:
                    print(f"{'—':>20s}", end="")
            print()


def _plot_length_accuracy(all_metrics: dict, output_dir: Path) -> None:
    """Plot chain length vs accuracy for each model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for model_key, benchmarks in all_metrics.items():
        for benchmark, metrics in benchmarks.items():
            buckets = metrics.get("length_buckets", [])
            if not buckets:
                continue

            fig, ax = plt.subplots(figsize=(8, 5))
            x = range(len(buckets))
            accuracies = [b["accuracy"] for b in buckets]
            labels = [b["range"] for b in buckets]
            counts = [b["n"] for b in buckets]

            bars = ax.bar(x, accuracies, color="#3498db", alpha=0.8)
            for bar, n in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"n={n}", ha="center", fontsize=8)

            ax.set_xlabel("Chain length (tokens)")
            ax.set_ylabel("Accuracy (%)")
            ax.set_title(f"E5.5: Chain Length vs Accuracy — {model_key} on {benchmark}")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_ylim(0, 100)
            plt.tight_layout()

            plot_path = output_dir / f"{model_key}_{benchmark}_length_accuracy.png"
            plt.savefig(plot_path, dpi=150)
            plt.close()
            log.info("Length-accuracy plot: %s", plot_path)


if __name__ == "__main__":
    main()
