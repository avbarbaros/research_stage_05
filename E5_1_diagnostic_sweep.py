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

    # Include secondary benchmarks (MathVerse, judge-free)
    python E5_1_diagnostic_sweep.py --config config.yaml --include-secondary

    # MathVerse in chunks (one Colab session each); results merge across runs
    python E5_1_diagnostic_sweep.py --config config.yaml --models rl_grpo \
        --benchmarks MathVerse --subtasks text_dominant text_lite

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
                            help="Include secondary benchmarks (MathVerse)")
        parser.add_argument("--custom-only", action="store_true",
                            help="Force custom inference path (skip lmms-eval)")
        parser.add_argument("--models", nargs="*", default=None,
                            help="Model keys to evaluate (default: all in config)")
        parser.add_argument("--benchmarks", nargs="*", default=None,
                            help="Override benchmark list (e.g. --benchmarks MMVP)")
        parser.add_argument("--subtasks", nargs="*", default=None,
                            help="Run only these sub-tasks of each benchmark, e.g. MathVerse "
                                 "versions text_lite vision_only; earlier runs of the other "
                                 "sub-tasks are still included in the scores")
        parser.add_argument("--rescore-only", action="store_true",
                            help="Re-score existing lmms-eval sample logs; run no inference")
        parser.add_argument("--report-only", action="store_true",
                            help="Rebuild results.json and report.md from saved per-model results")
        parser.add_argument("--smoke", type=int, nargs="?", const=5, default=None, metavar="N",
                            help="Smoke test: N items per task (default 5), written to separate "
                                 "*_smoke folders so full-run results are never mixed with it")

    cfg, args = load_config(argv, extra_args_fn=extra_args)

    output_dir = Path(get(cfg, "output_dir", "outputs")) / "e5_1"
    if args.smoke:
        output_dir = output_dir.with_name("e5_1_smoke")
        cfg.setdefault("lmms_eval", {})["work_dir"] = (
            get(cfg, "lmms_eval.work_dir", "outputs/lmms_eval").rstrip("/") + "_smoke")
        log.info("SMOKE TEST: %d items per task → %s", args.smoke, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        _finalize(cfg, output_dir)
        return

    # --- Determine benchmarks ---
    benchmarks = list(get(cfg, "e5_1.benchmarks.primary", ["BLINK", "MMVP"]))
    if args.include_secondary:
        benchmarks += get(cfg, "e5_1.benchmarks.secondary", [])
    if args.benchmarks:
        benchmarks = args.benchmarks
    log.info("Benchmarks: %s", benchmarks)

    # --- Determine models ---
    model_keys = args.models or get(cfg, "e5_1.models", ["sft_baseline", "rl_grpo"])
    log.info("Models: %s", model_keys)

    # --- Choose evaluation path ---
    all_results: dict[str, dict[str, dict]] = {}

    if args.rescore_only:
        all_results = _rescore_harness_outputs(cfg, model_keys, benchmarks)
        if not any(all_results.values()):
            log.error("No lmms-eval sample logs found to re-score")
            sys.exit(1)
    elif not args.custom_only:
        all_results = _run_harness_path(cfg, model_keys, benchmarks, output_dir,
                                        limit=args.smoke, subtasks=args.subtasks)

    # Fallback: if no model produced any benchmark scores, use custom inference
    has_scores = any(
        bool(scores) for scores in all_results.values()
    ) if all_results else False

    if not has_scores:
        if all_results:
            log.warning("lmms-eval produced no scores — falling back to custom inference")
        else:
            log.info("Falling back to custom inference path")
        all_results = _run_custom_path(cfg, model_keys, benchmarks, output_dir, limit=args.smoke)

    _save_per_model(all_results, output_dir / "per_model")
    _write_mathverse_audits(cfg, all_results, output_dir)

    if args.smoke and not args.custom_only:
        runner = _make_runner(cfg)
        log.info("Sample responses and applied generation settings:")
        for model_key in model_keys:
            runner.preview(model_key, benchmarks)

    _finalize(cfg, output_dir)


def _save_per_model(all_results: dict[str, dict[str, dict]], per_model_dir: Path) -> None:
    """Merge this run into per_model/{model}.json, replacing only the benchmarks just scored."""
    per_model_dir.mkdir(parents=True, exist_ok=True)
    for model_key, bench_scores in all_results.items():
        if not bench_scores:
            continue
        path = per_model_dir / f"{model_key}.json"
        saved = json.loads(path.read_text()) if path.exists() else {"results": {}, "items": {}}
        for bench, scores in bench_scores.items():
            scores = dict(scores)
            saved["items"][bench] = scores.pop("_items", {})
            source = scores.pop("_item_source", None)
            if source is not None:
                saved.setdefault("item_meta", {})[bench] = source
            saved["results"][bench] = scores
        path.write_text(json.dumps(saved, indent=2))
        log.info("Saved %s results to %s", model_key, path)


def _write_mathverse_audits(cfg: dict, all_results: dict[str, dict[str, dict]],
                            output_dir: Path) -> None:
    """{benchmark}_audit_{model}.csv: every item's answer, extraction and verdict, for
    manually checking the rule-based scorer."""
    runner = _make_runner(cfg)
    for model_key, bench_scores in all_results.items():
        for bench in bench_scores:
            if runner.task_for(bench).startswith("mathverse"):
                path = runner.write_mathverse_audit(
                    model_key, bench, output_dir / f"{bench.lower()}_audit_{model_key}.csv")
                if path:
                    log.info("MathVerse audit sheet: %s", path)


def _finalize(cfg: dict, output_dir: Path) -> None:
    """Combine every saved model into results.json, report.md, CSV and plot."""
    from common.config import get
    from common.report import write_e5_1_report
    from common.analysis import (
        build_capability_profile,
        print_capability_table,
        plot_capability_comparison,
        save_results,
    )

    per_model_dir = output_dir / "per_model"
    order = list(get(cfg, "e5_1.models", []))
    saved = {p.stem: json.loads(p.read_text()) for p in sorted(per_model_dir.glob("*.json"))}
    if not saved:
        log.error("No saved model results in %s", per_model_dir)
        sys.exit(1)
    keys = [k for k in order if k in saved] + [k for k in saved if k not in order]

    all_results = {k: saved[k]["results"] for k in keys}
    items = {k: saved[k]["items"] for k in keys}
    item_meta = {k: saved[k].get("item_meta", {}) for k in keys}
    save_results(all_results, output_dir / "results.json")

    labels = {k: get(cfg, f"adapters.{k}.name", k) for k in keys}
    if "base" in labels:
        labels["base"] = f"Base ({get(cfg, 'model.base', 'base')})"
    report_path = write_e5_1_report(all_results, items, labels, output_dir / "report.md",
                                    item_meta=item_meta)
    log.info("Report written to %s", report_path)

    rows = build_capability_profile(all_results)
    table = print_capability_table(rows)

    # Save table as CSV
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        df.to_csv(output_dir / "capability_profile.csv", index=False)
        log.info("Capability profile saved to %s", output_dir / "capability_profile.csv")

    # Plot
    plot_capability_comparison(rows, output_dir / "capability_comparison.png",
                               title="E5.1 Diagnostic Sweep: " + " vs ".join(keys))

    log.info("E5.1 complete. Results in %s", output_dir)


# ---------------------------------------------------------------------------
# Path A — lmms-eval
# ---------------------------------------------------------------------------

def _make_runner(cfg: dict):
    from common.config import get
    from common.lmms_eval_runner import LmmsEvalRunner

    include_path = get(cfg, "lmms_eval.include_path", None)
    if include_path and not Path(include_path).is_absolute():
        include_path = str(Path(__file__).resolve().parent / include_path)
    return LmmsEvalRunner(
        venv=get(cfg, "lmms_eval.venv", ""),
        work_dir=get(cfg, "lmms_eval.work_dir", "outputs/lmms_eval"),
        model_type=get(cfg, "lmms_eval.model_type", "qwen2_5_vl"),
        timeout=get(cfg, "lmms_eval.timeout_s", None),
        include_path=include_path,
        task_map=get(cfg, "lmms_eval.task_map", None),
    )


def _rescore_harness_outputs(
    cfg: dict, model_keys: list[str], benchmarks: list[str],
) -> dict[str, dict[str, dict]]:
    runner = _make_runner(cfg)
    all_results = {}
    for model_key in model_keys:
        log.info("Re-scoring saved lmms-eval outputs for %s", model_key)
        all_results[model_key] = runner.parse_existing(model_key, benchmarks)
    return all_results


def _run_harness_path(
    cfg: dict, model_keys: list[str], benchmarks: list[str], output_dir: Path,
    limit: int | None = None, subtasks: list[str] | None = None,
) -> dict[str, dict[str, dict]]:
    """Run evaluation via lmms-eval subprocess."""
    from common.config import get

    runner = _make_runner(cfg)

    if not runner.available:
        log.warning("lmms-eval not available — will fall back to custom path")
        return {}

    all_results = {}
    merged_paths = get(cfg, "merged_models", {})

    for model_key in model_keys:
        model_path = merged_paths.get(model_key)
        is_hub_id = bool(model_path) and model_key == "base"
        if not model_path or not (is_hub_id or Path(model_path).exists()):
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
                gen_kwargs=get(cfg, "lmms_eval.gen_kwargs", None),
                limit=limit,
                subtasks=subtasks,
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
    limit: int | None = None,
) -> dict[str, dict[str, dict]]:
    """Run evaluation via custom inference + scoring."""
    from common.config import get
    from common.model_utils import load_model
    from common.dataset_loaders import load_benchmark, LOADERS
    from common.batched_generate import batched_generate, default_message_fn
    from common.scoring_logic import compute_accuracy, extract_choice_letter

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
                log.warning("No custom loader for %s — skipping (lmms-eval only)", benchmark)
                continue

            log.info("Running %s on %s", model_key, benchmark)
            items_raw = load_benchmark(benchmark, max_items=limit)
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
            model_results[benchmark] = {
                "Overall": scores["accuracy"], **scores,
                "unparsed_rate": round(100 * sum(
                    not extract_choice_letter(p.get("response", "")) for p in predictions
                ) / max(len(predictions), 1), 2),
                "_items": {str(p["id"]): bool(p.get("is_correct")) for p in predictions},
            }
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
