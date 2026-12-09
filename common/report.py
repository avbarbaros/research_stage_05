"""Markdown report for E5.1: all models side by side, with paired significance tests."""

from __future__ import annotations

from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from common.stats import mcnemar_test


def write_e5_1_report(
    results: dict[str, dict[str, dict]],
    items: dict[str, dict[str, dict[str, bool]]],
    labels: dict[str, str],
    output_path: str | Path,
    item_meta: dict[str, dict[str, dict[str, str]]] | None = None,
) -> Path:
    """results: model → benchmark → scores; items: model → benchmark → item_id → correct;
    item_meta: model → benchmark → item_id → source (MathVerse only).

    Models appear in the order of `results`.
    """
    models = list(results)
    benchmarks = sorted({b for r in results.values() for b in r})

    out = [
        "# E5.1 Diagnostic Sweep — Results",
        "",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        "## Models",
        "",
        _table(["Key", "Model"], [[f"`{m}`", labels.get(m, m)] for m in models]),
        "",
        "**Scoring.** Accuracy in %, with 95% Wilson confidence intervals. The answer letter "
        "is read from `<CONCLUSION>…</CONCLUSION>` when present, otherwise from the raw "
        "response (`common/scoring_logic.extract_choice_letter`). MathVerse is scored by "
        "deterministic rules (`common/mathverse_scoring.py`) instead of the GPT judge of the "
        "paper and lmms-eval; see `docs/e5_1_evaluation_protocol.md`. MMVP pair accuracy counts "
        "an image pair as correct only if both of its questions are. **Bold** marks the best "
        "model per row.",
        "",
        "## Main results",
        "",
        _main_table(results, models, benchmarks),
        "",
    ]

    if len(models) > 1:
        out += [
            "## Pairwise comparisons",
            "",
            "Δ is the second model minus the first, in percentage points. Win counts and the "
            "McNemar test use the items both models answered. `*` marks p < 0.05.",
            "",
            _pairwise_table(results, items, models, benchmarks),
            "",
        ]

    item_meta = item_meta or {}
    reliance = _version_pair_table(
        items, item_meta, models, ("MathVerse", _MV + "text_dominant"),
        ("MathVerse_TextOnly", _MV + "text_only"), ("Text Dominant", "Text Only"))
    if reliance:
        out += [
            "## MathVerse: does the diagram help?",
            "",
            "Text Dominant and Text Only pose the same problems; Text Only removes the diagram. "
            "Δ = Text Dominant − Text Only. A gap near zero means the model solves these "
            "problems from the text alone. Paired by problem; McNemar as above.",
            "",
            reliance,
            "",
        ]

    shortcut = _version_pair_table(
        items, item_meta, models, ("MathVerse", _MV + "vision_dominant"),
        ("MathVerse_NoImage", _MV + "vision_dominant_noimg"), ("With image", "Without image"),
        by_source=True, chance=_NOIMG_CHANCE)
    if shortcut:
        out += [
            "## MathVerse shortcut check (E5.4): Vision Dominant without the image",
            "",
            "Vision Dominant puts the numeric conditions (angles, lengths) only in the diagram. "
            "Without the image the question is unsolvable, so accuracy above *Chance* (a "
            "random option on multiple-choice items, 0 on free form) means the model answers "
            "from option priors or recalls the problem. *GeoQA* items come from the source of "
            "the GeoQA+ training data; a gain on them alone points to memorisation. "
            "Δ = with − without image; paired by problem; McNemar as above.",
            "",
            shortcut,
            "",
        ]

    for bench in benchmarks:
        for key, title, col in (("per_category", "by sub-task", "Sub-task"),
                                ("per_question_type", "by question type", "Question type"),
                                ("per_source", "by source", "Source"),
                                ("per_subfield", "by subfield", "Subfield")):
            sub = _subtask_table(results, models, bench, key, col)
            if sub:
                out += [f"## {bench} {title}", "", sub, ""]

    out += [
        "## Answer-format compliance",
        "",
        "*Unparsed* is the share of responses with no answer letter found (counted as wrong). "
        "*lmms-eval official* is the harness's own score. Its parsers expect a bare letter, so "
        "they mis-score models that answer in the LLaVA-CoT tag format: BLINK's finds no answer, "
        "and MMVP's picks up stray letters from the reasoning text. For MathVerse the harness "
        "runs our own rule-based scorer, so the two numbers should agree.",
        "",
        _compliance_table(results, models, benchmarks),
        "",
    ]

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out))
    return path


def _main_table(results, models, benchmarks) -> str:
    rows = []
    for bench in benchmarks:
        accs = {m: results[m].get(bench, {}).get("Overall") for m in models}
        n = next((results[m][bench].get("total") for m in models if bench in results[m]), None)
        cells = []
        for m in models:
            s = results[m].get(bench)
            if not s:
                cells.append("—")
                continue
            ci = f" [{s['ci_lower']:.1f}, {s['ci_upper']:.1f}]" if "ci_lower" in s else ""
            cells.append(_bold_if_best(f"{s['Overall']:.1f}{ci}", accs, m))
        rows.append([f"{bench}" + (f" (n={n})" if n else "")] + cells)

        pairs = {m: results[m].get(bench, {}).get("pair_accuracy") for m in models}
        if any(v is not None for v in pairs.values()):
            rows.append([f"{bench} pair acc."] + [
                "—" if pairs[m] is None else _bold_if_best(f"{pairs[m]:.1f}", pairs, m)
                for m in models
            ])
    return _table(["Benchmark"] + [f"`{m}`" for m in models], rows)


def _pairwise_table(results, items, models, benchmarks) -> str:
    rows = []
    for bench in benchmarks:
        for a, b in combinations(models, 2):
            sa, sb = results[a].get(bench), results[b].get(bench)
            if not sa or not sb:
                continue
            ia, ib = items.get(a, {}).get(bench, {}), items.get(b, {}).get(bench, {})
            shared = ia.keys() & ib.keys()
            both = sum(ia[k] and ib[k] for k in shared)
            a_only = sum(ia[k] and not ib[k] for k in shared)
            b_only = sum(ib[k] and not ia[k] for k in shared)
            neither = len(shared) - both - a_only - b_only
            if shared:
                _, p = mcnemar_test(both, a_only, b_only, neither)
                p_cell = f"{p:.3g}{' *' if p < 0.05 else ''}"
            else:
                p_cell = "n/a"
            delta = sb["Overall"] - sa["Overall"]
            rows.append([bench, f"`{a}` → `{b}`", f"{delta:+.1f}",
                         str(b_only), str(a_only), str(len(shared)), p_cell])
    return _table(["Benchmark", "Comparison", "Δ (pp)", "Only 2nd correct",
                   "Only 1st correct", "Paired n", "McNemar p"], rows)


# Chance accuracy of Vision Dominant without the image: 1/len(options) on multiple-choice
# items (options remain in the text), 0 on free form. Computed from the dataset's prompts.
_NOIMG_CHANCE = {"all": 14.3, "GeoQA": 24.9, "other": 10.8}

_MV = "mathverse_nojudge_"


def _version_items(items, model, bench, task) -> dict[str, bool]:
    """problem_index → correct for one MathVerse task."""
    return {k.split(":", 1)[1]: v for k, v in items.get(model, {}).get(bench, {}).items()
            if k.startswith(task + ":")}


def _version_pair_table(items, item_meta, models, a, b, labels, by_source=False,
                        chance=None) -> str | None:
    """Same problems under two MathVerse versions, paired per model.

    a, b: (benchmark, task). Δ = a − b. With by_source, adds GeoQA (the source of the
    GeoQA+ training data) and all other sources as separate rows.
    """
    rows = []
    for m in models:
        ia, ib = _version_items(items, m, *a), _version_items(items, m, *b)
        shared = ia.keys() & ib.keys()
        if not shared:
            continue
        groups = [("all", shared)]
        if by_source:
            src = {k.split(":", 1)[1]: v for k, v in
                   item_meta.get(m, {}).get(a[0], {}).items() if k.startswith(a[1] + ":")}
            if any(v != "unknown" for v in src.values()):
                groups += [("GeoQA", {k for k in shared if src.get(k) == "GeoQA"}),
                           ("other", {k for k in shared if src.get(k, "unknown") != "GeoQA"})]
        for name, keys in groups:
            if not keys:
                continue
            both = sum(ia[k] and ib[k] for k in keys)
            a_only = sum(ia[k] and not ib[k] for k in keys)
            b_only = sum(ib[k] and not ia[k] for k in keys)
            _, p = mcnemar_test(both, a_only, b_only, len(keys) - both - a_only - b_only)
            acc_a, acc_b = 100 * (both + a_only) / len(keys), 100 * (both + b_only) / len(keys)
            row = [f"`{m}`"] + ([name] if by_source else []) + [
                f"{acc_a:.1f}", f"{acc_b:.1f}"]
            if chance:
                row.append(f"{chance.get(name, chance['all']):.1f}")
            rows.append(row + [f"{acc_a - acc_b:+.1f}", str(a_only), str(b_only), str(len(keys)),
                               f"{p:.3g}{' *' if p < 0.05 else ''}"])
    if not rows:
        return None
    header = ["Model"] + (["Items"] if by_source else []) + [labels[0], labels[1]]
    header += (["Chance"] if chance else []) + [
        "Δ (pp)", f"Only {labels[0].lower()}", f"Only {labels[1].lower()}", "Paired n", "McNemar p"]
    return _table(header, rows)


def _subtask_table(results, models, bench, key="per_category", col="Sub-task") -> str | None:
    """One row per entry of scores[key], in the order the scorer produced them."""
    subtasks = list(dict.fromkeys(
        t for m in models for t in results[m].get(bench, {}).get(key, {})))
    if len(subtasks) < 2:
        return None
    # Task names share a prefix (blink_…, mathverse_nojudge_…); show only the rest
    prefix = ""
    if key == "per_category":
        common = subtasks[0]
        for t in subtasks[1:]:
            while not t.startswith(common):
                common = common[:-1]
        prefix = common[:common.rfind("_") + 1]
    rows = []
    for t in subtasks:
        accs = {m: results[m].get(bench, {}).get(key, {}).get(t, {}).get("accuracy")
                for m in models}
        n = next((results[m][bench][key][t]["total"] for m in models
                  if t in results[m].get(bench, {}).get(key, {})), "")
        name = t.removeprefix(prefix).replace("_", " ")
        name = name.title() if key == "per_category" else name
        rows.append([name, str(n)] + [
            "—" if accs[m] is None else _bold_if_best(f"{accs[m]:.1f}", accs, m) for m in models
        ])
    return _table([col, "n"] + [f"`{m}`" for m in models], rows)


def _compliance_table(results, models, benchmarks) -> str:
    rows = []
    for bench in benchmarks:
        cells = []
        for m in models:
            s = results[m].get(bench)
            if not s:
                cells.append("—")
                continue
            unparsed = s.get("unparsed_rate")
            official = s.get("lmms_eval_official", {}).get("Overall")
            cells.append(" / ".join([
                "—" if unparsed is None else f"{unparsed:.1f}",
                "—" if official is None else f"{official:.1f}",
            ]))
        rows.append([bench] + cells)
    return _table(["Benchmark"] + [f"`{m}` unparsed / lmms-eval official" for m in models], rows)


def _bold_if_best(text: str, values: dict[str, Any], model: str) -> str:
    present = [v for v in values.values() if v is not None]
    if len(present) > 1 and values[model] == max(present) and present.count(max(present)) == 1:
        return f"**{text}**"
    return text


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)
