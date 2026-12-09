"""lmms-eval hooks for the judge-free MathVerse task.

Mirrors lmms-eval's stock MathVerse doc_to_visual / doc_to_text (format-prompt,
0-shot = doc["query_wo"]) and swaps the GPT judge for common/mathverse_scoring.py.
"""

import ast
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from common.mathverse_scoring import parse_choices, score_response  # noqa: E402


def mathverse_doc_to_visual(doc):
    # Same check as stock: the Text Only split stores image as an empty string
    if str(doc["image"]).strip() == "":
        return []
    return [doc["image"].convert("RGB")]


def mathverse_doc_to_no_visual(doc):
    """Image withheld on purpose (shortcut check); the prompt is unchanged."""
    return []


def mathverse_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return doc["query_wo"]


def mathverse_process_results(doc, results):
    response = results[0] if results else ""
    choices = parse_choices(doc["query_wo"]) if doc["question_type"] == "multi-choice" else {}
    scored = score_response(response, doc["answer"], doc["question_type"], choices)
    meta = doc.get("metadata") or {}
    if isinstance(meta, str):  # Text Only stores metadata as a dict literal string
        try:
            meta = ast.literal_eval(meta)
        except (ValueError, SyntaxError):
            meta = {}
    # Everything needed to re-score offline is kept in the sample log.
    return {"mathverse_rule_acc": {
        "sample_index": doc["sample_index"],
        "problem_index": doc["problem_index"],
        "version": doc["problem_version"],
        "question_type": doc["question_type"],
        "subfield": meta.get("subfield", ""),
        "source": meta.get("source", ""),
        "answer": doc["answer"],
        "choices": choices,
        "pred": scored["pred"],
        "parsed": scored["parsed"],
        "correct": scored["correct"],
    }}


def mathverse_aggregate(results):
    return sum(r["correct"] for r in results) / len(results) if results else 0.0
