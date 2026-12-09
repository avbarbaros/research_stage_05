"""Benchmark-specific scoring logic.

Adapted from Stage 4 common/scoring_logic.py with extensions for
Stage 5 perception benchmarks.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer(response: str, question_type: str = "multiple_choice") -> str:
    """Extract the final answer from a model response."""
    text = response.strip()

    # Try structured formats first
    for pattern in [
        r"<CONCLUSION>\s*(.*?)\s*</CONCLUSION>",
        r"\\boxed\{(.*?)\}",
        r"[Tt]he answer is[:\s]*([A-Z]|\d+\.?\d*)",
        r"[Aa]nswer[:\s]*([A-Z]|\d+\.?\d*)",
    ]:
        m = re.search(pattern, text, re.DOTALL)
        if m:
            return m.group(1).strip()

    if question_type == "multiple_choice":
        # Look for a standalone letter A-H
        m = re.search(r"\b([A-H])\b", text)
        if m:
            return m.group(1)

    # Fallback: last line
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines[-1] if lines else text


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def extract_choice_letter(response: str) -> str:
    """Option letter (A–H) from a response, or "" if none is found.

    Looks inside <CONCLUSION> first (LLaVA-CoT format), else the whole text.
    Tries, in order: a leading letter ("B", "(B) Closed", "B. Closed"),
    "answer is B", a parenthesised "(B)", then any standalone capital A–H.
    """
    m = re.search(r"<CONCLUSION>\s*(.*?)\s*(?:</CONCLUSION>|$)", response, re.DOTALL)
    text = (m.group(1) if m else response).strip()
    for pattern in (
        r"^\(?([A-H])\)?(?=[\s.:,)]|$)",
        r"[Aa]nswer(?: is)?[:\s]*\(?([A-H])\)?(?=[\s.:,)]|$)",
        r"\(([A-H])\)",
        r"\b([A-H])\b",
    ):
        hit = re.search(pattern, text)
        if hit:
            return hit.group(1)
    return ""


def score_multiple_choice(predicted: str, ground_truth: str) -> bool:
    """Score a multiple-choice answer (letter comparison; gt may be "A" or "(A)")."""
    gt = re.search(r"[A-H]", ground_truth.upper())
    pred = extract_choice_letter(predicted)
    return bool(gt and pred) and pred == gt.group(0)


def score_free_form(predicted: str, ground_truth: str, tolerance: float = 0.01) -> bool:
    """Score a free-form numeric or text answer."""
    pred = extract_answer(predicted, "free_form").strip()
    gt = ground_truth.strip()

    # Exact string match
    if pred.lower() == gt.lower():
        return True

    # Numeric comparison with tolerance
    try:
        pred_num = _parse_number(pred)
        gt_num = _parse_number(gt)
        if gt_num == 0:
            return abs(pred_num) < tolerance
        return abs(pred_num - gt_num) / abs(gt_num) <= tolerance
    except (ValueError, ZeroDivisionError):
        pass

    # Substring containment (lenient)
    return gt.lower() in pred.lower()


def _parse_number(s: str) -> float:
    """Parse a number from string, handling common formats."""
    s = s.strip().rstrip(".").replace(",", "").replace("%", "")
    s = re.sub(r"\\?frac\{(\d+)\}\{(\d+)\}", lambda m: str(int(m.group(1)) / int(m.group(2))), s)
    return float(s)


def score_item(
    predicted: str,
    ground_truth: str,
    question_type: str = "multiple_choice",
    tolerance: float = 0.01,
) -> bool:
    """Score a single item based on question type."""
    if question_type in ("multiple_choice", "multi_choice", "mc"):
        return score_multiple_choice(predicted, ground_truth)
    else:
        return score_free_form(predicted, ground_truth, tolerance)


def score_yes_no(predicted: str, ground_truth: str) -> bool:
    """Score yes/no questions (e.g., POPE)."""
    pred = predicted.strip().lower()
    gt = ground_truth.strip().lower()
    for word in ("yes", "no"):
        if word in pred and word == gt:
            return True
    return False


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

def compute_accuracy(
    predictions: list[dict[str, Any]],
    key_pred: str = "response",
    key_gt: str = "answer",
    key_type: str = "question_type",
) -> dict[str, Any]:
    """Compute accuracy over a list of prediction dicts.

    Returns dict with overall accuracy, count, and per-category breakdown.
    """
    correct = 0
    total = 0
    per_category: dict[str, dict[str, int]] = {}

    for item in predictions:
        pred = item.get(key_pred, "")
        gt = item.get(key_gt, "")
        qtype = item.get(key_type, "multiple_choice")
        category = item.get("category", "overall")

        is_correct = score_item(pred, gt, qtype)
        correct += int(is_correct)
        total += 1

        cat = per_category.setdefault(category, {"correct": 0, "total": 0})
        cat["correct"] += int(is_correct)
        cat["total"] += 1

        item["is_correct"] = is_correct

    from common.stats import wilson_ci
    acc, lo, hi = wilson_ci(correct, total)

    result = {
        "accuracy": round(acc * 100, 2),
        "ci_lower": round(lo * 100, 2),
        "ci_upper": round(hi * 100, 2),
        "correct": correct,
        "total": total,
        "per_category": {},
    }

    for cat, counts in per_category.items():
        cat_acc, cat_lo, cat_hi = wilson_ci(counts["correct"], counts["total"])
        result["per_category"][cat] = {
            "accuracy": round(cat_acc * 100, 2),
            "correct": counts["correct"],
            "total": counts["total"],
        }

    return result
