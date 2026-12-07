"""VLM-as-judge error classifier for E5.2.

Classifies model failures as PERCEPTION, REASONING, or AMBIGUOUS
using a structured prompt evaluated by the same or a different VLM.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class ErrorClassification:
    """Result of classifying a single error."""
    item_id: str
    category: str  # PERCEPTION, REASONING, AMBIGUOUS
    evidence: str
    perception_correct: str  # "true", "false", "unclear"
    raw_response: str


JUDGE_PROMPT = """\
You are analyzing a vision-language model's error on a visual question.
The model answered this question INCORRECTLY. Your task is to determine
whether the error was caused by a failure in visual perception or in reasoning.

QUESTION: {question}
MODEL'S ANSWER: {model_response}
CORRECT ANSWER: {ground_truth}

Analyze whether this is:
- PERCEPTION error: The model misread, misidentified, or failed to notice
  something in the image that was necessary to answer correctly. For example:
  reading a number wrong, missing an object, misidentifying a color or shape,
  failing to read text in the image.
- REASONING error: The model correctly perceived the relevant image content
  but made a logical, mathematical, or inferential mistake. For example:
  applying the wrong formula, making an arithmetic error, drawing an invalid
  conclusion from correctly observed facts.
- AMBIGUOUS: Cannot clearly separate perception from reasoning failure,
  or the response is too short/garbled to analyze.

Respond in EXACTLY this format (no other text):
CATEGORY: [PERCEPTION|REASONING|AMBIGUOUS]
EVIDENCE: [1-2 sentences explaining your classification]
PERCEPTION_CORRECT: [true|false|unclear]"""


def classify_error(
    model,
    processor,
    item: dict,
    generate_fn,
) -> ErrorClassification:
    """Classify a single model error using VLM-as-judge.

    Parameters
    ----------
    item : dict
        Must have: id, question, image, answer (ground truth),
        response (model's wrong answer).
    generate_fn : callable
        Function(model, processor, messages, **kwargs) -> str
    """
    prompt = JUDGE_PROMPT.format(
        question=item["question"],
        model_response=item["response"],
        ground_truth=item["answer"],
    )

    # Build message with original image for the judge to see
    content = []
    if item.get("image") is not None:
        content.append({"type": "image", "image": item["image"]})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]

    raw = generate_fn(model, processor, messages, max_new_tokens=256)

    return _parse_classification(item.get("id", ""), raw)


def _parse_classification(item_id: str, raw: str) -> ErrorClassification:
    """Parse the structured judge response."""
    category = "AMBIGUOUS"
    evidence = ""
    perception_correct = "unclear"

    # Parse CATEGORY
    m = re.search(r"CATEGORY:\s*(PERCEPTION|REASONING|AMBIGUOUS)", raw, re.IGNORECASE)
    if m:
        category = m.group(1).upper()

    # Parse EVIDENCE
    m = re.search(r"EVIDENCE:\s*(.+?)(?:\n|PERCEPTION_CORRECT:|$)", raw, re.DOTALL)
    if m:
        evidence = m.group(1).strip()

    # Parse PERCEPTION_CORRECT
    m = re.search(r"PERCEPTION_CORRECT:\s*(true|false|unclear)", raw, re.IGNORECASE)
    if m:
        perception_correct = m.group(1).lower()

    return ErrorClassification(
        item_id=item_id,
        category=category,
        evidence=evidence,
        perception_correct=perception_correct,
        raw_response=raw,
    )


def classify_batch(
    model,
    processor,
    failed_items: list[dict],
    generate_fn,
    sample_size: int = 300,
    seed: int = 42,
) -> list[ErrorClassification]:
    """Classify a batch of failed items.

    Samples up to *sample_size* items and classifies each.
    """
    import random
    from tqdm import tqdm

    rng = random.Random(seed)
    if len(failed_items) > sample_size:
        sampled = rng.sample(failed_items, sample_size)
        log.info("Sampled %d items from %d failures", sample_size, len(failed_items))
    else:
        sampled = failed_items
        log.info("Using all %d failed items (< sample_size=%d)", len(sampled), sample_size)

    classifications = []
    for item in tqdm(sampled, desc="Classifying errors"):
        try:
            c = classify_error(model, processor, item, generate_fn)
            classifications.append(c)
        except Exception as e:
            log.warning("Error classifying item %s: %s", item.get("id"), e)
            classifications.append(ErrorClassification(
                item_id=item.get("id", ""),
                category="AMBIGUOUS",
                evidence=f"Classification failed: {e}",
                perception_correct="unclear",
                raw_response="",
            ))

    return classifications


def compute_distribution(
    classifications: list[ErrorClassification],
) -> dict[str, Any]:
    """Compute error type distribution from classifications."""
    counts = {"PERCEPTION": 0, "REASONING": 0, "AMBIGUOUS": 0}
    for c in classifications:
        counts[c.category] = counts.get(c.category, 0) + 1

    total = len(classifications)
    distribution = {
        "counts": counts,
        "total": total,
        "percentages": {k: round(v / total * 100, 1) if total > 0 else 0
                        for k, v in counts.items()},
    }

    log.info("Error distribution: %s", distribution["percentages"])
    return distribution
