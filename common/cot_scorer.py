"""Chain-of-thought quality scorer for E5.5.

Implements the MME-CoT-inspired scoring protocol:
  - No-op reflection rate
  - Chain length vs accuracy correlation
  - Answer-reasoning consistency
  - Chain efficiency
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class ChainAnalysis:
    """Analysis of a single reasoning chain."""
    item_id: str
    total_steps: int
    reflection_steps: int  # steps containing "wait", "actually", "let me reconsider"
    noop_reflections: int  # reflections that don't change the intermediate answer
    chain_length_tokens: int  # approximate token count
    is_correct: bool
    final_answer: str
    step_texts: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Chain parsing
# ---------------------------------------------------------------------------

REFLECTION_PATTERNS = [
    r"\bwait\b",
    r"\bactually\b",
    r"\blet me reconsider\b",
    r"\bno,?\s+that'?s?\s+(wrong|incorrect|not right)\b",
    r"\bI made (a|an) (mistake|error)\b",
    r"\bhowever,?\s+I\b",
    r"\bon second thought\b",
    r"\bcorrection\b",
    r"\bre-examining\b",
    r"\blooking (again|more carefully)\b",
]


def parse_chain(response: str) -> list[str]:
    """Parse a reasoning chain into individual steps."""
    # Try numbered steps first (1. ... 2. ... or Step 1: ...)
    numbered = re.split(r"\n\s*(?:\d+[\.\)]\s+|Step\s+\d+[:\s])", response)
    if len(numbered) > 2:
        return [s.strip() for s in numbered if s.strip()]

    # Try tag-based (<think>...</think>, <REASONING>...</REASONING>)
    tagged = re.findall(r"<(?:think|REASONING|step)>(.*?)</(?:think|REASONING|step)>", response, re.DOTALL)
    if tagged:
        # Further split by paragraphs within tags
        steps = []
        for t in tagged:
            paras = [p.strip() for p in t.split("\n\n") if p.strip()]
            steps.extend(paras)
        return steps

    # Fall back to paragraph splitting
    paragraphs = [p.strip() for p in response.split("\n\n") if p.strip()]
    if len(paragraphs) > 1:
        return paragraphs

    # Last resort: sentence splitting for long responses
    sentences = re.split(r"(?<=[.!?])\s+", response)
    if len(sentences) > 3:
        # Group into chunks of 2-3 sentences
        chunks = []
        for i in range(0, len(sentences), 2):
            chunk = " ".join(sentences[i:i + 2])
            if chunk.strip():
                chunks.append(chunk.strip())
        return chunks

    return [response.strip()] if response.strip() else []


def is_reflection(step: str) -> bool:
    """Check if a step contains a reflection/self-correction."""
    text = step.lower()
    return any(re.search(p, text) for p in REFLECTION_PATTERNS)


def is_noop_reflection(step: str, prev_step: str | None, next_step: str | None) -> bool:
    """Check if a reflection step doesn't change the intermediate conclusion.

    A no-op reflection is one where the conclusion before and after
    the reflection is essentially the same.
    """
    if not is_reflection(step):
        return False

    # Extract any answers/numbers mentioned before and after
    def extract_conclusions(text: str) -> set[str]:
        numbers = set(re.findall(r"\b\d+\.?\d*\b", text))
        letters = set(re.findall(r"\b[A-H]\b", text))
        return numbers | letters

    if prev_step and next_step:
        before = extract_conclusions(prev_step)
        after = extract_conclusions(next_step)
        # If the conclusion set is unchanged, it's a no-op
        if before and after and before == after:
            return True

    return False


# ---------------------------------------------------------------------------
# Chain analysis
# ---------------------------------------------------------------------------

def analyze_chain(
    item_id: str,
    response: str,
    is_correct: bool,
    final_answer: str = "",
) -> ChainAnalysis:
    """Analyze a single reasoning chain."""
    steps = parse_chain(response)
    n_steps = len(steps)

    n_reflections = 0
    n_noop = 0

    for i, step in enumerate(steps):
        if is_reflection(step):
            n_reflections += 1
            prev = steps[i - 1] if i > 0 else None
            nxt = steps[i + 1] if i < len(steps) - 1 else None
            if is_noop_reflection(step, prev, nxt):
                n_noop += 1

    # Approximate token count (words / 0.75)
    token_count = int(len(response.split()) / 0.75)

    return ChainAnalysis(
        item_id=item_id,
        total_steps=n_steps,
        reflection_steps=n_reflections,
        noop_reflections=n_noop,
        chain_length_tokens=token_count,
        is_correct=is_correct,
        final_answer=final_answer,
        step_texts=steps,
    )


def compute_chain_metrics(analyses: list[ChainAnalysis]) -> dict[str, Any]:
    """Compute aggregate chain quality metrics."""
    if not analyses:
        return {}

    total_reflections = sum(a.reflection_steps for a in analyses)
    total_noop = sum(a.noop_reflections for a in analyses)
    total_steps = sum(a.total_steps for a in analyses)
    lengths = [a.chain_length_tokens for a in analyses]
    correct = [a.is_correct for a in analyses]

    # No-op reflection rate
    noop_rate = total_noop / total_reflections if total_reflections > 0 else 0.0

    # Chain efficiency: productive steps / total steps
    productive = total_steps - total_noop
    efficiency = productive / total_steps if total_steps > 0 else 1.0

    # Chain length vs accuracy correlation (Spearman)
    from scipy.stats import spearmanr
    if len(set(lengths)) > 1 and len(set(correct)) > 1:
        corr, p_value = spearmanr(lengths, correct)
    else:
        corr, p_value = 0.0, 1.0

    # Length-bucketed accuracy
    length_buckets = _compute_length_buckets(analyses)

    metrics = {
        "total_chains": len(analyses),
        "total_steps": total_steps,
        "total_reflections": total_reflections,
        "total_noop_reflections": total_noop,
        "noop_reflection_rate": round(noop_rate * 100, 1),
        "chain_efficiency": round(efficiency * 100, 1),
        "mean_chain_length_tokens": round(np.mean(lengths), 1),
        "median_chain_length_tokens": round(np.median(lengths), 1),
        "length_accuracy_correlation": round(corr, 3),
        "length_accuracy_p_value": round(p_value, 4),
        "accuracy": round(sum(correct) / len(correct) * 100, 1),
        "length_buckets": length_buckets,
    }

    return metrics


def _compute_length_buckets(
    analyses: list[ChainAnalysis],
    n_buckets: int = 5,
) -> list[dict[str, Any]]:
    """Compute accuracy by chain length bucket."""
    lengths = np.array([a.chain_length_tokens for a in analyses])
    correct = np.array([a.is_correct for a in analyses])

    if len(lengths) == 0:
        return []

    # Create quantile-based buckets
    percentiles = np.linspace(0, 100, n_buckets + 1)
    boundaries = np.percentile(lengths, percentiles)

    buckets = []
    for i in range(n_buckets):
        lo, hi = boundaries[i], boundaries[i + 1]
        if i == n_buckets - 1:
            mask = (lengths >= lo) & (lengths <= hi)
        else:
            mask = (lengths >= lo) & (lengths < hi)

        n = mask.sum()
        if n > 0:
            acc = correct[mask].mean()
            buckets.append({
                "range": f"{int(lo)}-{int(hi)}",
                "n": int(n),
                "accuracy": round(acc * 100, 1),
                "mean_length": round(lengths[mask].mean(), 0),
            })

    return buckets
