"""Dataset loading for Stage 5 benchmarks.

Loads benchmark items from HuggingFace datasets for custom evaluation
(Path B fallback when VLMEvalKit is not available, and for E5.2–E5.5).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class BenchmarkItem:
    """A single benchmark question."""
    id: str
    question: str
    image: Any  # PIL Image or path
    answer: str  # ground truth
    options: list[str] = field(default_factory=list)  # for multiple choice
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# HuggingFace dataset loaders
# ---------------------------------------------------------------------------

def load_mmmu(split: str = "validation", max_items: int | None = None) -> list[BenchmarkItem]:
    """Load MMMU benchmark from HuggingFace."""
    from datasets import load_dataset

    items = []
    # MMMU has multiple subjects; load all
    ds = load_dataset("MMMU/MMMU", split=split)

    for i, row in enumerate(ds):
        if max_items and i >= max_items:
            break

        # Extract image (MMMU can have multiple images)
        image = row.get("image_1") or row.get("image")

        # Extract options
        options = []
        for key in ["A", "B", "C", "D", "E", "F", "G", "H"]:
            if row.get(key):
                options.append(row[key])

        items.append(BenchmarkItem(
            id=row.get("id", str(i)),
            question=row["question"],
            image=image,
            answer=row["answer"],
            options=options,
            metadata={
                "subject": row.get("subject", ""),
                "subfield": row.get("subfield", ""),
                "question_type": row.get("question_type", ""),
            },
        ))

    log.info("Loaded %d MMMU items (split=%s)", len(items), split)
    return items


def load_mathvista(split: str = "testmini", max_items: int | None = None) -> list[BenchmarkItem]:
    """Load MathVista benchmark from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset("AI4Math/MathVista", split=split)
    items = []

    for i, row in enumerate(ds):
        if max_items and i >= max_items:
            break

        options = row.get("choices", []) or []
        if isinstance(options, str):
            import json
            try:
                options = json.loads(options)
            except json.JSONDecodeError:
                options = []

        items.append(BenchmarkItem(
            id=row.get("pid", str(i)),
            question=row["question"],
            image=row.get("decoded_image") or row.get("image"),
            answer=str(row["answer"]),
            options=options,
            metadata={
                "question_type": row.get("question_type", ""),
                "task": row.get("metadata", {}).get("task", "") if isinstance(row.get("metadata"), dict) else "",
                "category": row.get("metadata", {}).get("category", "") if isinstance(row.get("metadata"), dict) else "",
                "source": row.get("metadata", {}).get("source", "") if isinstance(row.get("metadata"), dict) else "",
            },
        ))

    log.info("Loaded %d MathVista items (split=%s)", len(items), split)
    return items


def load_blink(split: str = "val", max_items: int | None = None) -> list[BenchmarkItem]:
    """Load BLINK benchmark from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset("BLINK-Benchmark/BLINK", split=split)
    items = []

    for i, row in enumerate(ds):
        if max_items and i >= max_items:
            break

        options = row.get("choices", []) or []
        if isinstance(options, str):
            import json
            try:
                options = json.loads(options)
            except json.JSONDecodeError:
                options = []

        items.append(BenchmarkItem(
            id=row.get("id", str(i)),
            question=row.get("question", ""),
            image=row.get("image"),
            answer=str(row.get("answer", "")),
            options=options,
            metadata={
                "category": row.get("category", ""),
                "sub_category": row.get("sub_category", ""),
            },
        ))

    log.info("Loaded %d BLINK items (split=%s)", len(items), split)
    return items


def load_mmvp(max_items: int | None = None) -> list[BenchmarkItem]:
    """Load MMVP benchmark from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset("MMVP/MMVP", split="test")
    items = []

    for i, row in enumerate(ds):
        if max_items and i >= max_items:
            break

        items.append(BenchmarkItem(
            id=str(row.get("id", i)),
            question=row.get("question", ""),
            image=row.get("image"),
            answer=str(row.get("answer", "")),
            options=row.get("choices", []) or [],
            metadata={"category": row.get("category", "")},
        ))

    log.info("Loaded %d MMVP items", len(items))
    return items


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

LOADERS = {
    "MMMU": load_mmmu,
    "MathVista": load_mathvista,
    "BLINK": load_blink,
    "MMVP": load_mmvp,
}


def load_benchmark(name: str, **kwargs) -> list[BenchmarkItem]:
    """Load a benchmark by name. Raises KeyError if unknown."""
    if name not in LOADERS:
        raise KeyError(
            f"Unknown benchmark: {name!r}. "
            f"Available: {sorted(LOADERS.keys())}. "
            f"For other benchmarks, use VLMEvalKit (Path A)."
        )
    return LOADERS[name](**kwargs)
