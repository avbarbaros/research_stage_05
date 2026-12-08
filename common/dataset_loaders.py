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


MC_INSTRUCTION = "Answer with the option's letter from the given choices directly."

BLINK_SUBTASKS = [
    "Art_Style", "Counting", "Forensic_Detection", "Functional_Correspondence",
    "IQ_Test", "Jigsaw", "Multi-view_Reasoning", "Object_Localization",
    "Relative_Depth", "Relative_Reflectance", "Semantic_Correspondence",
    "Spatial_Relation", "Visual_Correspondence", "Visual_Similarity",
]


def load_blink(
    split: str = "val",
    max_items: int | None = None,
    subtasks: list[str] | None = None,
) -> list[BenchmarkItem]:
    """Load BLINK (all 14 subtask configs). Items may carry up to 4 images.

    The test split has hidden answers, so only "val" is scoreable.
    `max_items` caps items per subtask.
    """
    from datasets import load_dataset

    items = []
    for subtask in subtasks or BLINK_SUBTASKS:
        ds = load_dataset("BLINK-Benchmark/BLINK", subtask, split=split)
        for i, row in enumerate(ds):
            if max_items and i >= max_items:
                break
            images = [row[f"image_{k}"] for k in range(1, 5) if row.get(f"image_{k}") is not None]
            items.append(BenchmarkItem(
                id=row["idx"],
                question=f"{row['prompt']}\n{MC_INSTRUCTION}",
                image=images,
                answer=row["answer"],  # e.g. "(D)"
                options=list(row["choices"]),
                metadata={"category": subtask, "question_type": "multiple_choice"},
            ))

    log.info("Loaded %d BLINK items (split=%s)", len(items), split)
    return items


def load_mmvp(max_items: int | None = None) -> list[BenchmarkItem]:
    """Load MMVP (300 questions = 150 image pairs) from the raw HF repo files.

    The repo is not a structured dataset: questions live in Questions.csv and
    images in "MMVP Images/{Index}.jpg". Options/answers use (a)/(b); they are
    upper-cased so scoring matches the A–H letter extractor.
    """
    import csv
    import re

    from huggingface_hub import snapshot_download
    from PIL import Image

    root = Path(snapshot_download(
        "MMVP/MMVP", repo_type="dataset",
        allow_patterns=["Questions.csv", "MMVP Images/*"],
    ))

    def upper_letters(s: str) -> str:
        return re.sub(r"\(([a-h])\)", lambda m: f"({m.group(1).upper()})", s)

    items = []
    with open(root / "Questions.csv", newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if max_items and i >= max_items:
                break
            idx = int(row["Index"])
            options = upper_letters(row["Options"].strip())
            items.append(BenchmarkItem(
                id=str(idx),
                question=f"{row['Question'].strip()}\nOptions: {options}\n{MC_INSTRUCTION}",
                image=Image.open(root / "MMVP Images" / f"{idx}.jpg").convert("RGB"),
                answer=upper_letters(row["Correct Answer"].strip()),
                options=re.findall(r"\([A-H]\)\s*([^()]+?)\s*(?=\(|$)", options),
                # Consecutive indices (1,2), (3,4), ... form a pair
                metadata={"category": "MMVP", "question_type": "multiple_choice",
                          "pair_id": (idx - 1) // 2},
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
            f"For other benchmarks, use lmms-eval (Path A)."
        )
    return LOADERS[name](**kwargs)
