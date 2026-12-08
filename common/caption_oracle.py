"""Oracle caption generation for E5.3.

Generates detailed text descriptions of images to test whether
a text-only model can answer the question given a perfect description
(oracle perception).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

log = logging.getLogger(__name__)


CAPTION_PROMPT = """\
Describe this image in exhaustive detail for someone who cannot see it.
Include ALL of the following:
- Every piece of text, number, label, axis title, and legend entry (quote exactly)
- Spatial relationships between objects (left/right, above/below, relative sizes)
- Colors, shapes, patterns, and visual features
- For charts/graphs: type of chart, all data values, trends
- For diagrams: all components, connections, annotations
- For mathematical content: all equations, variables, geometric properties

Be precise about quantities and positions. Do not interpret or solve — only describe."""


def generate_captions(
    model,
    processor,
    items: list[dict],
    output_path: str | Path,
    generate_fn: Callable,
    max_caption_tokens: int = 512,
    resume: bool = True,
) -> list[dict]:
    """Generate detailed captions for each item's image.

    Parameters
    ----------
    items : list[dict]
        Each dict must have 'id' and 'image'.
    generate_fn : callable
        Function(model, processor, messages, max_new_tokens) -> str

    Returns
    -------
    list[dict]
        Items augmented with 'caption' field.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    done: dict[str, str] = {}
    if resume and output_path.exists():
        with open(output_path) as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = r["caption"]
        log.info("Resuming: %d captions already generated", len(done))

    results = []
    with open(output_path, "a") as fout:
        for item in tqdm(items, desc="Captioning"):
            item_id = str(item.get("id", ""))

            if item_id in done:
                item["caption"] = done[item_id]
                results.append(item)
                continue

            if item.get("image") is None:
                item["caption"] = "[No image available]"
                results.append(item)
                continue

            from common.batched_generate import image_parts

            messages = [{"role": "user", "content": [
                *image_parts(item["image"]),
                {"type": "text", "text": CAPTION_PROMPT},
            ]}]

            try:
                caption = generate_fn(
                    model, processor, messages,
                    max_new_tokens=max_caption_tokens,
                )
                item["caption"] = caption
            except Exception as e:
                log.warning("Caption failed for %s: %s", item_id, e)
                item["caption"] = f"[Caption generation failed: {e}]"

            record = {"id": item_id, "caption": item["caption"]}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            results.append(item)

    log.info("Captioning complete: %d items", len(results))
    return results
