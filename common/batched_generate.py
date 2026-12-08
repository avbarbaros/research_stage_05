"""OOM-safe batched generation for VLM inference.

Adapted from Stage 4 common/batched_generate.py with extensions
for text-only mode (E5.3, E5.4) and custom message construction.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import torch
from tqdm import tqdm

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Message constructors
# ---------------------------------------------------------------------------

def image_parts(image) -> list[dict]:
    """Message content parts for a single image, a list of images, or None."""
    if image is None:
        return []
    images = image if isinstance(image, (list, tuple)) else [image]
    return [{"type": "image", "image": img} for img in images if img is not None]


def default_message_fn(item: dict) -> list[dict]:
    """Standard multimodal message: image(s) + question."""
    content = image_parts(item.get("image"))
    content.append({"type": "text", "text": item["question"]})
    return [{"role": "user", "content": content}]


def text_only_message_fn(item: dict) -> list[dict]:
    """Text-only message: question without image (for E5.4 shortcut audit)."""
    return [{"role": "user", "content": [{"type": "text", "text": item["question"]}]}]


def oracle_message_fn(item: dict) -> list[dict]:
    """Oracle perception message: caption replaces image (for E5.3)."""
    caption = item.get("caption", "[No caption available]")
    text = f"[Image description: {caption}]\n\n{item['question']}"
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def cot_message_fn(item: dict, suffix: str = "Let's think step by step.") -> list[dict]:
    """CoT-prompted message (for E5.5)."""
    content = image_parts(item.get("image"))
    content.append({"type": "text", "text": f"{item['question']}\n\n{suffix}"})
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# Batched generation
# ---------------------------------------------------------------------------

def batched_generate(
    model,
    processor,
    items: list[dict],
    output_path: str | Path,
    message_fn: Callable[[dict], list[dict]] = default_message_fn,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    do_sample: bool = False,
    batch_size: int = 1,
    resume: bool = True,
) -> list[dict]:
    """Run inference on a list of items, writing results to JSONL.

    Parameters
    ----------
    items : list[dict]
        Each dict must have at least 'id', 'question'. May have 'image', 'answer'.
    output_path : str | Path
        JSONL file for results. Supports resume from partial runs.
    message_fn : callable
        Converts an item dict to chat messages. See *_message_fn above.
    batch_size : int
        Items per forward pass. Use 1 for safety on 24GB GPU.

    Returns
    -------
    list[dict]
        All results (loaded from JSONL if resumed).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: load already-completed IDs
    done_ids: set[str] = set()
    results: list[dict] = []
    if resume and output_path.exists():
        with open(output_path) as f:
            for line in f:
                r = json.loads(line)
                done_ids.add(r["id"])
                results.append(r)
        log.info("Resuming: %d items already completed", len(done_ids))

    pending = [item for item in items if str(item.get("id", "")) not in done_ids]
    if not pending:
        log.info("All items already completed")
        return results

    log.info("Running inference on %d items (batch_size=%d)", len(pending), batch_size)

    from qwen_vl_utils import process_vision_info

    with open(output_path, "a") as fout:
        for item in tqdm(pending, desc="Generating"):
            item_id = str(item.get("id", ""))
            try:
                messages = message_fn(item)
                response = _generate_single(
                    model, processor, messages, process_vision_info,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                )
                result = {
                    "id": item_id,
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "response": response,
                    "question_type": item.get("question_type", item.get("metadata", {}).get("question_type", "multiple_choice")),
                    "category": item.get("category", item.get("metadata", {}).get("category", "")),
                }
                results.append(result)
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()

            except torch.cuda.OutOfMemoryError:
                log.warning("OOM on item %s — skipping", item_id)
                gc.collect()
                torch.cuda.empty_cache()
                result = {
                    "id": item_id,
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "response": "[OOM]",
                    "error": "CUDA OOM",
                }
                results.append(result)
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()

            except Exception as e:
                log.warning("Error on item %s: %s", item_id, e)
                result = {
                    "id": item_id,
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "response": "",
                    "error": str(e),
                }
                results.append(result)
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()

    log.info("Inference complete: %d total results", len(results))
    return results


def _generate_single(
    model, processor, messages, process_vision_info,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    do_sample: bool = False,
) -> str:
    """Generate a single response."""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs or None,
        videos=video_inputs or None,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            do_sample=do_sample,
        )

    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # Free CUDA tensors
    del inputs, output_ids, generated_ids

    return response.strip()
