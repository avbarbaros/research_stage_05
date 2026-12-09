"""lmms-eval subprocess wrapper.

Runs lmms-eval in an isolated venv via subprocess, parses result JSON.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class LmmsEvalRunner:
    """Run lmms-eval benchmarks on a merged model checkpoint."""

    def __init__(
        self,
        venv: str,
        work_dir: str,
        model_type: str = "qwen2_5_vl",
        timeout: int | None = None,
        include_path: str | None = None,
        task_map: dict[str, str] | None = None,
    ):
        self.venv = Path(venv)
        self.work_dir = Path(work_dir)
        self.model_type = model_type
        self.timeout = timeout
        self.include_path = include_path
        # Benchmark → lmms-eval task/group name; default is the lowercased benchmark
        self.task_map = {k.lower(): v for k, v in (task_map or {}).items()}

    def task_for(self, benchmark: str) -> str:
        return self.task_map.get(benchmark.lower(), benchmark.lower())

    def task_files(self, benchmark: str, samples: dict[str, Path]) -> dict[str, Path]:
        """Sample logs belonging to benchmark: its task and {task}_* sub-tasks, minus any
        sub-task mapped to a benchmark of its own (mathverse_nojudge_text_only belongs
        to MathVerse_TextOnly, not to MathVerse)."""
        bm = self.task_for(benchmark)
        own = [v for v in self.task_map.values() if v != bm and v.startswith(bm + "_")]
        return {t: p for t, p in samples.items()
                if (t == bm or t.startswith(bm + "_"))
                and not any(t == v or t.startswith(v + "_") for v in own)}

    @property
    def python(self) -> str:
        return str(self.venv / "bin" / "python")

    @property
    def available(self) -> bool:
        return self.venv.exists() and Path(self.python).exists()

    def run(
        self,
        model_path: str,
        benchmarks: list[str],
        model_label: str = "custom",
        batch_size: int = 1,
        extra_model_args: dict[str, str] | None = None,
        gen_kwargs: dict[str, Any] | None = None,
        limit: int | None = None,
        subtasks: list[str] | None = None,
    ) -> dict[str, dict]:
        """subtasks restricts each benchmark to {task}_{subtask} (e.g. MathVerse
        text_lite → mathverse_nojudge_text_lite), for splitting long runs."""
        if not self.available:
            raise RuntimeError(
                f"lmms-eval not available. Expected venv at {self.venv}. "
                f"Run scripts/setup_harness.sh first."
            )

        output_dir = self.work_dir.resolve() / model_label
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build --model_args
        # Local checkpoints need an absolute path; HF Hub IDs pass through as-is
        local = Path(model_path)
        model_args = {"pretrained": str(local.resolve()) if local.exists() else model_path}
        if extra_model_args:
            model_args.update(extra_model_args)
        model_args_str = ",".join(f"{k}={v}" for k, v in model_args.items())

        tasks = []
        for bm in benchmarks:
            task = self.task_for(bm)
            tasks += [f"{task}_{st}" for st in subtasks] if subtasks else [task]
        tasks_str = ",".join(tasks)

        cmd = [
            self.python, "-m", "lmms_eval",
            "--model", self.model_type,
            "--model_args", model_args_str,
            "--tasks", tasks_str,
            "--batch_size", str(batch_size),
            "--output_path", str(output_dir),
            "--log_samples",
        ]

        if self.include_path:
            cmd.extend(["--include_path", str(Path(self.include_path).resolve())])
        if gen_kwargs:
            gk_str = ",".join(f"{k}={v}" for k, v in gen_kwargs.items())
            cmd.extend(["--gen_kwargs", gk_str])
        if limit:
            cmd.extend(["--limit", str(limit)])  # per task: BLINK's 14 sub-tasks each get `limit`

        log.info("Running lmms-eval: %s", " ".join(cmd))

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
        env["PYTHONUNBUFFERED"] = "1"

        log_path = output_dir / "lmms_eval.log"
        log.info("Streaming lmms-eval output (also saved to %s)", log_path)

        returncode, tail = self._run_streaming(cmd, env, log_path, self.timeout)

        if returncode is None:
            raise RuntimeError(f"lmms-eval timed out after {self.timeout}s (see {log_path})")
        # lmms-eval catches its own exceptions and can still exit 0
        if returncode != 0 or "Error during evaluation" in tail:
            raise RuntimeError(f"lmms-eval failed (rc={returncode}); full output in {log_path}")
        log.info("lmms-eval completed successfully")

        return self._parse_results(output_dir, benchmarks)

    @staticmethod
    def _run_streaming(
        cmd: list[str], env: dict, log_path: Path, timeout: int | None,
    ) -> tuple[int | None, str]:
        """Run cmd, echoing raw output live (keeps tqdm's \\r redraws) and to log_path.

        Returns (returncode or None on timeout, last ~20k chars of output).
        A falsy timeout means no limit.
        """
        import sys
        import threading

        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        timed_out = threading.Event()

        def kill():
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout, kill) if timeout else None
        if timer:
            timer.start()
        tail = ""
        try:
            with open(log_path, "wb") as logf:
                while chunk := proc.stdout.read1(4096):
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.flush()
                    logf.write(chunk)
                    tail = (tail + chunk.decode("utf-8", errors="replace"))[-20000:]
            proc.wait()
        finally:
            if timer:
                timer.cancel()

        return (None if timed_out.is_set() else proc.returncode), tail

    def parse_existing(self, model_label: str, benchmarks: list[str]) -> dict[str, dict]:
        """Score outputs already on disk for model_label without running lmms-eval."""
        return self._parse_results(self.work_dir.resolve() / model_label, benchmarks)

    def _parse_results(
        self, output_dir: Path, benchmarks: list[str],
    ) -> dict[str, dict]:
        """Re-score each benchmark from lmms-eval's per-sample logs.

        lmms-eval's own parsers expect a bare letter, but LLaVA-CoT-trained models
        answer inside <CONCLUSION> tags, which those parsers miss. Its reported
        numbers are kept under "lmms_eval_official" for reference.
        """
        official = self._latest_official(output_dir)
        samples = self._latest_samples(output_dir)

        results = {}
        for benchmark in benchmarks:
            bm = self.task_for(benchmark)
            task_files = self.task_files(benchmark, samples)
            if not task_files:
                log.warning("  %s: no sample logs found in %s", benchmark, output_dir)
                continue

            if bm.startswith("mathverse"):
                scores = self._rescore_mathverse(task_files)
            else:
                scores = self._rescore(task_files, pairs=(bm == "mmvp"))
            off = official.get(bm)
            if off:
                scores["lmms_eval_official"] = self._extract_scores(off)
            else:  # no group entry (e.g. run with --subtasks): mean of the sub-task scores
                subs = [self._extract_scores(official[t])["Overall"] for t in task_files
                        if t in official and official[t]]
                if subs:
                    scores["lmms_eval_official"] = {"Overall": round(sum(subs) / len(subs), 2)}
            results[benchmark] = scores
            log.info("  %s: %.1f%% (%d/%d, unparsed %.1f%%)%s", benchmark, scores["Overall"],
                     scores["correct"], scores["total"], scores["unparsed_rate"],
                     f", pair acc {scores['pair_accuracy']:.1f}%" if "pair_accuracy" in scores else "")

        return results

    def preview(self, model_label: str, benchmarks: list[str], n: int = 2) -> None:
        """Log a few responses with extracted vs target letters, plus the generation
        settings lmms-eval actually applied, for eyeballing a smoke run."""
        from common.scoring_logic import extract_choice_letter

        output_dir = self.work_dir.resolve() / model_label
        samples = self._latest_samples(output_dir)
        for benchmark in benchmarks:
            tasks = sorted(self.task_files(benchmark, samples))
            shown = 0
            for task in tasks:
                with open(samples[task]) as f:
                    for line in f:
                        if shown >= n:
                            break
                        s = json.loads(line)
                        resp = s["filtered_resps"]
                        resp = resp[0] if isinstance(resp, list) else resp
                        mv = s.get("mathverse_rule_acc")
                        if isinstance(mv, dict):
                            pred, target = mv["pred"] or "∅", str(mv["answer"])
                            ok = mv["correct"]
                        else:
                            pred = extract_choice_letter(resp) or "∅"
                            target = re.sub(r"[^A-H]", "", str(s["target"]).upper())[:1]
                            ok = pred == target
                        pred = pred if len(pred) <= 60 else pred[:60] + "…"
                        tail = resp.strip().replace("\n", " ")
                        tail = tail if len(tail) <= 160 else "…" + tail[-160:]
                        log.info("  [%s %s #%s] extracted=%s target=%s %s | %s", model_label, task,
                                 s["doc_id"], pred, target, "✓" if ok else "✗", tail)
                        shown += 1
                if shown >= n:
                    break

        for path in sorted(output_dir.rglob("*_results.json"), key=lambda p: p.name)[-1:]:
            configs = json.loads(path.read_text()).get("configs", {})
            seen = {}
            for task, c in configs.items():
                gk = json.dumps(c.get("generation_kwargs", {}), sort_keys=True)
                seen.setdefault(gk, []).append(task)
            for gk, tasks in seen.items():
                label = tasks[0] if len(tasks) == 1 else f"{tasks[0]} (+{len(tasks) - 1} more)"
                log.info("  [%s] generation_kwargs for %s: %s", model_label, label, gk)

    @staticmethod
    def _latest_official(output_dir: Path) -> dict[str, dict]:
        files = sorted(output_dir.rglob("*_results.json"), key=lambda p: p.name)
        merged: dict[str, dict] = {}
        for path in files:  # later runs overwrite earlier ones per task
            with open(path) as f:
                merged.update(json.load(f).get("results", {}))
        return merged

    @staticmethod
    def _latest_samples(output_dir: Path) -> dict[str, Path]:
        """Map task name → newest {datetime}_samples_{task}.jsonl."""
        latest: dict[str, Path] = {}
        for path in sorted(output_dir.rglob("*_samples_*.jsonl"), key=lambda p: p.name):
            task = path.stem.split("_samples_", 1)[1]
            latest[task] = path
        return latest

    @staticmethod
    def _rescore(task_files: dict[str, Path], pairs: bool) -> dict[str, Any]:
        from common.scoring_logic import extract_choice_letter
        from common.stats import wilson_ci

        correct = total = unparsed = 0
        per_category: dict[str, dict[str, int]] = {}
        pair_hits: dict[int, list[bool]] = {}
        items: dict[str, bool] = {}

        for task, path in sorted(task_files.items()):
            with open(path) as f:
                for line in f:
                    s = json.loads(line)
                    resp = s["filtered_resps"]
                    resp = resp[0] if isinstance(resp, list) else resp
                    gt = re.search(r"[A-H]", str(s["target"]).upper())
                    pred = extract_choice_letter(resp)
                    ok = bool(gt and pred == gt.group(0))

                    items[f"{task}:{s['doc_id']}"] = ok
                    correct += ok
                    total += 1
                    unparsed += not pred
                    cat = per_category.setdefault(task, {"correct": 0, "total": 0})
                    cat["correct"] += ok
                    cat["total"] += 1
                    if pairs:  # MMVP: consecutive docs (0,1), (2,3), ... share an image pair
                        pair_hits.setdefault(s["doc_id"] // 2, []).append(ok)

        acc, lo, hi = wilson_ci(correct, total)
        scores: dict[str, Any] = {
            "Overall": round(acc * 100, 2),
            "ci_lower": round(lo * 100, 2),
            "ci_upper": round(hi * 100, 2),
            "correct": correct,
            "total": total,
            "unparsed_rate": round(100 * unparsed / total, 2) if total else 0.0,
            "_items": items,  # per-item correctness; E5.1 moves this out of results.json
        }
        if len(per_category) > 1:
            scores["per_category"] = {
                t: {"accuracy": round(100 * c["correct"] / c["total"], 2), **c}
                for t, c in per_category.items()
            }
        if pairs:
            full = [v for v in pair_hits.values() if len(v) == 2]
            scores["pair_accuracy"] = round(100 * sum(all(v) for v in full) / len(full), 2) if full else 0.0
        return scores

    @staticmethod
    def _mathverse_rows(task_files: dict[str, Path]):
        """Yield (task, sample, stored details, response, re-scored dict) per MathVerse item.

        Re-scores with the current common/mathverse_scoring.py from the fields the
        task stored, so scorer fixes apply without re-running inference.
        """
        from common.mathverse_scoring import score_response

        for task in sorted(task_files, key=_mathverse_order):
            with open(task_files[task]) as f:
                for line in f:
                    s = json.loads(line)
                    mv = s.get("mathverse_rule_acc")
                    if not isinstance(mv, dict):
                        raise ValueError(f"{task_files[task]} lacks mathverse_rule_acc details — "
                                         "was it produced by the stock (GPT-judged) task?")
                    resp = s["filtered_resps"]
                    resp = resp[0] if isinstance(resp, list) else resp
                    scored = score_response(resp, mv["answer"], mv["question_type"], mv.get("choices"))
                    yield task, s, mv, resp, scored

    @classmethod
    def _rescore_mathverse(cls, task_files: dict[str, Path]) -> dict[str, Any]:
        from common.stats import wilson_ci

        correct = total = unparsed = 0
        groups: dict[str, dict[str, dict[str, int]]] = {
            "per_category": {}, "per_question_type": {}, "per_subfield": {}, "per_source": {}}
        items: dict[str, bool] = {}
        item_source: dict[str, str] = {}
        for task, s, mv, _resp, scored in cls._mathverse_rows(task_files):
            ok = scored["correct"]
            # Keyed by problem so versions can be paired (Text Dominant vs Text Only)
            key = f"{task}:{mv.get('problem_index', s['doc_id'])}"
            items[key] = ok
            item_source[key] = mv.get("source") or "unknown"  # logs before 'source' was stored
            correct += ok
            total += 1
            unparsed += not scored["parsed"]
            for key, name in (("per_category", task), ("per_question_type", mv["question_type"]),
                              ("per_subfield", mv.get("subfield") or "unknown"),
                              ("per_source", mv.get("source") or "unknown")):
                g = groups[key].setdefault(name, {"correct": 0, "total": 0})
                g["correct"] += ok
                g["total"] += 1

        acc, lo, hi = wilson_ci(correct, total)
        scores: dict[str, Any] = {
            "Overall": round(acc * 100, 2),
            "ci_lower": round(lo * 100, 2),
            "ci_upper": round(hi * 100, 2),
            "correct": correct,
            "total": total,
            "unparsed_rate": round(100 * unparsed / total, 2) if total else 0.0,
            "_items": items,
            "_item_source": item_source,  # E5.1 moves this to per_model/*.json "item_meta"
        }
        for key, g in groups.items():
            if key != "per_category" or len(g) > 1:
                scores[key] = {n: {"accuracy": round(100 * c["correct"] / c["total"], 2), **c}
                               for n, c in g.items()}
        return scores

    def write_mathverse_audit(self, model_label: str, benchmark: str, out_path: Path) -> Path | None:
        """CSV of every MathVerse item (gt, extracted answer, verdict, response tail) for a
        manual check of the rule-based scorer."""
        import csv

        samples = self._latest_samples(self.work_dir.resolve() / model_label)
        task_files = self.task_files(benchmark, samples)
        if not task_files:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["task", "doc_id", "sample_index", "question_type", "source", "subfield",
                        "answer", "extracted", "parsed", "correct", "response_tail"])
            for task, s, mv, resp, scored in self._mathverse_rows(task_files):
                w.writerow([task, s["doc_id"], mv.get("sample_index"), mv["question_type"],
                            mv.get("source", ""), mv.get("subfield", ""), mv["answer"], scored["pred"],
                            int(scored["parsed"]), int(scored["correct"]),
                            resp.strip()[-300:]])
        return out_path

    def _extract_scores(self, task_data: dict) -> dict[str, Any]:
        scores = {}
        for key, value in task_data.items():
            if key.endswith(",none"):
                clean_key = key.replace(",none", "")
            elif key.endswith("_stderr,none"):
                continue
            else:
                clean_key = key

            if isinstance(value, (int, float)):
                scores[clean_key] = round(value * 100, 2) if value <= 1.0 else round(value, 2)

        # Set Overall from the most likely primary metric
        for candidate in ("acc", "exact_match", "accuracy", "score"):
            if candidate in scores:
                scores["Overall"] = scores[candidate]
                break

        if "Overall" not in scores and scores:
            scores["Overall"] = next(iter(scores.values()))

        return scores


# Paper order of the MathVerse problem versions
_MATHVERSE_VERSIONS = ("text_dominant", "text_lite", "text_only",
                       "vision_intensive", "vision_dominant", "vision_only")


def _mathverse_order(task: str) -> tuple[int, str]:
    for i, v in enumerate(_MATHVERSE_VERSIONS):
        if task.endswith(v):
            return i, task
    return len(_MATHVERSE_VERSIONS), task
