"""lmms-eval subprocess wrapper.

Runs lmms-eval in an isolated venv via subprocess, parses result JSON.
"""

from __future__ import annotations

import json
import logging
import os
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
    ):
        self.venv = Path(venv)
        self.work_dir = Path(work_dir)
        self.model_type = model_type
        self.timeout = timeout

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
    ) -> dict[str, dict]:
        if not self.available:
            raise RuntimeError(
                f"lmms-eval not available. Expected venv at {self.venv}. "
                f"Run scripts/setup_harness.sh first."
            )

        output_dir = self.work_dir.resolve() / model_label
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build --model_args
        model_args = {"pretrained": str(Path(model_path).resolve())}
        if extra_model_args:
            model_args.update(extra_model_args)
        model_args_str = ",".join(f"{k}={v}" for k, v in model_args.items())

        # Task names: lmms-eval uses lowercase
        tasks_str = ",".join(bm.lower() for bm in benchmarks)

        cmd = [
            self.python, "-m", "lmms_eval",
            "--model", self.model_type,
            "--model_args", model_args_str,
            "--tasks", tasks_str,
            "--batch_size", str(batch_size),
            "--output_path", str(output_dir),
            "--log_samples",
        ]

        if gen_kwargs:
            gk_str = ",".join(f"{k}={v}" for k, v in gen_kwargs.items())
            cmd.extend(["--gen_kwargs", gk_str])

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

    def _parse_results(
        self, output_dir: Path, benchmarks: list[str],
    ) -> dict[str, dict]:
        results = {}

        # lmms-eval writes {datetime}_results.json inside a model-named subdir
        json_files = sorted(output_dir.rglob("*_results.json"))
        if not json_files:
            log.warning("No results JSON found in %s", output_dir)
            return results

        results_file = json_files[-1]
        log.info("Parsing results from %s", results_file)

        with open(results_file) as f:
            data = json.load(f)

        task_results = data.get("results", {})

        for benchmark in benchmarks:
            bm_lower = benchmark.lower()
            if bm_lower in task_results:
                scores = self._extract_scores(task_results[bm_lower])
                results[benchmark] = scores
                log.info("  %s: %.1f%%", benchmark, scores.get("Overall", 0))
            else:
                # Check for subtask pattern (e.g. blink_val)
                for key, val in task_results.items():
                    if key.startswith(bm_lower):
                        scores = self._extract_scores(val)
                        results[benchmark] = scores
                        log.info("  %s (%s): %.1f%%", benchmark, key, scores.get("Overall", 0))
                        break
                else:
                    log.warning("  %s: no results found", benchmark)

        return results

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
