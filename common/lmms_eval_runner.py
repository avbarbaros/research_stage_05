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
    ):
        self.venv = Path(venv)
        self.work_dir = Path(work_dir)
        self.model_type = model_type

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

        try:
            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=7200,
            )
            combined = result.stdout + result.stderr
            if result.returncode != 0 or "Error during evaluation" in combined:
                log.error(
                    "lmms-eval failed (rc=%d):\nSTDOUT:\n%s\nSTDERR:\n%s",
                    result.returncode,
                    result.stdout[-3000:],
                    result.stderr[-3000:],
                )
                raise RuntimeError(
                    f"lmms-eval exited with code {result.returncode}"
                    if result.returncode != 0
                    else "lmms-eval reported an error (see log above)"
                )
            log.info("lmms-eval completed successfully")
        except subprocess.TimeoutExpired:
            log.error("lmms-eval timed out after 2 hours")
            raise

        return self._parse_results(output_dir, benchmarks)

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
