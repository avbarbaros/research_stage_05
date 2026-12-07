"""VLMEvalKit subprocess wrapper.

Adapted from Stage 0's harness pattern: runs VLMEvalKit in an isolated
venv via subprocess, parses result CSVs.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class VLMEvalKitRunner:
    """Run VLMEvalKit benchmarks on a merged model checkpoint."""

    def __init__(
        self,
        repo_dir: str,
        venv: str,
        work_dir: str,
        model_name: str = "Qwen2_5_VL_7B_Instruct",
    ):
        self.repo_dir = Path(repo_dir)
        self.venv = Path(venv)
        self.work_dir = Path(work_dir)
        self.model_name = model_name

    @property
    def python(self) -> str:
        return str(self.venv / "bin" / "python")

    @property
    def available(self) -> bool:
        """Check if VLMEvalKit venv and repo exist."""
        return (
            self.venv.exists()
            and Path(self.python).exists()
            and self.repo_dir.exists()
        )

    def run(
        self,
        model_path: str,
        benchmarks: list[str],
        model_label: str = "custom",
        extra_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, dict]:
        """Run VLMEvalKit on the given benchmarks.

        Parameters
        ----------
        model_path : str
            Path to merged HF checkpoint directory.
        benchmarks : list[str]
            Benchmark identifiers (e.g. ["BLINK", "MMVP"]).
        model_label : str
            Label used in result filenames.
        extra_kwargs : dict
            Additional kwargs passed to the model (e.g. use_vllm).

        Returns
        -------
        dict[str, dict]
            Mapping from benchmark name to parsed score dict.
        """
        if not self.available:
            raise RuntimeError(
                f"VLMEvalKit not available. Expected venv at {self.venv} "
                f"and repo at {self.repo_dir}. Run scripts/setup_harness.sh first."
            )

        self.work_dir.mkdir(parents=True, exist_ok=True)

        # Build config JSON for VLMEvalKit 0.2+ (--config replaces --data/--model)
        # Resolve to absolute paths since subprocess cwd is the VLMEvalKit repo dir
        model_config = {
            "class": self.model_name,
            "model_path": str(Path(model_path).resolve()),
        }
        if extra_kwargs:
            model_config.update(extra_kwargs)

        data_config = {}
        for bm in benchmarks:
            data_config[bm] = {"class": bm, "dataset": bm}

        config_dict = {
            "model": {model_label: model_config},
            "data": data_config,
        }

        config_file = self.work_dir.resolve() / f"{model_label}_config.json"
        config_file.parent.mkdir(parents=True, exist_ok=True)
        with open(config_file, "w") as f:
            json.dump(config_dict, f, indent=2)

        log.info("VLMEvalKit config: %s", json.dumps(config_dict, indent=2))

        cmd = [
            self.python,
            str(self.repo_dir / "run.py"),
            "--config", str(config_file),
            "--work-dir", str(self.work_dir.resolve() / model_label),
            "--verbose",
        ]

        log.info("Running VLMEvalKit: %s", " ".join(cmd))

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=7200,  # 2 hour timeout per run
            )
            if result.returncode != 0:
                log.error("VLMEvalKit failed (rc=%d):\nSTDOUT:\n%s\nSTDERR:\n%s",
                          result.returncode, result.stdout[-2000:], result.stderr[-2000:])
                raise RuntimeError(f"VLMEvalKit exited with code {result.returncode}")
            log.info("VLMEvalKit completed successfully")
        except subprocess.TimeoutExpired:
            log.error("VLMEvalKit timed out after 2 hours")
            raise

        return self._parse_results(model_label, benchmarks)

    def _parse_results(
        self, model_label: str, benchmarks: list[str]
    ) -> dict[str, dict]:
        """Parse VLMEvalKit result CSVs into a dict."""
        import pandas as pd

        results = {}
        result_dir = self.work_dir / model_label

        if not result_dir.exists():
            log.warning("Result directory not found: %s", result_dir)
            return results

        for benchmark in benchmarks:
            scores = self._find_and_parse_csv(result_dir, benchmark)
            if scores:
                results[benchmark] = scores
                log.info("  %s: %s", benchmark, scores.get("Overall", "N/A"))
            else:
                log.warning("  %s: no results found", benchmark)

        return results

    def _find_and_parse_csv(
        self, result_dir: Path, benchmark: str
    ) -> dict[str, Any] | None:
        """Search for score CSV matching the benchmark and extract scores."""
        import pandas as pd

        # VLMEvalKit writes CSVs with various naming patterns
        patterns = [
            f"*{benchmark}*score*.csv",
            f"*{benchmark}*acc*.csv",
            f"*{benchmark}*.csv",
        ]

        for pattern in patterns:
            matches = sorted(result_dir.rglob(pattern))
            if matches:
                csv_path = matches[-1]  # most recent
                log.info("  Parsing %s", csv_path)
                try:
                    df = pd.read_csv(csv_path)
                    return self._extract_scores(df, benchmark)
                except Exception as e:
                    log.warning("  Failed to parse %s: %s", csv_path, e)
                    continue

        return None

    def _extract_scores(self, df: Any, benchmark: str) -> dict[str, Any]:
        """Extract scores from a VLMEvalKit result DataFrame."""
        scores = {}

        # Try column-based format (Overall as column)
        if "Overall" in df.columns:
            scores["Overall"] = float(df["Overall"].iloc[0])
            for col in df.columns:
                if col not in ("model", "version", "Overall"):
                    try:
                        scores[col] = float(df[col].iloc[0])
                    except (ValueError, TypeError):
                        scores[col] = str(df[col].iloc[0])
            return scores

        # Try row-based format (Overall as row value)
        for col in df.columns:
            if df[col].astype(str).str.contains("Overall", case=False).any():
                # Find the value column
                value_cols = [c for c in df.columns if c != col]
                if value_cols:
                    for _, row in df.iterrows():
                        key = str(row[col])
                        for vc in value_cols:
                            try:
                                scores[key] = float(row[vc])
                            except (ValueError, TypeError):
                                scores[key] = str(row[vc])
                return scores

        # Fallback: return first row as dict
        if len(df) > 0:
            return {str(k): v for k, v in df.iloc[0].to_dict().items()}

        return scores
