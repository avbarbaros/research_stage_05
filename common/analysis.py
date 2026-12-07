"""Analysis and visualization utilities for Stage 5.

Capability profiles, comparison tables, plots.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def build_capability_profile(
    results: dict[str, dict[str, dict]],
) -> list[dict]:
    """Build a capability profile table from E5.1 results.

    Parameters
    ----------
    results : dict[str, dict[str, dict]]
        Nested dict: model_key → benchmark → scores_dict (must have "Overall").

    Returns
    -------
    list[dict]
        Rows for a capability profile table.
    """
    rows = []
    all_benchmarks = set()
    for model_scores in results.values():
        all_benchmarks.update(model_scores.keys())

    for benchmark in sorted(all_benchmarks):
        row = {"benchmark": benchmark}
        for model_key, model_scores in results.items():
            score = model_scores.get(benchmark, {}).get("Overall", None)
            row[model_key] = score
        # Compute delta if exactly two models
        model_keys = list(results.keys())
        if len(model_keys) == 2:
            a = row.get(model_keys[0])
            b = row.get(model_keys[1])
            if a is not None and b is not None:
                row["delta"] = round(b - a, 2)
        rows.append(row)

    return rows


def save_results(results: Any, output_path: str | Path) -> None:
    """Save results dict as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log.info("Results saved to %s", output_path)


def load_results(path: str | Path) -> Any:
    """Load results from JSON."""
    with open(path) as f:
        return json.load(f)


def print_capability_table(rows: list[dict]) -> str:
    """Format capability profile as a markdown table."""
    if not rows:
        return "(no data)"

    # Determine columns
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]

    for row in rows:
        vals = []
        for c in cols:
            v = row.get(c, "")
            if isinstance(v, float):
                vals.append(f"{v:.1f}")
            elif v is None:
                vals.append("—")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")

    table = "\n".join(lines)
    print(table)
    return table


def plot_capability_comparison(
    rows: list[dict],
    output_path: str | Path,
    title: str = "E5.1 Diagnostic Sweep: SFT vs RL",
) -> None:
    """Bar chart comparing model scores across benchmarks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        log.warning("No data to plot")
        return

    benchmarks = [r["benchmark"] for r in rows]
    model_keys = [k for k in rows[0] if k not in ("benchmark", "delta")]

    x = np.arange(len(benchmarks))
    width = 0.8 / max(len(model_keys), 1)

    fig, ax = plt.subplots(figsize=(max(10, len(benchmarks) * 1.5), 6))

    for i, mk in enumerate(model_keys):
        vals = [r.get(mk, 0) or 0 for r in rows]
        offset = (i - len(model_keys) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=mk)
        for bar, v in zip(bars, vals):
            if v:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Benchmark")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=45, ha="right")
    ax.legend()
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info("Plot saved to %s", output_path)


def plot_error_distribution(
    distribution: dict[str, int],
    output_path: str | Path,
    title: str = "E5.2 Error Type Distribution",
) -> None:
    """Pie/bar chart of perception vs reasoning errors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(distribution.keys())
    values = list(distribution.values())
    total = sum(values)
    colors = {"PERCEPTION": "#e74c3c", "REASONING": "#3498db", "AMBIGUOUS": "#95a5a6"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    ax1.pie(
        values,
        labels=[f"{l}\n({v}, {v/total*100:.1f}%)" for l, v in zip(labels, values)],
        colors=[colors.get(l, "#bdc3c7") for l in labels],
        autopct="",
        startangle=90,
    )
    ax1.set_title(title)

    # Bar chart
    ax2.bar(labels, [v / total * 100 for v in values],
            color=[colors.get(l, "#bdc3c7") for l in labels])
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Error breakdown")
    for i, (l, v) in enumerate(zip(labels, values)):
        ax2.text(i, v / total * 100 + 1, f"{v}/{total}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info("Error distribution plot saved to %s", output_path)
