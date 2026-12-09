# Stage 5 — Evaluation, Critique, and the Perception Bottleneck

Establish empirically whether VLM failures on reasoning benchmarks are
**perception failures** (model misreads the image) or **reasoning failures**
(correct perception, wrong logic).

## Models Under Evaluation

| Model | Source | Type |
|-------|--------|------|
| SFT Baseline | Stage 4 E4.1 | LoRA adapter on Qwen2.5-VL-7B-Instruct |
| GRPO RL | Stage 4 E4.2 (seed 42) | LoRA adapter on Qwen2.5-VL-7B-Instruct |

## Experiments

| Exp | Name | What it produces |
|-----|------|------------------|
| E5.1 | Diagnostic sweep | Capability profile on BLINK, MMVP, [MathVerse] |
| E5.2 | Perception vs reasoning | % split of errors into perception / reasoning / ambiguous |
| E5.3 | Oracle perception | Accuracy gap: image vs text-description (= bottleneck size) |
| E5.4 | Shortcut audit | Fraction of items answerable without the image |
| E5.5 | CoT quality | No-op reflection rate, chain efficiency, length-accuracy curve |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up lmms-eval in its own venv (Colab only, one-time)
bash scripts/setup_harness.sh

# 3. Merge LoRA adapters into base model (one-time)
python merge_adapters.py --config config.yaml

# 4. Run experiments
python E5_1_diagnostic_sweep.py --config config.yaml
python E5_2_perception_reasoning.py --config config.yaml --model rl_grpo
python E5_3_oracle_perception.py --config config.yaml --model rl_grpo
python E5_4_shortcut_audit.py --config config.yaml --model rl_grpo
python E5_5_cot_quality.py --config config.yaml --model rl_grpo sft_baseline

# Or run everything sequentially:
bash scripts/run_all.sh
```

## Configuration

All settings in `config.yaml`. Override any value via CLI:

```bash
python E5_1_diagnostic_sweep.py --set e5_1.benchmarks.primary='["BLINK"]'
```

E5.1 benchmarks are split into **primary** (BLINK, MMVP — always run) and
**secondary** (MathVerse testmini, 5 versions plus Text Only and a no-image shortcut check, scored by rules without a GPT judge — opt-in with
`--include-secondary`; see `docs/e5_1_evaluation_protocol.md`).

## Evaluation Paths

- **Path A (VLMEvalKit)**: runs in isolated venv via subprocess. Requires
  `scripts/setup_harness.sh` and `merge_adapters.py` first.
- **Path B (Custom)**: direct inference + scoring. Auto-fallback when
  VLMEvalKit is unavailable.

## Project Structure

```
E5_1_diagnostic_sweep.py     # Benchmark evaluation
E5_2_perception_reasoning.py # Error decomposition
E5_3_oracle_perception.py    # Oracle perception test
E5_4_shortcut_audit.py       # Text-only solvability
E5_5_cot_quality.py          # Reasoning chain quality
merge_adapters.py            # LoRA → full model merge
config.yaml                  # Central configuration
common/                      # Shared utilities
  config.py                  #   YAML + CLI overrides
  model_utils.py             #   Model loading and merging
  vlmevalkit_runner.py       #   VLMEvalKit subprocess wrapper
  batched_generate.py        #   OOM-safe batch inference
  dataset_loaders.py         #   HuggingFace dataset loading
  scoring_logic.py           #   Answer extraction and scoring
  error_classifier.py        #   VLM-as-judge (E5.2)
  caption_oracle.py          #   Image captioning (E5.3)
  cot_scorer.py              #   Chain quality scoring (E5.5)
  analysis.py                #   Tables, plots, comparison
  stats.py                   #   Wilson CI, McNemar, bootstrap
```
