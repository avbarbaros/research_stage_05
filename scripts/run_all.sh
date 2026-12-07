#!/usr/bin/env bash
# ============================================================================
# Run all Stage 5 experiments sequentially
# ============================================================================
# Usage:
#   bash scripts/run_all.sh [--config config.yaml]
#
# Individual experiments can be run directly:
#   python E5_1_diagnostic_sweep.py --config config.yaml
#   python E5_2_perception_reasoning.py --config config.yaml --model rl_grpo
#   etc.
# ============================================================================

set -euo pipefail

CONFIG="${1:---config}"
CONFIG_FILE="${2:-config.yaml}"

echo "=== Stage 5: Evaluation, Critique, and the Perception Bottleneck ==="
echo "Config: $CONFIG_FILE"
echo ""

# --- Prerequisites ---
echo "[Step 0] Merging adapters..."
python merge_adapters.py --config "$CONFIG_FILE"
echo ""

# --- E5.1: Diagnostic sweep ---
echo "[E5.1] Diagnostic sweep (BLINK, MMVP)..."
python E5_1_diagnostic_sweep.py --config "$CONFIG_FILE"
echo ""

# --- E5.4: Shortcut audit (runs before E5.2 since it's simpler) ---
echo "[E5.4] Shortcut audit (text-only)..."
python E5_4_shortcut_audit.py --config "$CONFIG_FILE" --model rl_grpo
echo ""

# --- E5.2: Perception vs reasoning ---
echo "[E5.2] Perception vs reasoning decomposition..."
python E5_2_perception_reasoning.py --config "$CONFIG_FILE" --model rl_grpo
echo ""

# --- E5.3: Oracle perception ---
echo "[E5.3] Oracle perception..."
python E5_3_oracle_perception.py --config "$CONFIG_FILE" --model rl_grpo
echo ""

# --- E5.5: CoT quality ---
echo "[E5.5] CoT quality assessment..."
python E5_5_cot_quality.py --config "$CONFIG_FILE" --model rl_grpo sft_baseline
echo ""

echo "=== Stage 5 complete ==="
echo "Results in outputs/e5_*/"
