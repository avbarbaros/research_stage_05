#!/usr/bin/env bash
# ============================================================================
# Setup lmms-eval in isolated venv
# ============================================================================
# Usage:
#   bash scripts/setup_harness.sh [--venv DIR]
#
# Defaults match config.yaml paths for Colab.
# ============================================================================

set -euo pipefail

VENV_DIR="${1:-/content/MMRM/venvs/lmms_eval}"

echo "=== lmms-eval Setup ==="
echo "  Venv: $VENV_DIR"

# --- Create venv ---
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating isolated venv at $VENV_DIR..."
    # --without-pip: Colab's system Python often lacks ensurepip.
    python3 -m venv --without-pip "$VENV_DIR"
fi

PYTHON="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

# --- Bootstrap pip if missing ---
if [ ! -f "$PIP" ]; then
    echo "Bootstrapping pip into venv..."
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$PYTHON"
fi

# --- Install lmms-eval ---
echo "Installing lmms-eval..."
$PIP install --upgrade pip
$PIP install lmms-eval
# Pin filelock <4 — lmms-eval imports filelock._api which was removed in 4.x
$PIP install "filelock>=3.13,<4"

# --- Verify ---
echo "Verifying installation..."
$PYTHON -m lmms_eval --help | head -5
echo ""

# Check that target tasks are available
echo "Checking task availability..."
# mathverse_nojudge* come from this repo's lmms_eval_tasks/ (judge-free MathVerse)
TASKS_DIR="$(cd "$(dirname "$0")/.." && pwd)/lmms_eval_tasks"
$PYTHON -c "
from lmms_eval.tasks import TaskManager
tm = TaskManager(include_path='$TASKS_DIR')
for task in ['blink', 'mmvp', 'mathverse_nojudge']:
    if task in tm.all_tasks:
        print(f'  {task}: available')
    else:
        print(f'  {task}: NOT FOUND')
" 2>/dev/null || echo "  (task check skipped — will verify at runtime)"

echo ""
echo "=== Setup complete ==="
echo "  Python: $PYTHON"
echo "  Run: $PYTHON -m lmms_eval --model qwen2_5_vl --tasks blink,mmvp ..."
