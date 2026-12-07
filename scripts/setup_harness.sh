#!/usr/bin/env bash
# ============================================================================
# Setup VLMEvalKit in isolated venv (adapted from Stage 0)
# ============================================================================
# Usage:
#   bash scripts/setup_harness.sh [--repo-dir DIR] [--venv DIR]
#
# Defaults match config.yaml paths for Colab.
# ============================================================================

set -euo pipefail

REPO_DIR="${1:-/content/MMRM/src/VLMEvalKit}"
VENV_DIR="${2:-/content/MMRM/venvs/vlmevalkit}"

echo "=== VLMEvalKit Setup ==="
echo "  Repo: $REPO_DIR"
echo "  Venv: $VENV_DIR"

# --- Clone or update repo ---
if [ -d "$REPO_DIR/.git" ]; then
    echo "Updating existing VLMEvalKit repo..."
    cd "$REPO_DIR" && git pull --ff-only || true
else
    echo "Cloning VLMEvalKit..."
    mkdir -p "$(dirname "$REPO_DIR")"
    git clone https://github.com/open-compass/VLMEvalKit.git "$REPO_DIR"
fi

# --- Create venv ---
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating isolated venv at $VENV_DIR..."
    # --without-pip: Colab's system Python often lacks ensurepip.
    # We bootstrap pip manually afterwards.
    python3 -m venv --without-pip "$VENV_DIR"
fi

PYTHON="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

# --- Bootstrap pip if missing ---
if [ ! -f "$PIP" ]; then
    echo "Bootstrapping pip into venv..."
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$PYTHON"
fi

# --- Install deps ---
echo "Installing VLMEvalKit dependencies..."
$PIP install --upgrade pip
$PIP install -e "$REPO_DIR"

# Install optional deps that VLMEvalKit imports unconditionally
echo "Installing optional VLMEvalKit dependencies..."
$PIP install rouge_score 2>/dev/null || true

# Patch attention implementation if needed (flash_attention_2 → sdpa)
echo "Patching attention implementation for compatibility..."
find "$REPO_DIR" -name "*.py" -exec sed -i \
    's/attn_implementation="flash_attention_2"/attn_implementation="sdpa"/g' {} + 2>/dev/null || true

# --- Verify ---
echo "Verifying installation..."
$PYTHON -c "import vlmeval; print(f'VLMEvalKit version: {vlmeval.__version__ if hasattr(vlmeval, \"__version__\") else \"OK\"}')"

echo ""
echo "=== Setup complete ==="
echo "  Python: $PYTHON"
echo "  Run evaluations with: $PYTHON $REPO_DIR/run.py --data BLINK MMVP --model ..."
