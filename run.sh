#!/usr/bin/env bash
# HOLO-X one-command launch script.
# Creates a virtual environment, installs dependencies and runs the app.
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR=".venv"

echo "=========================================="
echo "  HOLO-X  ::  Holographic Hand Tracking HUD"
echo "=========================================="

# --- 1. Virtual environment -------------------------------------------------
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/4] Creating virtual environment ($VENV_DIR)..."
    python3 -m venv "$VENV_DIR"
else
    echo "[1/4] Virtual environment already exists."
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# --- 2. Upgrade pip ---------------------------------------------------------
echo "[2/4] Upgrading pip..."
python -m pip install --upgrade pip --quiet

# --- 3. Install dependencies ------------------------------------------------
echo "[3/4] Installing dependencies..."
python -m pip install -r requirements.txt --quiet

# --- 4. Launch --------------------------------------------------------------
echo "[4/4] Launching HOLO-X..."
echo ""
echo "Keyboard shortcuts:"
echo "  H = HUD      G = Gestures   J = Joints"
echo "  E = Effects  M = Mirror     S = Screenshot"
echo "  Q / ESC = Quit"
echo ""
python main.py "$@"
