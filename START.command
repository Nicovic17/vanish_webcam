#!/bin/bash
# VanishCam English fork for macOS Apple Silicon. Double-click in Finder,
# or from Terminal: ./START.command [--mode naruto|goku|particles|itachi]
cd "$(dirname "$0")" || exit 1
VENV=".venv310"; PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
  PYTHON="/opt/homebrew/bin/python3.10"
  [ -x "$PYTHON" ] || PYTHON="$(command -v python3.10)"
  if [ -z "$PYTHON" ]; then echo "[VanishCam] Python 3.10 not found. Install: brew install python@3.10"; read -r -p "Press Enter to close..." _; exit 1; fi
  echo "[VanishCam] Creating local Python environment..."
  "$PYTHON" -m venv "$VENV" || exit 1
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r requirements-macos.txt || exit 1
fi
echo "[VanishCam] Starting webcam..."
echo "[VanishCam] Pick effect, pick webcam, click USE THIS WEBCAM."
echo "[VanishCam] Step out 4 seconds for background, step back, make a V sign."
"$PY" vanish_cam.py "$@"
