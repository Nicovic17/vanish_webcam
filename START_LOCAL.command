#!/bin/bash
# VanishCam for macOS (Apple Silicon): double-click in Finder,
# or from Terminal: ./START_LOCAL.command [options], e.g. --mode naruto
cd "$(dirname "$0")" || exit 1

fail() {
  echo
  echo "[Vanish Lab] $1"
  echo "See README.md (macOS section) for common fixes."
  read -r -p "Press Enter to close..." _
  exit 1
}

VENV=".venv-local"
PY="$VENV/bin/python"

if [ "$(uname -m)" != "arm64" ]; then
  fail "A Mac with an Apple chip (M1 or later) is required: MediaPipe is not available for Intel Macs."
fi

if [ ! -x "$PY" ]; then
  PYTHON=""
  for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 \
       && "$candidate" -c 'import sys, platform; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13) and platform.machine() == "arm64"))' 2>/dev/null; then
      PYTHON="$candidate"
      break
    fi
  done
  [ -n "$PYTHON" ] || fail "Install Python 3.13 for macOS from https://www.python.org/downloads/macos/ and try again."
  echo "[Vanish Lab] Creating the local Python environment with $PYTHON..."
  "$PYTHON" -m venv "$VENV" || fail "Could not create the Python environment."
fi

if ! "$PY" -c "import cv2, mediapipe, numpy, pyvirtualcam, moderngl, pygame" >/dev/null 2>&1; then
  echo "[Vanish Lab] Installing required components. Internet is needed only this once..."
  "$PY" -m pip install --upgrade pip || fail "Updating pip failed."
  "$PY" -m pip install -r requirements.txt || fail "Installing components failed."
fi

echo "[Vanish Lab] Starting the webcam..."
"$PY" vanish_cam.py "$@" || fail "Could not start Vanish Lab."
